"""One reproducible experiment. Test labels enter only evaluate_test()."""
import ast
import json
import pickle
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.candidates import build_i2i, text_features
from models.data import prepare_data
from models.lightgcn import train_lightgcn
from models.metrics import group_ndcg, ranking_metrics
from models.ranking import (FINAL_FEATURES, aggregate_candidates, anchors_and_profiles,
                            fit_attractiveness, fit_final, observed_training_pairs, user_candidates)
from models.relevance import train_relevance

ROOT = Path(__file__).resolve().parent
VARIANTS = ['Popularity baseline', 'I2I without relevance filtering', 'I2I with relevance filtering',
            'I2I ranked by relevance', 'I2I ranked by attractiveness', 'I2I with final personalized ranking']


def top(frame, score, limit):
    return frame.sort_values([score, 'item'], ascending=[False, True]).head(limit)


def validation_data(data, anchors, lists, ue, ie, profiles, semantic, attraction, threshold, config):
    final_rows, group_rows, examples = [], [], []
    for u, observed in enumerate(data['validation']):
        seen = set(data['history'][u]) | set(data['attraction'][u])
        pairs = user_candidates(u, anchors, lists, seen, ue, ie, profiles, semantic, data, attraction)
        if pairs.empty:
            continue
        filtered = pairs.loc[pairs.relevance >= threshold].copy()
        if filtered.empty:
            continue
        # Both attractiveness orders are evaluated on exactly these observed rows.
        for a, group in filtered.groupby('anchor'):
            rated = group.loc[group.item.isin(observed)].copy()
            rated['label'] = rated.item.map(observed)
            if not rated.empty:
                targets = {i for i, y in observed.items() if y == 1 and i not in seen}
                values = dict(user=u, anchor=a, observed_pairs=len(rated), positives=int(rated.label.sum()),
                              negatives=int((rated.label == 0).sum()))
                for score in ['relevance', 'attractiveness']:
                    values[score + '_ndcg10_conditional'] = group_ndcg(rated, score)
                    values[score + '_ndcg10_all_targets'] = ranking_metrics(top(group, score, 10).item, targets)[1]
                group_rows.append(values)
                if rated.label.sum() > 0 and (rated.label == 0).any() and len(examples) < 120:
                    examples.append(rated[['user', 'anchor', 'item', 'label', 'relevance', 'attractiveness']])
        candidates = top(aggregate_candidates(filtered), 'retrieval', config['candidate_limit'])
        labeled = candidates.loc[candidates.item.isin(observed)].copy()
        if len(labeled):
            labeled['label'] = labeled.item.map(observed)
            labeled['user'] = u
            final_rows.append(labeled)
    pd_examples = pd.concat(examples, ignore_index=True) if examples else pd.DataFrame()
    return pd.concat(final_rows, ignore_index=True), pd.DataFrame(group_rows), pd_examples


def summarize_attractiveness(groups, data, anchors):
    # Also count groups where filtering/retrieval missed every positive (NDCG=0).
    expected = []
    for u, observed in enumerate(data['validation']):
        seen = set(data['history'][u]) | set(data['attraction'][u])
        targets = sum(y == 1 and i not in seen for i, y in observed.items())
        expected.extend((u, a, targets) for a in anchors[u])
    full = pd.DataFrame(expected, columns=['user', 'anchor', 'eligible_targets'])
    groups = full.merge(groups.drop(columns=['eligible_targets'], errors='ignore'),
                        on=['user', 'anchor'], how='left', validate='one_to_one')
    for column in ['observed_pairs', 'positives', 'negatives']:
        groups[column] = groups[column].fillna(0).astype(int)
    rows = []
    for score in ['relevance', 'attractiveness']:
        column = score + '_ndcg10_all_targets'
        groups[column] = groups[column].fillna(0).where(groups.eligible_targets > 0)
        valid = groups.loc[groups.positives > 0]
        mixed = valid.loc[valid.negatives > 0]
        rows.append(dict(order=score, groups_with_observations=int((groups.observed_pairs > 0).sum()),
                         groups_with_eligible_targets=int((groups.eligible_targets > 0).sum()),
                         groups_with_positives=len(valid), groups_with_both_labels=len(mixed),
                         groups_without_positives=int((groups.positives == 0).sum()),
                         NDCG10_conditional=valid[score + '_ndcg10_conditional'].mean(),
                         NDCG10_mixed_groups=mixed[score + '_ndcg10_conditional'].mean(),
                         NDCG10_all_targets=groups[column].mean()))
    return groups, pd.DataFrame(rows)


def evaluate_test(data, anchors, lists, ue, ie, profiles, semantic, attraction, personal,
                  threshold, config, results):
    """Freeze all models first. No label-dependent candidate generation or fitting."""
    mapping = {item: i for i, item in enumerate(data['meta'].itemId)}
    popularity = np.zeros(len(mapping))
    for h in data['history']:
        for i, y in h.items():
            popularity[i] += y == 1
    popularity_order = np.lexsort((np.arange(len(mapping)), -popularity))
    rows, recalls, predictions, examples = [], [], [], []
    audit = dict(sampled_users=len(anchors), original_test_interactions=0, original_test_positive=0,
                 excluded_targets_outside_catalog=0, excluded_targets_seen=0,
                 users_without_original_positive=0, users_without_eligible_target=0,
                 eligible_targets=0, history_anchorless_users=0)
    for u, raw in enumerate(data['test_raw']):
        test = ast.literal_eval(raw)  # First and only access to original test ratings.
        audit['original_test_interactions'] += len(test)
        positive = {i for i, y in test.items() if y == 1}
        audit['original_test_positive'] += len(positive)
        audit['users_without_original_positive'] += not bool(positive)
        audit['excluded_targets_outside_catalog'] += sum(i not in mapping for i in positive)
        audit['excluded_targets_seen'] += sum(i in mapping and i in data['raw_seen'][u] for i in positive)
        eligible = {mapping[i] for i in positive if i in mapping and i not in data['raw_seen'][u]}
        if not eligible:
            audit['users_without_eligible_target'] += 1
            continue
        audit['eligible_targets'] += len(eligible)
        audit['history_anchorless_users'] += not bool(anchors[u])
        seen = set().union(*(set(data[split][u]) for split in ['history', 'attraction', 'validation']))
        baseline = [int(i) for i in popularity_order if i not in seen][:10]
        pairs = user_candidates(u, anchors, lists, seen, ue, ie, profiles, semantic, data, attraction)
        orders = {VARIANTS[0]: baseline}
        if pairs.empty:
            orders.update({name: [] for name in VARIANTS[1:]})
            before, after = [], []
        else:
            original = top(aggregate_candidates(pairs), 'retrieval', config['candidate_limit'])
            filtered_pairs = pairs.loc[pairs.relevance >= threshold]
            filtered = aggregate_candidates(filtered_pairs)
            before = original.item.tolist()
            after = [] if filtered.empty else top(filtered, 'retrieval', config['candidate_limit']).item.tolist()
            orders[VARIANTS[1]] = before[:10]
            orders[VARIANTS[2]] = after[:10]
            for name in VARIANTS[3:]:
                orders[name] = []
            if len(after):
                filtered = filtered.loc[filtered.item.isin(after)].copy()
                filtered['personal'] = personal.predict(filtered[FINAL_FEATURES])
                for name, score in zip(VARIANTS[3:], ['relevance', 'attractiveness', 'personal']):
                    orders[name] = top(filtered, score, 10).item.tolist()
                if len(examples) < 3:
                    example = top(filtered, 'personal', 10).copy()
                    example['user'] = u
                    example['test_positive'] = example.item.isin(eligible).astype(int)
                    examples.append(example)
        recalls.append(dict(user=u, recall_before=ranking_metrics(before, eligible, config['candidate_limit'])[0],
                            recall_after=ranking_metrics(after, eligible, config['candidate_limit'])[0],
                            candidates_before=len(before), candidates_after=len(after), targets=len(eligible)))
        for name, recommended in orders.items():
            recall, ndcg = ranking_metrics(recommended, eligible)
            # Also show catalog misses rather than hiding catalog selection behind a metric.
            raw_recall = sum(i in eligible for i in recommended) / max(1, len(positive))
            rows.append(dict(user=u, variant=name, recall10=recall, ndcg10=ndcg,
                             recall10_all_original_targets=raw_recall, returned=len(recommended)))
            predictions.append(dict(user=u, variant=name, items=recommended))
    per_user = pd.DataFrame(rows)
    per_user.to_csv(results / 'test_per_user.csv', index=False)
    pd.DataFrame(predictions).to_json(results / 'recommendations.jsonl', orient='records', lines=True)
    table = per_user.groupby('variant', sort=False).agg(
        users=('user', 'nunique'), Recall10=('recall10', 'mean'), NDCG10=('ndcg10', 'mean'),
        Recall10_all_original_targets=('recall10_all_original_targets', 'mean'),
        mean_returned=('returned', 'mean')).reset_index()
    table.to_csv(results / 'final_metrics.csv', index=False)
    candidate_metrics = pd.DataFrame(recalls)
    candidate_metrics.to_csv(results / 'candidate_recall.csv', index=False)
    (results / 'test_audit.json').write_text(json.dumps(audit, indent=2))
    if examples:
        pd.concat(examples, ignore_index=True).to_csv(results / 'personal_examples.csv', index=False)
    # Paired bootstrap: same sampled users and the same resample for every variant.
    rng = np.random.default_rng(config['seed'])
    ci = []
    for metric in ['recall10', 'ndcg10']:
        wide = per_user.pivot(index='user', columns='variant', values=metric)
        for name in VARIANTS[1:]:
            delta = (wide[name] - wide[VARIANTS[0]]).to_numpy()
            values = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(1000)])
            ci.append(dict(variant=name, metric=metric, difference=delta.mean(),
                           ci_low=np.quantile(values, .025), ci_high=np.quantile(values, .975)))
    pd.DataFrame(ci).to_csv(results / 'bootstrap_vs_popularity.csv', index=False)
    return table, audit


def run(mode='full', refresh=False):
    config = json.loads((ROOT / 'configs' / f'{mode}.json').read_text())
    cache, results = ROOT / 'cache' / mode, ROOT / 'results' / mode
    if refresh:
        shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(results, ignore_errors=True)
    cache.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    manifest = cache / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('Config changed: run with --refresh to rebuild intermediate files.')
    manifest.write_text(json.dumps(config, indent=2))
    if (results / 'summary.json').exists():
        print(f'Loaded completed {mode} run from {results}', flush=True)
        return results
    start = time.time()
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    hardware = dict(device=device, torch=torch.__version__, gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                    gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if device == 'cuda' else 0)
    print(mode, hardware, flush=True)
    data = prepare_data(ROOT.parent / 'data', cache, config)
    print('Data prepared:', len(data['history']), 'users,', len(data['meta']), 'items', flush=True)
    with open(results / 'eda.pkl', 'wb') as f:
        pickle.dump(data['stats'], f)
    ue, ie, loss = train_lightgcn(data, config, cache, device)
    loss.to_csv(results / 'bpr_loss.csv', index=False)
    tfidf, reduced, semantic = text_features(data['meta'], config, cache, device)
    print('Text features ready', flush=True)
    i2i = build_i2i(ie, tfidf, reduced, semantic, data, config, cache)
    i2i, threshold, relevance_metrics = train_relevance(i2i, config, cache)
    relevance_metrics.to_csv(results / 'relevance_metrics.csv', index=False)
    print('Relevance threshold:', threshold, flush=True)
    list_stats = pd.DataFrame({'before': i2i.groupby('anchor').size(),
                              'after': i2i.loc[i2i.relevance >= threshold].groupby('anchor').size()}).fillna(0)
    list_stats.to_csv(results / 'i2i_lengths.csv')
    discarded = i2i.loc[i2i.relevance < threshold].sort_values('semantic_cosine').head(12)
    retained = i2i.loc[i2i.relevance >= threshold].sort_values('relevance', ascending=False).head(12)
    sample_pairs = pd.concat([discarded.assign(decision='discarded'), retained.assign(decision='retained')])
    sample_pairs['anchor_title'] = data['meta'].title.iloc[sample_pairs.anchor].to_numpy()
    sample_pairs['candidate_title'] = data['meta'].title.iloc[sample_pairs.item].to_numpy()
    sample_pairs.to_csv(results / 'relevance_examples.csv', index=False)
    anchors, profiles = anchors_and_profiles(data, semantic, config)
    if not (cache / 'attractiveness.cbm').exists():
        training = observed_training_pairs(data, anchors, i2i, ue, ie, tfidf, semantic, profiles, config, cache)
        attraction = fit_attractiveness(training, config, cache)
        del training
    else:
        from catboost import CatBoostRanker
        attraction = CatBoostRanker().load_model(str(cache / 'attractiveness.cbm'))
    lists = {int(a): group for a, group in i2i.groupby('anchor', sort=False)}
    print('Attractiveness ready. Building validation candidates.', flush=True)
    final_training, groups, examples = validation_data(data, anchors, lists, ue, ie, profiles, semantic,
                                                      attraction, threshold, config)
    groups, metrics = summarize_attractiveness(groups, data, anchors)
    groups.to_csv(results / 'attractiveness_groups.csv', index=False)
    examples.to_csv(results / 'attractiveness_examples.csv', index=False)
    metrics.to_csv(results / 'attractiveness_metrics.csv', index=False)
    print('Final training:', len(final_training), 'observed candidates', flush=True)
    personal = fit_final(final_training, config, cache)
    # No training, hyperparameter selection or model fitting below this point.
    table, audit = evaluate_test(data, anchors, lists, ue, ie, profiles, semantic, attraction, personal,
                                 threshold, config, results)
    for name in ['relevance_importance.csv', 'attractiveness_importance.csv', 'personal_importance.csv', 'attractiveness_training.csv']:
        shutil.copyfile(cache / name, results / name)
    summary = dict(mode=mode, seed=config['seed'], hardware=hardware, seconds=time.time() - start,
                   relevance_threshold=threshold, evaluation_users=int(table.users.iloc[0]),
                   final_training_rows=len(final_training), final_training_users=int(final_training.user.nunique()),
                   config=config)
    (results / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(table.to_string(index=False), flush=True)
    print(f'Finished in {summary["seconds"]:.1f} seconds', flush=True)
    return results
