"""Observed winner-loser pairs and final ranking of aggregated user candidates."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .candidates import describe_pairs
from .relevance import RELEVANCE_FEATURES


PAIR_FEATURES = RELEVANCE_FEATURES + ['lexical_cosine', 'semantic_cosine', 'relevance',
                'source_cf', 'source_content', 'retrieval', 'user_cf', 'profile_semantic',
                'anchor_affinity', 'history_length']
FINAL_FEATURES = ['retrieval', 'relevance', 'attractiveness', 'mean_relevance',
                 'mean_attractiveness', 'anchor_count', 'source_cf', 'source_content',
                 'item_pop', 'item_ctr', 'user_cf', 'profile_semantic', 'history_length']


def anchors_and_profiles(data, semantic, config):
    anchors, profiles = [], []
    for user, h in enumerate(data['history']):
        liked = np.array([i for i, y in h.items() if y == 1], dtype=int)
        rng = np.random.default_rng(config['seed'] + user)
        anchors.append(sorted(rng.choice(liked, min(len(liked), config['anchors']), replace=False).tolist()))
        profile = semantic[liked].mean(0) if len(liked) else np.zeros(semantic.shape[1])
        profiles.append(profile / max(np.linalg.norm(profile), 1e-8))
    return anchors, np.array(profiles, dtype='float32')


def add_user_features(frame, user_embeddings, item_embeddings, profiles, semantic, data):
    u, a, i = (frame[c].to_numpy(dtype=int) for c in ['user', 'anchor', 'item'])
    for name in ['user_cf', 'anchor_affinity', 'profile_semantic']:
        frame[name] = np.zeros(len(frame), dtype='float32')
    scores = {name: frame[name].to_numpy(copy=True) for name in ['user_cf', 'anchor_affinity', 'profile_semantic']}
    for start in range(0, len(frame), 4000):
        sl = slice(start, start + 4000)
        scores['user_cf'][sl] = np.einsum('ij,ij->i', user_embeddings[u[sl]], item_embeddings[i[sl]])
        scores['anchor_affinity'][sl] = np.einsum('ij,ij->i', user_embeddings[u[sl]], item_embeddings[a[sl]])
        scores['profile_semantic'][sl] = np.einsum('ij,ij->i', profiles[u[sl]], semantic[i[sl]])
    for name, values in scores.items():
        frame[name] = values
    sizes = np.log1p([len(h) for h in data['history']]).astype('float32')
    frame['history_length'] = sizes[u]
    return frame


def observed_training_pairs(data, anchors, i2i, ue, ie, tfidf, semantic, profiles, config, cache):
    rng = np.random.default_rng(config['seed'])
    rows = []
    for u, observed in enumerate(data['attraction']):
        positive = [i for i, y in observed.items() if y == 1 and i not in data['history'][u]]
        negative = [i for i, y in observed.items() if y == 0 and i not in data['history'][u]]
        if not positive or not negative:
            continue
        positive = rng.choice(positive, min(len(positive), config['supervised_positives']), replace=False)
        negative = rng.choice(negative, min(len(negative), config['supervised_negatives']), replace=False)
        for a in anchors[u]:
            for i in np.r_[positive, negative]:
                rows.append((u, a, int(i), int(observed[i])))
    frame = pd.DataFrame(rows, columns=['user', 'anchor', 'item', 'label'])
    sources = i2i[['anchor', 'item', 'source_cf', 'source_content', 'cf_rank', 'content_rank']]
    frame = frame.merge(sources, on=['anchor', 'item'], how='left', validate='many_to_one')
    for c in ['source_cf', 'source_content']:
        frame[c] = frame[c].fillna(0).astype('int32')
    for c in ['cf_rank', 'content_rank']:
        frame[c] = frame[c].fillna(config['neighbors'] + 1).astype('int32')
    frame = describe_pairs(frame, ie, tfidf, semantic, data, config)
    relevance = CatBoostClassifier().load_model(str(cache / 'relevance.cbm'))
    frame['relevance'] = relevance.predict_proba(frame[RELEVANCE_FEATURES])[:, 1]
    return add_user_features(frame, ue, ie, profiles, semantic, data)


def winner_loser_pairs(frame, group_cols, seed, max_pairs=24):
    """Explicit indices: winner has rating 1, loser has rating 0, same group."""
    rng = np.random.default_rng(seed)
    pairs = []
    for _, group in frame.groupby(group_cols, sort=False):
        winners = group.index[group.label == 1].to_numpy()
        losers = group.index[group.label == 0].to_numpy()
        if len(winners) and len(losers):
            for winner in winners:
                for loser in rng.choice(losers, min(len(losers), max_pairs), replace=False):
                    pairs.append((int(winner), int(loser)))
    return pairs


def fit_attractiveness(frame, config, cache):
    model = CatBoostRanker()
    path = cache / 'attractiveness.cbm'
    if path.exists():
        return model.load_model(str(path))
    frame = frame.sort_values(['user', 'anchor', 'item']).reset_index(drop=True)
    groups = frame.groupby(['user', 'anchor'], sort=False).ngroup().to_numpy()
    pairs = winner_loser_pairs(frame, ['user', 'anchor'], config['seed'], config['pairs_per_positive'])
    pd.Series(dict(observed_rows=len(frame), groups=len(np.unique(groups)), winner_loser_pairs=len(pairs))).to_csv(cache / 'attractiveness_training.csv')
    model = CatBoostRanker(iterations=config['cat_iterations'], depth=6, learning_rate=0.07,
                          loss_function='PairLogit', random_seed=config['seed'], thread_count=config['threads'],
                          verbose=False, allow_writing_files=False)
    model.fit(Pool(frame[PAIR_FEATURES], frame.label, group_id=groups, pairs=pairs))
    model.save_model(str(path))
    pd.DataFrame({'feature': PAIR_FEATURES, 'importance': model.get_feature_importance(type='PredictionValuesChange')}).to_csv(cache / 'attractiveness_importance.csv', index=False)
    return model


def user_candidates(user, anchors, lists, seen, ue, ie, profiles, semantic, data, model):
    selected = [lists[a] for a in anchors[user] if a in lists]
    if not selected:
        return pd.DataFrame()
    frame = pd.concat(selected, ignore_index=True)
    frame = frame.loc[~frame.item.isin(seen)].copy()
    if frame.empty:
        return frame
    frame['user'] = user
    frame = add_user_features(frame, ue, ie, profiles, semantic, data)
    frame['attractiveness'] = model.predict(frame[PAIR_FEATURES]).astype('float32')
    return frame


def aggregate_candidates(frame):
    if frame.empty:
        return frame
    return frame.groupby('item', sort=True).agg(
        retrieval=('retrieval', 'max'), relevance=('relevance', 'max'),
        attractiveness=('attractiveness', 'max'), mean_relevance=('relevance', 'mean'),
        mean_attractiveness=('attractiveness', 'mean'), anchor_count=('anchor', 'nunique'),
        source_cf=('source_cf', 'max'), source_content=('source_content', 'max'),
        item_pop=('item_pop', 'first'), item_ctr=('item_ctr', 'first'),
        user_cf=('user_cf', 'first'), profile_semantic=('profile_semantic', 'first'),
        history_length=('history_length', 'first')).reset_index()


def fit_final(frame, config, cache):
    model = CatBoostRanker()
    path = cache / 'personal.cbm'
    if path.exists():
        return model.load_model(str(path))
    # Validation interactions V train the last stage; users split for early stopping.
    train_users = frame.user % 5 != 0
    subsets = []
    for mask in [train_users, ~train_users]:
        part = frame.loc[mask].sort_values(['user', 'item']).reset_index(drop=True)
        counts = part.groupby('user').label.agg(['min', 'max'])
        valid = counts.index[counts['min'] < counts['max']]
        part = part.loc[part.user.isin(valid)].reset_index(drop=True)
        subsets.append(Pool(part[FINAL_FEATURES], part.label, group_id=part.user.to_numpy()))
    model = CatBoostRanker(iterations=config['cat_iterations'], depth=6, learning_rate=0.07,
                          loss_function='YetiRank', eval_metric='NDCG:top=10', random_seed=config['seed'],
                          thread_count=config['threads'], verbose=False, allow_writing_files=False)
    model.fit(subsets[0], eval_set=subsets[1], early_stopping_rounds=40)
    model.save_model(str(path))
    pd.DataFrame({'feature': FINAL_FEATURES, 'importance': model.get_feature_importance(type='PredictionValuesChange')}).to_csv(cache / 'personal_importance.csv', index=False)
    return model
