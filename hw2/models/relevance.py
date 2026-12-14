"""Weak relevance supervision, anchor-disjoint evaluation and teacher-feature ablation."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .data import stable_seed


RELEVANCE_FEATURES = ['cf_cosine', 'anchor_pop', 'item_pop', 'item_ctr',
                      'title_length_diff', 'content_length_diff']


def classification_metrics(y, p, threshold):
    predicted = p >= threshold
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                precision=precision_score(y, predicted, zero_division=0),
                recall=recall_score(y, predicted, zero_division=0),
                f1=f1_score(y, predicted, zero_division=0))


def train_relevance(frame, config, cache):
    path = cache / 'relevance_scores.npz'
    if path.exists():
        saved = np.load(path)
        frame['relevance'] = saved['scores']
        threshold = float(saved['threshold'])
        return frame, threshold, pd.read_csv(cache / 'relevance_metrics.csv')
    # All pairs for a given anchor go to exactly one fold.
    folds = np.array([stable_seed(i, config['seed']) % 10 for i in range(frame.anchor.max() + 1)])
    rng = np.random.default_rng(config['seed'])
    selected = rng.choice(len(frame), min(150000, len(frame)), replace=False)
    sample = frame.iloc[selected]
    train, val, test = [sample.loc[mask] for mask in
                        (folds[sample.anchor] < 6, (folds[sample.anchor] >= 6) & (folds[sample.anchor] < 8),
                         folds[sample.anchor] >= 8)]
    rows = []
    threshold = None
    for name, features in [('without_teacher_features', RELEVANCE_FEATURES),
                           ('with_teacher_features_ablation', RELEVANCE_FEATURES + ['lexical_cosine', 'semantic_cosine'])]:
        model = CatBoostClassifier(iterations=config['cat_iterations'], depth=6, learning_rate=0.08,
                                   loss_function='Logloss', eval_metric='AUC', random_seed=config['seed'],
                                   thread_count=config['threads'], verbose=False, allow_writing_files=False)
        model.fit(train[features], train.auto_label, eval_set=(val[features], val.auto_label),
                  early_stopping_rounds=35)
        val_p = model.predict_proba(val[features])[:, 1]
        thresholds = np.linspace(0.05, 0.8, 31)
        best = max(thresholds, key=lambda t: f1_score(val.auto_label, val_p >= t, zero_division=0))
        p = model.predict_proba(test[features])[:, 1]
        rows.append(dict(model=name, threshold=best, train_pairs=len(train), validation_pairs=len(val),
                         heldout_pairs=len(test), positive_rate=float(test.auto_label.mean()),
                         **classification_metrics(test.auto_label, p, best)))
        if name == 'without_teacher_features':
            threshold = float(best)
            frame['relevance'] = model.predict_proba(frame[features])[:, 1].astype('float32')
            model.save_model(str(cache / 'relevance.cbm'))
            importance = pd.DataFrame({'feature': features, 'importance': model.feature_importances_})
            importance.to_csv(cache / 'relevance_importance.csv', index=False)
            kept = p >= threshold
            rows[-1].update(related_before=float(test.auto_label.mean()),
                            related_after=float(test.auto_label[kept].mean()) if kept.any() else 0,
                            retained_fraction=float(kept.mean()))
    np.savez(path, scores=frame.relevance.to_numpy(), threshold=threshold)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(cache / 'relevance_metrics.csv', index=False)
    return frame, threshold, metrics
