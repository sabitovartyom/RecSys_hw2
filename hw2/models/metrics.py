"""Binary metrics: denominator includes every eligible positive, retrieved or missed."""
import numpy as np


def ranking_metrics(recommended, targets, k=10):
    recommended = list(recommended)[:k]
    if not targets:
        return np.nan, np.nan
    hits = np.array([i in targets for i in recommended], dtype=float)
    dcg = (hits / np.log2(np.arange(len(hits)) + 2)).sum()
    ideal = (1 / np.log2(np.arange(min(k, len(targets))) + 2)).sum()
    return float(hits.sum() / len(targets)), float(dcg / ideal)


def group_ndcg(frame, score):
    """Conditional on observed pairs; the exact same rows for both score columns."""
    targets = set(frame.loc[frame.label == 1, 'item'])
    order = frame.sort_values([score, 'item'], ascending=[False, True]).item
    return ranking_metrics(order, targets, 10)[1]
