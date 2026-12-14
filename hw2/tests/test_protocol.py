"""Small tests for the evaluation conventions and explicit ranking pairs."""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from models.lightgcn import LightGCN
from models.metrics import ranking_metrics
from models.ranking import winner_loser_pairs
from pipeline import summarize_attractiveness


class ProtocolTests(unittest.TestCase):
    def test_missed_targets_stay_in_denominator(self):
        recall, ndcg = ranking_metrics([1, 9], {1, 2, 3}, k=10)
        self.assertAlmostEqual(recall, 1 / 3)
        self.assertAlmostEqual(ndcg, 1 / (1 + 1 / np.log2(3) + 1 / np.log2(4)))
        self.assertEqual(ranking_metrics([], {1}), (0., 0.))

    def test_pair_labels_and_groups(self):
        frame = pd.DataFrame({'user': [0, 0, 0, 1, 1], 'anchor': [2, 2, 3, 4, 4],
                              'label': [1, 0, 0, 0, 1]})
        pairs = winner_loser_pairs(frame, ['user', 'anchor'], seed=42)
        self.assertEqual(len(pairs), 2)
        for winner, loser in pairs:
            self.assertEqual(frame.loc[winner, 'label'], 1)
            self.assertEqual(frame.loc[loser, 'label'], 0)
            self.assertEqual(frame.loc[winner, ['user', 'anchor']].tolist(),
                             frame.loc[loser, ['user', 'anchor']].tolist())

    def test_sparse_normalized_propagation(self):
        model = LightGCN(2, 3, np.array([[0, 0], [0, 1], [1, 1]]), dim=2, layers=1)
        self.assertTrue(model.graph.is_sparse)
        # A tiny dense reference is only a unit-test fixture, not a catalog matrix.
        expected = (model.embedding.weight + model.graph.to_dense() @ model.embedding.weight) / 2
        users, items = model()
        torch.testing.assert_close(torch.cat([users, items]), expected)
        users.sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)

    def test_group_with_no_retrieved_target_gets_zero(self):
        data = dict(history=[{0: 1}, {0: 1}], attraction=[{}, {}], validation=[{1: 1}, {1: 1}])
        row = dict(user=0, anchor=0, observed_pairs=1, positives=1, negatives=0)
        for score in ['relevance', 'attractiveness']:
            row[score + '_ndcg10_conditional'] = 1.
            row[score + '_ndcg10_all_targets'] = 1.
        groups, metrics = summarize_attractiveness(pd.DataFrame([row]), data, [[0], [0]])
        self.assertEqual(len(groups), 2)
        self.assertTrue((metrics.NDCG10_all_targets == .5).all())


if __name__ == '__main__':
    unittest.main()
