import unittest

import numpy as np

from isobenchr.metrics import (
    benjamini_hochberg,
    cluster_bootstrap_average_precision,
    weighted_average_precision,
    weighted_auroc,
)


class MetricTests(unittest.TestCase):
    def test_perfect_ranking(self):
        y = np.array([1, 0, 1, 0])
        score = np.array([0.9, 0.2, 0.8, 0.1])
        self.assertAlmostEqual(weighted_average_precision(y, score), 1.0)
        self.assertAlmostEqual(weighted_auroc(y, score), 1.0)

    def test_tied_auroc_is_half(self):
        self.assertAlmostEqual(weighted_auroc([1, 0], [0.5, 0.5]), 0.5)

    def test_tied_ap_is_order_invariant(self):
        left = weighted_average_precision([1, 0], [0.5, 0.5])
        right = weighted_average_precision([0, 1], [0.5, 0.5])
        self.assertAlmostEqual(left, 0.5)
        self.assertAlmostEqual(left, right)

    def test_weighted_ap_changes_duplicate_bias(self):
        y = [1, 1, 0]
        score = [0.6, 0.5, 0.9]
        unweighted = weighted_average_precision(y, score)
        balanced = weighted_average_precision(y, score, [0.5, 0.5, 1.0])
        self.assertNotEqual(unweighted, balanced)

    def test_bh_is_monotone_in_rank(self):
        q = benjamini_hochberg([0.04, 0.001, 0.02])
        self.assertTrue(np.all((q >= 0) & (q <= 1)))
        self.assertLessEqual(q[1], q[2])

    def test_vectorized_cluster_bootstrap(self):
        low, high = cluster_bootstrap_average_precision(
            [1, 1, 0, 0],
            [0.9, 0.8, 0.2, 0.1],
            ["g1", "g2", "g3", "g4"],
            n_bootstrap=100,
        )
        self.assertAlmostEqual(low, 1.0)
        self.assertAlmostEqual(high, 1.0)


if __name__ == "__main__":
    unittest.main()
