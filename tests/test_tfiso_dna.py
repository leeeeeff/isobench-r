import importlib.util
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import average_precision_score


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_tfiso_dna_track_fast.py"
SPEC = importlib.util.spec_from_file_location("tfiso_dna_fast", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TFIsoDNABootstrapTests(unittest.TestCase):
    def test_vectorized_tie_aware_ap_matches_explicit_resampling(self):
        labels = np.asarray([1, 0, 1, 0], dtype=int)
        scores = np.asarray([0.5, 0.5, 0.2, 0.1], dtype=float)
        weights = np.asarray([[1, 1, 1, 1], [2, 0, 1, 3]], dtype=float)
        observed = MODULE.weighted_ap_distribution(labels, scores, weights)
        expected = []
        for row in weights.astype(int):
            indices = np.repeat(np.arange(len(labels)), row)
            expected.append(average_precision_score(labels[indices], scores[indices]))
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
