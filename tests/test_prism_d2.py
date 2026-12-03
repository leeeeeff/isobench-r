import unittest

import numpy as np

from isobenchr.prism_d2 import gene_validation_masks
from isobenchr.prism_d2_v17f import build_v17f_features, select_v17f_inputs


class PrismD2Tests(unittest.TestCase):
    def test_gene_validation_has_no_gene_overlap(self):
        genes = ["g1", "g1", "g2", "g3", "g3", "g4", "g5"]
        training, validation = gene_validation_masks(genes, fraction=0.4, seed=7)
        training_genes = {gene for gene, selected in zip(genes, training) if selected}
        validation_genes = {gene for gene, selected in zip(genes, validation) if selected}
        self.assertFalse(training_genes & validation_genes)
        self.assertEqual(int(training.sum() + validation.sum()), len(genes))

    def test_gene_validation_is_deterministic(self):
        genes = ["g1", "g1", "g2", "g3", "g4"]
        first = gene_validation_masks(genes, fraction=0.2, seed=11)
        second = gene_validation_masks(genes, fraction=0.2, seed=11)
        self.assertTrue((first[0] == second[0]).all())
        self.assertTrue((first[1] == second[1]).all())

    def test_v17f_delta_scaling_uses_training_scale(self):
        layer15 = np.asarray([[1.0, 2.0], [2.0, 0.0]], dtype=np.float32)
        layer30 = np.asarray([[3.0, 1.0], [0.0, 4.0]], dtype=np.float32)
        delta, scale = build_v17f_features(layer15, layer30)
        self.assertTrue(np.allclose(scale, [2.0, 4.0]))
        self.assertTrue(np.allclose(delta, [[1.0, -0.25], [-1.0, 1.0]]))

    def test_v17f_ablation_input_modes(self):
        layer15 = np.ones((2, 3), dtype=np.float32)
        layer30 = np.full((2, 3), 2.0, dtype=np.float32)
        delta = np.full((2, 3), 0.5, dtype=np.float32)
        self.assertIs(select_v17f_inputs("layer15", layer15, layer30, delta), layer15)
        self.assertIs(select_v17f_inputs("layer30", layer15, layer30, delta), layer30)
        self.assertIs(select_v17f_inputs("delta", layer15, layer30, delta), delta)
        concat = select_v17f_inputs("concat", layer15, layer30, delta)
        self.assertEqual(len(concat), 2)
        zero = select_v17f_inputs("concat_zero_delta", layer15, layer30, delta)
        self.assertTrue(np.array_equal(zero[0], np.zeros_like(delta)))
        self.assertIs(zero[1], layer30)


if __name__ == "__main__":
    unittest.main()
