import hashlib
import unittest

import pandas as pd

from isobenchr.errors import IsoBenchError
from isobenchr.io import validate_inputs


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "model_id": "m",
            "version": "1",
            "protocol": "common-core",
            "score_semantics": "probability",
        }
        self.samples = pd.DataFrame(
            [
                {
                    "isoform_id": "i1",
                    "gene_id": "g1",
                    "species": "human",
                    "split": "test",
                    "sequence_sha256": hashlib.sha256(b"i1").hexdigest(),
                    "homology_cluster": "h1",
                }
            ]
        )
        self.labels = pd.DataFrame(
            [{"entity_id": "g1", "label_id": "GO:1", "value": 1, "label_level": "gene", "provenance": "x"}]
        )
        self.predictions = pd.DataFrame(
            [{"model_id": "m", "run_id": "r", "seed": 1, "isoform_id": "i1", "label_id": "GO:1", "score": 0.8}]
        )

    def test_valid(self):
        result = validate_inputs(self.manifest, self.samples, self.labels, self.predictions)
        self.assertEqual(result["status"], "valid")

    def test_rejects_out_of_range_probability(self):
        self.predictions.loc[0, "score"] = 1.2
        with self.assertRaises(IsoBenchError):
            validate_inputs(self.manifest, self.samples, self.labels, self.predictions)

    def test_rejects_unknown_isoform(self):
        self.predictions.loc[0, "isoform_id"] = "missing"
        with self.assertRaises(IsoBenchError):
            validate_inputs(self.manifest, self.samples, self.labels, self.predictions)


if __name__ == "__main__":
    unittest.main()

