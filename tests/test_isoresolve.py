import tempfile
import unittest
from pathlib import Path

from isobenchr.io import read_table, read_yaml, validate_inputs
from isobenchr.isoresolve import import_isoresolve_demo


class IsoResolveAdapterTests(unittest.TestCase):
    def test_official_demo_adapter_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary) / "IsoResolve"
            data = repository / "data" / "goterm_traintest"
            output = repository / "output_traintest"
            data.mkdir(parents=True)
            output.mkdir(parents=True)
            (data / "train_iso.tsv").write_text("tr1\tg1\t0.1\n", encoding="utf-8")
            (data / "test_iso.tsv").write_text("te1\tg2\t0.2\nte2\tg2\t0.3\n", encoding="utf-8")
            (data / "test_label.label").write_text("g2\t1\t1\n", encoding="utf-8")
            (output / "goterm_traintest.isoresolve.iso.score").write_text(
                "te1\tg2\t0.7\nte2\tg2\t0.8\n", encoding="utf-8"
            )
            (output / "goterm_traintest.isoresolve.auc.auprc").write_text(
                "AUC\t0.8\nAUPRC\t0.6\nAopt\t2\n", encoding="utf-8"
            )
            target = Path(temporary) / "standard"
            result = import_isoresolve_demo(repository, target, commit="abc")
            manifest = read_yaml(result["paths"]["manifest"])
            samples = read_table(result["paths"]["samples"])
            labels = read_table(result["paths"]["labels"])
            predictions = read_table(result["paths"]["predictions"])
            validation = validate_inputs(manifest, samples, labels, predictions)
            self.assertEqual(validation["status"], "valid")
            self.assertEqual(result["native_reported_metrics"]["AUPRC"], 0.6)


if __name__ == "__main__":
    unittest.main()

