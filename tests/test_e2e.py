import tempfile
import unittest
from pathlib import Path

from isobenchr.demo import generate_demo
from isobenchr.evaluate import evaluate_benchmark
from isobenchr.io import read_table, read_yaml, validate_inputs
from isobenchr.report import build_report


class EndToEndTests(unittest.TestCase):
    def test_demo_evaluation_and_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = generate_demo(root / "input")
            manifest = read_yaml(paths["manifest"])
            samples = read_table(paths["samples"])
            labels = read_table(paths["labels"])
            predictions = read_table(paths["predictions"])
            validate_inputs(manifest, samples, labels, predictions)
            result_dir = root / "results"
            result = evaluate_benchmark(
                manifest,
                samples,
                labels,
                predictions,
                {key: value for key, value in paths.items()},
                result_dir,
                bootstrap=20,
            )
            self.assertEqual(result["status"], "complete")
            self.assertTrue((result_dir / "macro_metrics.tsv").exists())
            report = root / "report.html"
            build_report(result_dir / "evaluation.json", report)
            self.assertIn("IsoBench-R", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

