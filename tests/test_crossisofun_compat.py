import unittest
import tempfile
from pathlib import Path

from isobenchr.crossisofun import import_crossisofun_demo
from isobenchr.io import read_table, read_yaml, validate_inputs

try:
    import torch
except ImportError:  # pragma: no cover - base benchmark does not require torch
    torch = None


@unittest.skipIf(torch is None, "torch is optional")
class CrossIsoFunCompatTests(unittest.TestCase):
    def test_scatter_max_last_dimension(self):
        from torch_scatter import scatter_max

        source = torch.tensor([[1.0, 5.0, 2.0, 4.0], [8.0, 1.0, 3.0, 2.0]])
        index = torch.tensor([0, 0, 1, 1])
        values, _ = scatter_max(source, index, dim=-1)
        expected = torch.tensor([[5.0, 4.0], [8.0, 3.0]])
        self.assertTrue(torch.equal(values, expected))


class CrossIsoFunAdapterTests(unittest.TestCase):
    def test_output_matrix_adapter_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary) / "CrossIsoFun"
            demo = repository / "data_demo"
            (demo / "train_feature").mkdir(parents=True)
            (demo / "test_feature").mkdir(parents=True)
            (demo / "train_label" / "goterms").mkdir(parents=True)
            (demo / "output").mkdir(parents=True)
            (demo / "train_feature" / "iso_gene.txt").write_text("tr1\tg1\n", encoding="utf-8")
            (demo / "test_feature" / "iso_gene.txt").write_text("te1\tg2\nte2\tg2\n", encoding="utf-8")
            (demo / "train_label" / "num_GO_map.txt").write_text("1\tGO:1\n", encoding="utf-8")
            (demo / "train_label" / "goterms" / "GO_1.txt").write_text("g2\n", encoding="utf-8")
            (demo / "output" / "iso_score.txt").write_text(
                "te1\tg2\t0.7\nte2\tg2\t0.8\n", encoding="utf-8"
            )
            target = Path(temporary) / "standard"
            result = import_crossisofun_demo(repository, target, commit="abc")
            validation = validate_inputs(
                read_yaml(result["paths"]["manifest"]),
                read_table(result["paths"]["samples"]),
                read_table(result["paths"]["labels"]),
                read_table(result["paths"]["predictions"]),
            )
            self.assertEqual(validation["status"], "valid")


if __name__ == "__main__":
    unittest.main()
