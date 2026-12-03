from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .errors import IsoBenchError
from .io import write_table


def import_crossisofun_demo(
    repository: str | Path,
    output_dir: str | Path,
    commit: str = "unknown",
) -> dict[str, Any]:
    repository = Path(repository)
    demo = repository / "data_demo"
    score_path = demo / "output" / "iso_score.txt"
    go_map_path = demo / "train_label" / "num_GO_map.txt"
    required = [
        demo / "train_feature" / "iso_gene.txt",
        demo / "test_feature" / "iso_gene.txt",
        go_map_path,
        score_path,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise IsoBenchError(
            "CrossIsoFun import requires a completed official demo; missing: " + str(missing)
        )

    sample_parts = []
    for split in ("train", "test"):
        frame = pd.read_csv(demo / f"{split}_feature" / "iso_gene.txt", sep="\t", header=None, usecols=[0, 1])
        frame.columns = ["isoform_id", "gene_id"]
        frame["species"] = "Homo sapiens"
        frame["split"] = split
        frame["sequence_sha256"] = ""
        frame["homology_cluster"] = ""
        sample_parts.append(frame)
    samples = pd.concat(sample_parts, ignore_index=True)

    mapping = pd.read_csv(go_map_path, sep="\t", header=None)
    terms = mapping.sort_values(0)[1].astype(str).tolist()
    test_genes = sample_parts[1]["gene_id"].astype(str).drop_duplicates().tolist()
    label_rows = []
    goterm_dir = demo / "train_label" / "goterms"
    for term in terms:
        positive_path = goterm_dir / f"{term.replace(':', '_')}.txt"
        if not positive_path.exists():
            raise IsoBenchError(f"CrossIsoFun GO positive list is missing: {positive_path}")
        positives = set(
            pd.read_csv(positive_path, sep="\t", header=None).iloc[:, 0].astype(str).tolist()
        )
        for gene in test_genes:
            label_rows.append(
                {
                    "entity_id": gene,
                    "label_id": term,
                    "value": int(gene in positives),
                    "label_level": "gene",
                    "provenance": "CrossIsoFun-official-demo-gene-inherited",
                }
            )
    labels = pd.DataFrame(label_rows)

    scores = pd.read_csv(score_path, sep="\t", header=None)
    if scores.shape[1] != len(terms) + 2:
        raise IsoBenchError(
            f"CrossIsoFun iso_score has {scores.shape[1] - 2} score columns; expected {len(terms)}"
        )
    prediction_rows = []
    for row in range(len(scores)):
        isoform = str(scores.iloc[row, 0])
        for column, term in enumerate(terms, start=2):
            prediction_rows.append(
                {
                    "model_id": "CrossIsoFun",
                    "run_id": "native-official-demo",
                    "seed": 0,
                    "isoform_id": isoform,
                    "label_id": term,
                    "score": float(scores.iloc[row, column]),
                }
            )
    predictions = pd.DataFrame(prediction_rows)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "samples": output_dir / "samples.tsv",
        "labels": output_dir / "labels.tsv",
        "predictions": output_dir / "predictions.tsv",
        "manifest": output_dir / "manifest.yaml",
    }
    write_table(samples, paths["samples"])
    write_table(labels, paths["labels"])
    write_table(predictions, paths["predictions"])
    manifest = {
        "model_id": "CrossIsoFun",
        "version": commit,
        "protocol": "native-official-demo",
        "score_semantics": "probability",
        "implementation": "official_public_code_with_scatter_max_compatibility_shim",
        "source_commit": commit,
        "label_semantics": "gene-inherited",
        "compatibility_note": "Official source unchanged; torch_scatter value reduction supplied by torch.scatter_reduce_ shim.",
    }
    with paths["manifest"].open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return {
        "paths": {key: str(value) for key, value in paths.items()},
        "isoforms": int(len(scores)),
        "genes": int(len(test_genes)),
        "terms": int(len(terms)),
    }

