from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .errors import IsoBenchError
from .io import write_table


def import_isoresolve_demo(
    repository: str | Path,
    output_dir: str | Path,
    commit: str = "unknown",
    label_id: str = "official-demo-target",
) -> dict[str, Any]:
    repository = Path(repository)
    output_dir = Path(output_dir)
    input_dir = repository / "data" / "goterm_traintest"
    score_path = repository / "output_traintest" / "goterm_traintest.isoresolve.iso.score"
    native_metric_path = repository / "output_traintest" / "goterm_traintest.isoresolve.auc.auprc"
    required = [
        input_dir / "train_iso.tsv",
        input_dir / "test_iso.tsv",
        input_dir / "test_label.label",
        score_path,
        native_metric_path,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise IsoBenchError(f"IsoResolve demo inputs/outputs are missing: {missing}")

    sample_parts = []
    for split in ("train", "test"):
        frame = pd.read_csv(input_dir / f"{split}_iso.tsv", sep="\t", header=None, usecols=[0, 1])
        frame.columns = ["isoform_id", "gene_id"]
        frame["species"] = "Mus musculus"
        frame["split"] = split
        frame["sequence_sha256"] = ""
        frame["homology_cluster"] = ""
        sample_parts.append(frame)
    samples = pd.concat(sample_parts, ignore_index=True)

    native_labels = pd.read_csv(input_dir / "test_label.label", sep="\t", header=None)
    if native_labels.shape[1] < 3:
        raise IsoBenchError("IsoResolve test_label.label must have at least three columns")
    labels = native_labels[[0, 2]].copy()
    labels.columns = ["entity_id", "value"]
    labels = labels.drop_duplicates("entity_id", keep="last")
    labels["label_id"] = label_id
    labels["label_level"] = "gene"
    labels["provenance"] = "IsoResolve-official-demo-gene-inherited"
    labels = labels[["entity_id", "label_id", "value", "label_level", "provenance"]]

    scores = pd.read_csv(score_path, sep="\t", header=None)
    if scores.shape[1] < 3:
        raise IsoBenchError("IsoResolve iso.score must have three columns")
    predictions = scores[[0, 2]].copy()
    predictions.columns = ["isoform_id", "score"]
    predictions["model_id"] = "IsoResolve"
    predictions["run_id"] = "native-official-demo"
    predictions["seed"] = 0
    predictions["label_id"] = label_id
    predictions = predictions[
        ["model_id", "run_id", "seed", "isoform_id", "label_id", "score"]
    ]

    native_metrics: dict[str, float] = {}
    with native_metric_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            key, _, value = line.strip().partition("\t")
            if key in {"AUC", "AUPRC", "Aopt"}:
                native_metrics[key] = float(value)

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
        "model_id": "IsoResolve",
        "version": commit,
        "protocol": "native-official-demo",
        "score_semantics": "probability",
        "implementation": "official_public_code",
        "source_commit": commit,
        "native_reported_metrics": native_metrics,
        "native_headlines": [
            {
                "name": "official_AUC",
                "field": "macro_auroc",
                "operator": "gene_max",
                "cohort": "all",
                "reported": native_metrics.get("AUC"),
                "absolute_tolerance": 0.02,
            },
            {
                "name": "official_AUPRC",
                "field": "macro_auprc",
                "operator": "gene_max",
                "cohort": "all",
                "reported": native_metrics.get("AUPRC"),
                "absolute_tolerance": 0.02,
            },
        ],
        "label_semantics": "gene-inherited",
    }
    with paths["manifest"].open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return {
        "paths": {key: str(value) for key, value in paths.items()},
        "native_reported_metrics": native_metrics,
        "isoforms": int(len(scores)),
        "genes": int(samples.loc[samples["split"] == "test", "gene_id"].nunique()),
    }
