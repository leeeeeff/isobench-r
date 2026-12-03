from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from .errors import IsoBenchError


SAMPLE_REQUIRED = {
    "isoform_id",
    "gene_id",
    "species",
    "split",
    "sequence_sha256",
    "homology_cluster",
}
LABEL_REQUIRED = {"entity_id", "label_id", "value", "label_level", "provenance"}
PREDICTION_REQUIRED = {
    "model_id",
    "run_id",
    "seed",
    "isoform_id",
    "label_id",
    "score",
}
MANIFEST_REQUIRED = {"model_id", "version", "protocol", "score_semantics"}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise IsoBenchError(f"Input does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            return pd.read_parquet(path)
        except ImportError as exc:
            raise IsoBenchError(
                "Parquet input requires pyarrow or fastparquet; use TSV/CSV otherwise"
            ) from exc
    if suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_csv(path, sep="\t")


def write_table(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            frame.to_parquet(path, index=False)
        except ImportError as exc:
            raise IsoBenchError(
                "Parquet output requires pyarrow or fastparquet; choose .tsv"
            ) from exc
    elif path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_csv(path, sep="\t", index=False)


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise IsoBenchError(f"YAML input does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise IsoBenchError(f"Expected a mapping in {path}")
    return data


def write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise IsoBenchError(f"{name} is missing required columns: {missing}")


def _require_nonempty(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    bad = []
    for column in columns:
        series = frame[column]
        if series.isna().any() or series.astype(str).str.strip().eq("").any():
            bad.append(column)
    if bad:
        raise IsoBenchError(f"{name} contains missing/blank values in: {bad}")


def validate_inputs(
    manifest: dict[str, Any],
    samples: pd.DataFrame,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    missing_manifest = sorted(MANIFEST_REQUIRED - set(manifest))
    if missing_manifest:
        raise IsoBenchError(f"manifest is missing keys: {missing_manifest}")

    _require_columns(samples, SAMPLE_REQUIRED, "samples")
    _require_columns(labels, LABEL_REQUIRED, "labels")
    _require_columns(predictions, PREDICTION_REQUIRED, "predictions")
    _require_nonempty(samples, ["isoform_id", "gene_id", "split"], "samples")
    _require_nonempty(labels, ["entity_id", "label_id", "label_level"], "labels")
    _require_nonempty(
        predictions, ["model_id", "run_id", "isoform_id", "label_id"], "predictions"
    )

    if samples["isoform_id"].duplicated().any():
        ids = samples.loc[samples["isoform_id"].duplicated(), "isoform_id"].head().tolist()
        raise IsoBenchError(f"samples.isoform_id must be unique; examples: {ids}")

    allowed_splits = {"train", "validation", "test"}
    unknown_splits = sorted(set(samples["split"].astype(str)) - allowed_splits)
    if unknown_splits:
        raise IsoBenchError(f"Unknown sample splits: {unknown_splits}")

    nonblank_hashes = samples["sequence_sha256"].dropna().astype(str)
    nonblank_hashes = nonblank_hashes[nonblank_hashes.str.strip().ne("")]
    if not nonblank_hashes.map(lambda value: bool(SHA256_RE.match(value))).all():
        raise IsoBenchError("sequence_sha256 must be blank or a 64-character hex digest")

    label_levels = set(labels["label_level"].astype(str))
    if not label_levels <= {"gene", "isoform"}:
        raise IsoBenchError(f"label_level must be gene or isoform, found {label_levels}")

    labels["value"] = pd.to_numeric(labels["value"], errors="coerce")
    predictions["score"] = pd.to_numeric(predictions["score"], errors="coerce")
    if labels["value"].isna().any() or not labels["value"].isin([0, 1]).all():
        raise IsoBenchError("labels.value must be binary 0/1")
    if predictions["score"].isna().any() or not np.isfinite(predictions["score"]).all():
        raise IsoBenchError("predictions.score must be finite numeric")
    if manifest["score_semantics"] == "probability":
        if not predictions["score"].between(0.0, 1.0).all():
            raise IsoBenchError("probability scores must lie in [0, 1]")

    label_key = ["entity_id", "label_id", "label_level"]
    if labels.duplicated(label_key).any():
        raise IsoBenchError(f"labels contains duplicate keys: {label_key}")
    prediction_key = ["model_id", "run_id", "seed", "isoform_id", "label_id"]
    if predictions.duplicated(prediction_key).any():
        raise IsoBenchError(f"predictions contains duplicate keys: {prediction_key}")

    sample_ids = set(samples["isoform_id"].astype(str))
    prediction_ids = set(predictions["isoform_id"].astype(str))
    unknown_prediction_ids = sorted(prediction_ids - sample_ids)
    if unknown_prediction_ids:
        raise IsoBenchError(
            f"predictions contains isoforms absent from samples: {unknown_prediction_ids[:5]}"
        )

    gene_ids = set(samples["gene_id"].astype(str))
    isoform_ids = sample_ids
    gene_entities = set(labels.loc[labels["label_level"] == "gene", "entity_id"].astype(str))
    iso_entities = set(
        labels.loc[labels["label_level"] == "isoform", "entity_id"].astype(str)
    )
    if gene_entities - gene_ids:
        raise IsoBenchError(
            f"gene labels contain unknown entities: {sorted(gene_entities - gene_ids)[:5]}"
        )
    if iso_entities - isoform_ids:
        raise IsoBenchError(
            f"isoform labels contain unknown entities: {sorted(iso_entities - isoform_ids)[:5]}"
        )

    return {
        "status": "valid",
        "n_samples": int(len(samples)),
        "n_genes": int(samples["gene_id"].nunique()),
        "n_labels": int(labels["label_id"].nunique()),
        "n_predictions": int(len(predictions)),
        "models": sorted(predictions["model_id"].astype(str).unique().tolist()),
        "runs": sorted(predictions["run_id"].astype(str).unique().tolist()),
    }

