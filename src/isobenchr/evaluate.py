from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import sha256_file, write_json, write_table
from .leakage import audit_leakage
from .metrics import (
    cluster_bootstrap,
    cluster_bootstrap_average_precision,
    expected_calibration_error,
    fmax_score,
    mean_rank_stability,
    safe_spearman,
    weighted_average_precision,
    weighted_auroc,
)


OPERATORS = ("isoform_row", "gene_balanced", "gene_max", "gene_mean")
SHORTCUT_COLUMNS = (
    "sequence_length",
    "sequence_divergence",
    "expression_magnitude",
    "network_degree",
    "domain_count",
)


def _expand_labels(samples: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    gene = labels[labels["label_level"] == "gene"].merge(
        samples[["isoform_id", "gene_id"]], left_on="entity_id", right_on="gene_id", how="inner"
    )
    gene = gene[["isoform_id", "label_id", "value", "label_level", "provenance"]]
    isoform = labels[labels["label_level"] == "isoform"].copy()
    isoform["isoform_id"] = isoform["entity_id"].astype(str)
    isoform = isoform[["isoform_id", "label_id", "value", "label_level", "provenance"]]
    expanded = pd.concat([gene, isoform], ignore_index=True)
    expanded["isoform_id"] = expanded["isoform_id"].astype(str)
    return expanded


def _cohort(frame: pd.DataFrame, cohort: str) -> pd.DataFrame:
    if cohort == "all":
        return frame
    if cohort == "SIG":
        return frame[frame["isoform_count"] == 1]
    return frame[frame["isoform_count"] > 1]


def _operator_frame(frame: pd.DataFrame, operator: str):
    if operator == "isoform_row":
        return frame["value"].to_numpy(), frame["score"].to_numpy(), np.ones(len(frame)), frame
    if operator == "gene_balanced":
        counts = frame.groupby("gene_id")["isoform_id"].transform("nunique").to_numpy()
        return frame["value"].to_numpy(), frame["score"].to_numpy(), 1.0 / counts, frame
    reducer = "max" if operator == "gene_max" else "mean"
    reduced = frame.groupby("gene_id", as_index=False).agg(value=("value", "max"), score=("score", reducer))
    return reduced["value"].to_numpy(), reduced["score"].to_numpy(), np.ones(len(reduced)), reduced


def _metric_row(
    frame: pd.DataFrame,
    operator: str,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    y, score, weight, operated = _operator_frame(frame, operator)
    prevalence = float(np.average(y, weights=weight)) if np.sum(weight) else float("nan")
    auprc = weighted_average_precision(y, score, weight)
    auroc = weighted_auroc(y, score, weight)
    fmax = fmax_score(y, score, weight)
    ece = expected_calibration_error(y, score, weight)

    group_values = operated["gene_id"].astype(str).to_numpy()

    ci_low, ci_high = cluster_bootstrap_average_precision(
        y, score, group_values, weight, bootstrap, seed
    )
    return {
        "n_rows": int(len(y)),
        "n_genes": int(frame["gene_id"].nunique()),
        "n_positive": int(np.sum(y == 1)),
        "prevalence": prevalence,
        "auprc": auprc,
        "auprc_ci_low": ci_low,
        "auprc_ci_high": ci_high,
        "auroc": auroc,
        "fmax": fmax,
        "ece": ece,
    }


def _resolution_audit(
    raw_predictions: pd.DataFrame,
    merged: pd.DataFrame,
    samples: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    shortcuts = [column for column in SHORTCUT_COLUMNS if column in samples.columns]
    group_columns = ["model_id", "run_id", "label_id"]
    for keys, group in merged.groupby(group_columns, sort=True):
        model_id, run_id, label_id = keys
        mig = group[group["isoform_count"] > 1]
        per_gene = []
        for _, gene in mig.groupby("gene_id"):
            values = gene["score"].to_numpy(dtype=float)
            per_gene.append(
                {
                    "std": float(np.std(values)),
                    "cv": float(np.std(values) / (abs(np.mean(values)) + 1e-12)),
                }
            )
        base = {
            "model_id": model_id,
            "run_id": run_id,
            "label_id": label_id,
            "n_mig_genes": int(mig["gene_id"].nunique()),
            "mean_within_gene_std": float(np.mean([row["std"] for row in per_gene])) if per_gene else np.nan,
            "mean_within_gene_cv": float(np.mean([row["cv"] for row in per_gene])) if per_gene else np.nan,
        }

        seed_group = raw_predictions[
            (raw_predictions["model_id"] == model_id)
            & (raw_predictions["run_id"] == run_id)
            & (raw_predictions["label_id"] == label_id)
        ]
        pivot = seed_group.pivot_table(index="isoform_id", columns="seed", values="score")
        base["seed_rank_stability"] = (
            mean_rank_stability(pivot.dropna().to_numpy()) if pivot.shape[1] >= 2 else np.nan
        )
        for column in shortcuts:
            base[f"shortcut_rho_{column}"] = safe_spearman(mig["score"], mig[column])
        rows.append(base)
    return pd.DataFrame(rows)


def evaluate_benchmark(
    manifest: dict[str, Any],
    samples: pd.DataFrame,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    input_paths: dict[str, str | Path],
    output_dir: str | Path,
    split: str = "test",
    bootstrap: int = 1000,
    seed: int = 1729,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = samples.copy()
    labels = labels.copy()
    predictions = predictions.copy()
    for frame, columns in (
        (samples, ["isoform_id", "gene_id"]),
        (labels, ["entity_id", "label_id"]),
        (predictions, ["model_id", "run_id", "isoform_id", "label_id"]),
    ):
        for column in columns:
            frame[column] = frame[column].astype(str)

    leakage = audit_leakage(samples, predictions)
    selected_samples = samples[samples["split"] == split].copy()
    isoform_counts = samples.groupby("gene_id")["isoform_id"].nunique().rename("isoform_count")
    selected_samples = selected_samples.merge(isoform_counts, on="gene_id", how="left")
    expanded_labels = _expand_labels(samples, labels)

    averaged = (
        predictions.groupby(["model_id", "run_id", "isoform_id", "label_id"], as_index=False)["score"]
        .mean()
    )
    merged = averaged.merge(selected_samples, on="isoform_id", how="inner")
    merged = merged.merge(expanded_labels, on=["isoform_id", "label_id"], how="inner")

    metric_rows = []
    for keys, group in merged.groupby(["model_id", "run_id", "label_id"], sort=True):
        model_id, run_id, label_id = keys
        for cohort in ("all", "SIG", "MIG"):
            subset = _cohort(group, cohort)
            if subset.empty:
                continue
            for operator in OPERATORS:
                row = {
                    "model_id": model_id,
                    "run_id": run_id,
                    "label_id": label_id,
                    "cohort": cohort,
                    "operator": operator,
                }
                row.update(_metric_row(subset, operator, bootstrap, seed))
                metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)

    numeric = [
        "prevalence",
        "auprc",
        "auroc",
        "fmax",
        "ece",
    ]
    macro = (
        metrics.groupby(["model_id", "run_id", "cohort", "operator"], as_index=False)[numeric]
        .mean(numeric_only=True)
        .rename(columns={column: f"macro_{column}" for column in numeric})
    )
    counts = metrics.groupby(["model_id", "run_id", "cohort", "operator"], as_index=False).agg(
        n_terms=("label_id", "nunique"),
        n_genes=("n_genes", "max"),
        mean_term_auprc_ci_low=("auprc_ci_low", "mean"),
        mean_term_auprc_ci_high=("auprc_ci_high", "mean"),
    )
    macro = macro.merge(counts, on=["model_id", "run_id", "cohort", "operator"])

    sensitivity_rows = []
    for keys, group in macro[macro["cohort"] == "all"].groupby(["model_id", "run_id"]):
        lookup = dict(zip(group["operator"], group["macro_auprc"]))
        finite = [value for value in lookup.values() if np.isfinite(value)]
        sensitivity_rows.append(
            {
                "model_id": keys[0],
                "run_id": keys[1],
                "operator_auprc_range": max(finite) - min(finite) if finite else np.nan,
                "gene_balanced_minus_isoform_row": lookup.get("gene_balanced", np.nan)
                - lookup.get("isoform_row", np.nan),
                "gene_max_minus_isoform_row": lookup.get("gene_max", np.nan)
                - lookup.get("isoform_row", np.nan),
                "gene_mean_minus_isoform_row": lookup.get("gene_mean", np.nan)
                - lookup.get("isoform_row", np.nan),
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    resolution = _resolution_audit(predictions, merged, selected_samples)

    reproduction = []
    for headline in manifest.get("native_headlines", []):
        match = macro[
            (macro["cohort"] == headline["cohort"])
            & (macro["operator"] == headline["operator"])
        ]
        if "model_id" in headline:
            match = match[match["model_id"] == headline["model_id"]]
        observed = float(match.iloc[0][headline["field"]]) if len(match) == 1 else np.nan
        reported = headline.get("reported")
        tolerance = float(headline.get("absolute_tolerance", 0.02))
        delta = abs(observed - float(reported)) if reported is not None and np.isfinite(observed) else np.nan
        reproduction.append(
            {
                "name": headline["name"],
                "operator": headline["operator"],
                "cohort": headline["cohort"],
                "field": headline["field"],
                "reported": reported,
                "observed": observed,
                "absolute_delta": delta,
                "absolute_tolerance": tolerance,
                "status": "reproduced" if np.isfinite(delta) and delta <= tolerance else "not_reproduced",
            }
        )
    reproduction_status = (
        "reproduced"
        if reproduction and all(row["status"] == "reproduced" for row in reproduction)
        else "not_reproduced" if reproduction else "not_applicable"
    )

    evidence = []
    for model_id, group in merged.groupby("model_id"):
        evidence.append(
            {
                "model_id": model_id,
                "G": reproduction_status if len(merged["model_id"].unique()) == 1 else "measured",
                "R": "audited" if not resolution[resolution["model_id"] == model_id].empty else "not_evaluated",
                "D": "not_evaluated",
                "claim_note": "Inherited gene labels do not establish sibling-isoform correctness.",
            }
        )

    write_table(metrics, output_dir / "term_metrics.tsv")
    write_table(macro, output_dir / "macro_metrics.tsv")
    write_table(sensitivity, output_dir / "operator_sensitivity.tsv")
    write_table(resolution, output_dir / "resolution_audit.tsv")
    write_table(pd.DataFrame(evidence), output_dir / "evidence_cards.tsv")
    if reproduction:
        write_table(pd.DataFrame(reproduction), output_dir / "native_reproduction.tsv")

    result = {
        "schema_version": "1.0",
        "status": "complete",
        "protocol": manifest["protocol"],
        "split": split,
        "bootstrap_replicates": bootstrap,
        "seed": seed,
        "input_sha256": {name: sha256_file(path) for name, path in input_paths.items()},
        "cohort": {
            "isoforms": int(selected_samples["isoform_id"].nunique()),
            "genes": int(selected_samples["gene_id"].nunique()),
            "SIG_genes": int(selected_samples.loc[selected_samples["isoform_count"] == 1, "gene_id"].nunique()),
            "MIG_genes": int(selected_samples.loc[selected_samples["isoform_count"] > 1, "gene_id"].nunique()),
            "models": int(merged["model_id"].nunique()),
            "labels": int(merged["label_id"].nunique()),
        },
        "leakage": leakage,
        "native_reproduction_status": reproduction_status,
        "native_reproduction": reproduction,
        "evidence_cards": evidence,
        "artifacts": {
            "term_metrics": "term_metrics.tsv",
            "macro_metrics": "macro_metrics.tsv",
            "operator_sensitivity": "operator_sensitivity.tsv",
            "resolution_audit": "resolution_audit.tsv",
            "evidence_cards": "evidence_cards.tsv",
            **({"native_reproduction": "native_reproduction.tsv"} if reproduction else {}),
        },
    }
    write_json(result, output_dir / "evaluation.json")
    return result
