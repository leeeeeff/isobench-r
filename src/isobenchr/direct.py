from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .errors import IsoBenchError
from .io import read_table, read_yaml, write_json, write_table
from .metrics import (
    benjamini_hochberg,
    cluster_bootstrap,
    safe_spearman,
    weighted_average_precision,
    weighted_auroc,
)


DIRECT_REQUIRED = {
    "pair_id",
    "gene_id",
    "assay",
    "endpoint",
    "observed_delta",
    "model_id",
    "score_delta",
    "is_baseline",
    "holdout_level",
    "family_heldout",
}


def import_tfiso_pairs(
    scored_pairs_path: str | Path,
    mapping_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    source = read_table(scored_pairs_path)
    mapping = read_yaml(mapping_path)
    rows = []
    for endpoint in mapping.get("endpoints", []):
        required = [endpoint["eligible_column"], endpoint["observed_delta_column"]]
        for model in endpoint.get("models", []):
            if "score_delta_column" in model:
                required.append(model["score_delta_column"])
        missing = sorted(set(required) - set(source.columns))
        if missing:
            raise IsoBenchError(f"TFIso source is missing mapped columns: {missing}")

        eligible = pd.to_numeric(source[endpoint["eligible_column"]], errors="coerce").fillna(0) == 1
        selected = source[eligible].copy()
        for index, row in selected.iterrows():
            observed = pd.to_numeric(pd.Series([row[endpoint["observed_delta_column"]]]), errors="coerce").iloc[0]
            if not np.isfinite(observed) or observed == 0:
                continue
            pair_id = f"{row['gene_symbol']}::{row['reference_isoform']}::{row['alternative_isoform']}"
            for model in endpoint.get("models", []):
                if model.get("derived_score") == "alternative_length_minus_reference_length":
                    score = float(row["alternative_length"]) - float(row["reference_length"])
                else:
                    score = pd.to_numeric(
                        pd.Series([row[model["score_delta_column"]]]), errors="coerce"
                    ).iloc[0]
                if not np.isfinite(score):
                    continue
                rows.append(
                    {
                        "pair_id": pair_id,
                        "gene_id": str(row["gene_symbol"]),
                        "family_id": str(row.get("family_id", "")),
                        "reference_isoform": str(row["reference_isoform"]),
                        "alternative_isoform": str(row["alternative_isoform"]),
                        "assay": endpoint["assay"],
                        "endpoint": endpoint["endpoint"],
                        "observed_delta": float(observed),
                        "model_id": model["model_id"],
                        "score_delta": float(score),
                        "is_baseline": bool(model.get("baseline", False)),
                        "holdout_level": str(mapping.get("holdout_level", "unknown")),
                        "family_heldout": bool(mapping.get("family_heldout", False)),
                    }
                )
    output = pd.DataFrame(rows)
    if output.empty:
        raise IsoBenchError("TFIso mapping produced no eligible model-pair rows")
    write_table(output, output_path)
    return output


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"1", "true", "yes"})


def _permutation_p(group: pd.DataFrame, observed_ap: float, n_permutation: int, seed: int) -> float:
    if n_permutation <= 0 or not np.isfinite(observed_ap):
        return float("nan")
    rng = np.random.default_rng(seed)
    genes = group["gene_id"].astype(str).unique()
    y = (group["observed_delta"].to_numpy(dtype=float) > 0).astype(int)
    scores = group["score_delta"].to_numpy(dtype=float)
    gene_values = group["gene_id"].astype(str).to_numpy()
    extreme = 0
    for _ in range(n_permutation):
        flips = dict(zip(genes, rng.choice([-1.0, 1.0], size=len(genes))))
        permuted_scores = scores * np.array([flips[gene] for gene in gene_values])
        value = weighted_average_precision(y, permuted_scores)
        if np.isfinite(value) and value >= observed_ap:
            extreme += 1
    return float((extreme + 1) / (n_permutation + 1))


def _paired_ap_delta_bootstrap(
    model: pd.DataFrame,
    baseline: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> tuple[float, float, float, int]:
    merged = model.merge(
        baseline[["pair_id", "score_delta"]],
        on="pair_id",
        how="inner",
        suffixes=("_model", "_baseline"),
    )
    if merged.empty:
        return float("nan"), float("nan"), float("nan"), 0
    y = (merged["observed_delta"].to_numpy(dtype=float) > 0).astype(int)
    model_score = merged["score_delta_model"].to_numpy(dtype=float)
    baseline_score = merged["score_delta_baseline"].to_numpy(dtype=float)
    delta = weighted_average_precision(y, model_score) - weighted_average_precision(y, baseline_score)

    def statistic(indices):
        return weighted_average_precision(y[indices], model_score[indices]) - weighted_average_precision(
            y[indices], baseline_score[indices]
        )

    low, high = cluster_bootstrap(merged["gene_id"], statistic, bootstrap, seed)
    return float(delta), low, high, int(len(merged))


def evaluate_direct(
    direct_path: str | Path,
    output_dir: str | Path,
    bootstrap: int = 2000,
    permutation: int = 5000,
    seed: int = 2718,
) -> dict[str, Any]:
    data = read_table(direct_path)
    missing = sorted(DIRECT_REQUIRED - set(data.columns))
    if missing:
        raise IsoBenchError(f"direct assay table is missing columns: {missing}")
    data = data.copy()
    data["is_baseline"] = _as_bool(data["is_baseline"])
    data["family_heldout"] = _as_bool(data["family_heldout"])
    for column in ("observed_delta", "score_delta"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data[np.isfinite(data["observed_delta"]) & np.isfinite(data["score_delta"])]
    data = data[data["observed_delta"] != 0]

    rows = []
    for keys, group in data.groupby(["assay", "endpoint", "model_id"], sort=True):
        y = (group["observed_delta"].to_numpy(dtype=float) > 0).astype(int)
        score = group["score_delta"].to_numpy(dtype=float)
        correct = np.sign(group["observed_delta"]) == np.sign(group["score_delta"])
        ap = weighted_average_precision(y, score)

        def ap_stat(indices):
            return weighted_average_precision(y[indices], score[indices])

        low, high = cluster_bootstrap(group["gene_id"], ap_stat, bootstrap, seed)
        rows.append(
            {
                "assay": keys[0],
                "endpoint": keys[1],
                "model_id": keys[2],
                "is_baseline": bool(group["is_baseline"].all()),
                "n_pairs": int(len(group)),
                "n_genes": int(group["gene_id"].nunique()),
                "direction_prevalence": float(np.mean(y)),
                "auprc": ap,
                "auprc_ci_low": low,
                "auprc_ci_high": high,
                "auroc": weighted_auroc(y, score),
                "sign_accuracy": float(np.mean(correct)),
                "spearman": safe_spearman(group["observed_delta"], group["score_delta"]),
                "permutation_p": _permutation_p(group, ap, permutation, seed),
                "holdout_level": str(group["holdout_level"].iloc[0]),
                "family_heldout": bool(group["family_heldout"].all()),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics["permutation_q"] = benjamini_hochberg(metrics["permutation_p"])

    comparison_rows = []
    for keys, endpoint_data in data.groupby(["assay", "endpoint"], sort=True):
        baseline_metrics = metrics[
            (metrics["assay"] == keys[0])
            & (metrics["endpoint"] == keys[1])
            & metrics["is_baseline"]
        ]
        if baseline_metrics.empty:
            continue
        baseline_id = baseline_metrics.sort_values("auprc", ascending=False).iloc[0]["model_id"]
        baseline = endpoint_data[endpoint_data["model_id"] == baseline_id]
        for model_id, model in endpoint_data[~endpoint_data["is_baseline"]].groupby("model_id"):
            delta, low, high, n_paired = _paired_ap_delta_bootstrap(
                model, baseline, bootstrap, seed
            )
            model_metric = metrics[
                (metrics["assay"] == keys[0])
                & (metrics["endpoint"] == keys[1])
                & (metrics["model_id"] == model_id)
            ].iloc[0]
            statistical_pass = bool(
                np.isfinite(low) and low > 0 and model_metric["permutation_q"] < 0.05
            )
            if statistical_pass and bool(model_metric["family_heldout"]):
                status = "supported"
            elif statistical_pass:
                status = "provisional"
            else:
                status = "unsupported"
            comparison_rows.append(
                {
                    "assay": keys[0],
                    "endpoint": keys[1],
                    "model_id": model_id,
                    "strongest_baseline": baseline_id,
                    "n_paired": n_paired,
                    "auprc_improvement": delta,
                    "improvement_ci_low": low,
                    "improvement_ci_high": high,
                    "D_status": status,
                }
            )
    comparisons = pd.DataFrame(comparison_rows)
    evidence = []
    for model_id in sorted(data.loc[~data["is_baseline"], "model_id"].unique()):
        statuses = comparisons.loc[comparisons["model_id"] == model_id, "D_status"].tolist()
        if "supported" in statuses:
            status = "supported"
        elif "provisional" in statuses:
            status = "provisional"
        elif statuses:
            status = "unsupported"
        else:
            status = "not_evaluated"
        evidence.append({"model_id": model_id, "D": status})

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_table(metrics, output_dir / "direct_metrics.tsv")
    write_table(comparisons, output_dir / "direct_baseline_comparisons.tsv")
    write_table(pd.DataFrame(evidence), output_dir / "direct_evidence.tsv")
    result = {
        "schema_version": "1.0",
        "status": "complete",
        "bootstrap_replicates": bootstrap,
        "permutation_replicates": permutation,
        "seed": seed,
        "cohort": {
            "pairs": int(data["pair_id"].nunique()),
            "genes": int(data["gene_id"].nunique()),
            "models": int(data["model_id"].nunique()),
            "endpoints": int(data[["assay", "endpoint"]].drop_duplicates().shape[0]),
        },
        "evidence_cards": evidence,
        "artifacts": {
            "direct_metrics": "direct_metrics.tsv",
            "direct_baseline_comparisons": "direct_baseline_comparisons.tsv",
            "direct_evidence": "direct_evidence.tsv",
        },
    }
    write_json(result, output_dir / "direct_evaluation.json")
    return result
