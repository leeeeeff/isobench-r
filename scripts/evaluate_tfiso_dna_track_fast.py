#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["assay_pdi_decrease"].astype(int).to_numpy()
    score = frame["loss_score"].to_numpy(float)
    return {
        "average_precision": float(average_precision_score(y, score)),
        "auroc": float(roc_auc_score(y, score)),
        "spearman_continuous_loss": float(spearmanr(frame["observed_loss"], score).statistic),
    }


def bootstrap_weights(frame: pd.DataFrame, bootstrap: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    families = sorted(frame["family_id"].astype(str).unique())
    family_index = {family: index for index, family in enumerate(families)}
    row_family = np.asarray([family_index[value] for value in frame["family_id"].astype(str)])
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(
        len(families), np.full(len(families), 1.0 / len(families)), size=bootstrap
    ).astype(float)
    return counts[:, row_family], np.asarray(families)


def weighted_ap_distribution(y: np.ndarray, score: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, kind="mergesort")
    sorted_score = score[order]
    sorted_y = y[order].astype(float)
    sorted_weights = weights[:, order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    positive_by_block = np.add.reduceat(sorted_weights * sorted_y, starts, axis=1)
    total_by_block = np.add.reduceat(sorted_weights, starts, axis=1)
    cumulative_positive = np.cumsum(positive_by_block, axis=1)
    cumulative_total = np.cumsum(total_by_block, axis=1)
    precision = np.divide(
        cumulative_positive, cumulative_total,
        out=np.zeros_like(cumulative_positive), where=cumulative_total > 0,
    )
    total_positive = cumulative_positive[:, -1]
    ap = np.divide(
        np.sum(precision * positive_by_block, axis=1), total_positive,
        out=np.full(len(weights), np.nan), where=total_positive > 0,
    )
    total_weight = cumulative_total[:, -1]
    ap[(total_positive <= 0) | (total_positive >= total_weight)] = np.nan
    return ap


def interval(values: np.ndarray) -> tuple[float, float, int]:
    valid = values[np.isfinite(values)]
    return float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975)), int(len(valid))


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized TFIso DNA direct-assay evaluation")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=8501)
    parser.add_argument(
        "--anchor-model", default=None,
        help="Optional model to compare against every other model on the same GO term",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input, sep="\t")
    data["assay_pdi_decrease"] = data["assay_pdi_decrease"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )
    pair_order = sorted(data["pair_id"].unique())
    pair_meta = data.drop_duplicates("pair_id").set_index("pair_id").reindex(pair_order).reset_index()
    weights, families = bootstrap_weights(pair_meta, args.bootstrap, args.seed)

    rows = []
    groups: dict[tuple[str, str], pd.DataFrame] = {}
    distributions: dict[tuple[str, str], np.ndarray] = {}
    observed: dict[tuple[str, str], float] = {}
    for (model, term), frame in data.groupby(["model_id", "term"], sort=True):
        frame = frame.set_index("pair_id").reindex(pair_order).reset_index()
        if frame["loss_score"].isna().any():
            raise SystemExit(f"Incomplete pair coverage for {model} {term}")
        key = (model, term)
        groups[key] = frame
        result = metrics(frame)
        y = frame["assay_pdi_decrease"].astype(int).to_numpy()
        distribution = weighted_ap_distribution(y, frame["loss_score"].to_numpy(float), weights)
        distributions[key] = distribution
        observed[key] = result["average_precision"]
        low, high, valid = interval(distribution)
        ordered = frame.sort_values("loss_score", ascending=False)
        result.update({
            "model_id": model, "term": term, "is_baseline": bool(frame["is_baseline"].iloc[0]),
            "n_pairs": int(len(frame)), "n_genes": int(frame["gene_id"].nunique()),
            "n_families": int(frame["family_id"].nunique()), "positives": int(y.sum()),
            "ap_ci_low": low, "ap_ci_high": high, "valid_bootstrap": valid,
            "top11_precision": float(ordered.head(11)["assay_pdi_decrease"].mean()),
            "top19_precision": float(ordered.head(19)["assay_pdi_decrease"].mean()),
        })
        rows.append(result)
    result_frame = pd.DataFrame(rows).sort_values(
        ["term", "average_precision"], ascending=[True, False]
    )

    baseline_keys = [key for key in groups if key[1] == "GLOBAL"]
    comparisons = []

    def add_comparison(key_a: tuple[str, str], key_b: tuple[str, str], kind: str) -> None:
        difference = distributions[key_a] - distributions[key_b]
        low, high, valid = interval(difference)
        comparisons.append({
            "model_a": key_a[0], "term": key_a[1], "model_b": key_b[0],
            "comparison_type": kind, "n_paired": len(pair_order),
            "delta_ap_a_minus_b": observed[key_a] - observed[key_b],
            "ci_low": low, "ci_high": high, "valid_bootstrap": valid,
        })

    for key_a in groups:
        if key_a[1] == "GLOBAL":
            continue
        for key_b in baseline_keys:
            add_comparison(key_a, key_b, "model_vs_baseline")
        prism_key = (f"PRISM-{key_a[1]}", key_a[1])
        if prism_key in groups and key_a != prism_key:
            add_comparison(key_a, prism_key, "external_vs_PRISM")

    if args.anchor_model:
        anchor_keys = [key for key in groups if key[0] == args.anchor_model]
        if not anchor_keys:
            raise SystemExit(f"Anchor model not found: {args.anchor_model}")
        for anchor_key in anchor_keys:
            for other_key in groups:
                if other_key == anchor_key:
                    continue
                if other_key[1] in {anchor_key[1], "GLOBAL"}:
                    add_comparison(anchor_key, other_key, "anchor_vs_model")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(output / "model_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_ap_comparisons.tsv", sep="\t", index=False)
    summary = {
        "status": "complete", "bootstrap_replicates": args.bootstrap, "seed": args.seed,
        "pairs": int(data["pair_id"].nunique()), "genes": int(data["gene_id"].nunique()),
        "families": int(len(families)),
        "models_including_baselines": int(data["model_id"].nunique()),
        "bootstrap_algorithm": "shared TF-family multinomial weights; tie-aware vectorized AP",
    }
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
