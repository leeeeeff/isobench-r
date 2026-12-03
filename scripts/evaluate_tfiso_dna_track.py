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


def family_samples(frame: pd.DataFrame, bootstrap: int, seed: int):
    families = frame["family_id"].astype(str).unique()
    indices = {
        family: np.flatnonzero(frame["family_id"].astype(str).to_numpy() == family)
        for family in families
    }
    rng = np.random.default_rng(seed)
    for _ in range(bootstrap):
        sampled = rng.choice(families, len(families), replace=True)
        yield np.concatenate([indices[family] for family in sampled])


def ap_ci(frame: pd.DataFrame, bootstrap: int, seed: int) -> tuple[float, float, int]:
    values = []
    for index in family_samples(frame, bootstrap, seed):
        sample = frame.iloc[index]
        if sample["assay_pdi_decrease"].nunique() < 2:
            continue
        values.append(metrics(sample)["average_precision"])
    array = np.asarray(values)
    return float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975)), len(array)


def paired_ap(frame_a: pd.DataFrame, frame_b: pd.DataFrame, bootstrap: int, seed: int) -> dict:
    columns = ["pair_id", "family_id", "assay_pdi_decrease", "observed_loss", "loss_score"]
    merged = frame_a[columns].merge(
        frame_b[["pair_id", "loss_score"]], on="pair_id", suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    y = merged["assay_pdi_decrease"].astype(int).to_numpy()
    observed = average_precision_score(y, merged["loss_score_a"]) - average_precision_score(
        y, merged["loss_score_b"]
    )
    values = []
    for index in family_samples(merged, bootstrap, seed):
        sample = merged.iloc[index]
        yy = sample["assay_pdi_decrease"].astype(int).to_numpy()
        if len(np.unique(yy)) < 2:
            continue
        values.append(
            average_precision_score(yy, sample["loss_score_a"])
            - average_precision_score(yy, sample["loss_score_b"])
        )
    array = np.asarray(values)
    return {
        "n_paired": int(len(merged)), "delta_ap_a_minus_b": float(observed),
        "ci_low": float(np.quantile(array, 0.025)),
        "ci_high": float(np.quantile(array, 0.975)), "valid_bootstrap": int(len(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TFIso DNA direct-assay track")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=8501)
    args = parser.parse_args()

    data = pd.read_csv(args.input, sep="\t")
    data["assay_pdi_decrease"] = data["assay_pdi_decrease"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )
    rows = []
    groups: dict[tuple[str, str], pd.DataFrame] = {}
    for (model, term), frame in data.groupby(["model_id", "term"], sort=True):
        frame = frame.reset_index(drop=True)
        groups[(model, term)] = frame
        result = metrics(frame)
        low, high, valid = ap_ci(frame, args.bootstrap, args.seed)
        y = frame["assay_pdi_decrease"].to_numpy(bool)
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
    result_frame = pd.DataFrame(rows).sort_values(["term", "average_precision"], ascending=[True, False])

    baseline_keys = [key for key in groups if key[1] == "GLOBAL"]
    comparisons = []
    for key_a, frame_a in groups.items():
        if key_a[1] == "GLOBAL":
            continue
        for key_b in baseline_keys:
            item = paired_ap(frame_a, groups[key_b], args.bootstrap, args.seed)
            item.update({"model_a": key_a[0], "term": key_a[1], "model_b": key_b[0],
                         "comparison_type": "model_vs_baseline"})
            comparisons.append(item)
        prism_key = (f"PRISM-{key_a[1]}", key_a[1])
        if prism_key in groups and key_a != prism_key:
            item = paired_ap(frame_a, groups[prism_key], args.bootstrap, args.seed)
            item.update({"model_a": key_a[0], "term": key_a[1], "model_b": prism_key[0],
                         "comparison_type": "external_vs_PRISM"})
            comparisons.append(item)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(output / "model_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_ap_comparisons.tsv", sep="\t", index=False)
    summary = {
        "status": "complete", "bootstrap_replicates": args.bootstrap, "seed": args.seed,
        "pairs": int(data["pair_id"].nunique()), "genes": int(data["gene_id"].nunique()),
        "families": int(data["family_id"].nunique()),
        "models_including_baselines": int(data["model_id"].nunique()),
    }
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
