#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from isobenchr.metrics import weighted_average_precision


def load_gene_scores(path: Path, samples: pd.DataFrame, genes: list[str], terms: list[str]) -> np.ndarray:
    predictions = pd.read_csv(
        path,
        sep="\t",
        usecols=["isoform_id", "label_id", "score"],
        dtype={"isoform_id": str, "label_id": str},
    )
    predictions = predictions.groupby(["isoform_id", "label_id"], as_index=False)["score"].mean()
    gene_scores = predictions.merge(
        samples[["isoform_id", "gene_id"]], on="isoform_id", how="inner"
    ).groupby(["gene_id", "label_id"], as_index=False)["score"].mean()
    matrix = gene_scores.pivot(index="gene_id", columns="label_id", values="score")
    matrix = matrix.reindex(index=genes, columns=terms)
    if matrix.isna().any().any():
        raise SystemExit(f"Missing model scores in {path}")
    return matrix.to_numpy(dtype=np.float64)


def macro_ap(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    values = []
    for column in range(labels.shape[1]):
        value = weighted_average_precision(labels[:, column], scores[:, column], weights)
        if np.isfinite(value):
            values.append(value)
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired gene-cluster bootstrap for macro AUPRC")
    parser.add_argument("--samples", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--pred-a", required=True)
    parser.add_argument("--pred-b", required=True)
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    samples = pd.read_csv(args.samples, sep="\t", dtype=str, keep_default_na=False)
    samples = samples[samples["split"] == "test"].copy()
    genes = sorted(samples["gene_id"].unique())
    label_frame = pd.read_csv(args.labels, sep="\t", dtype={"entity_id": str, "label_id": str})
    label_frame = label_frame[
        (label_frame["label_level"] == "gene") & label_frame["entity_id"].isin(genes)
    ]
    terms = sorted(label_frame["label_id"].unique())
    labels = label_frame.pivot(index="entity_id", columns="label_id", values="value")
    labels = labels.reindex(index=genes, columns=terms).to_numpy(dtype=np.float64)
    score_a = load_gene_scores(Path(args.pred_a), samples, genes, terms)
    score_b = load_gene_scores(Path(args.pred_b), samples, genes, terms)
    unit_weights = np.ones(len(genes), dtype=np.float64)
    observed_a = macro_ap(labels, score_a, unit_weights)
    observed_b = macro_ap(labels, score_b, unit_weights)
    rng = np.random.default_rng(args.seed)
    differences = np.empty(args.bootstrap, dtype=np.float64)
    probabilities = np.full(len(genes), 1.0 / len(genes))
    for index in range(args.bootstrap):
        weights = rng.multinomial(len(genes), probabilities).astype(np.float64)
        differences[index] = macro_ap(labels, score_a, weights) - macro_ap(labels, score_b, weights)
        if (index + 1) % 100 == 0:
            print(f"paired bootstrap {index + 1}/{args.bootstrap}", flush=True)

    result = {
        "model_a": args.model_a,
        "model_b": args.model_b,
        "genes": len(genes),
        "terms": len(terms),
        "bootstrap_replicates": args.bootstrap,
        "seed": args.seed,
        "macro_auprc_a": observed_a,
        "macro_auprc_b": observed_b,
        "delta_a_minus_b": observed_a - observed_b,
        "delta_ci_low": float(np.quantile(differences, 0.025)),
        "delta_ci_high": float(np.quantile(differences, 0.975)),
        "probability_delta_positive": float(np.mean(differences > 0)),
        "two_sided_bootstrap_p": float(min(
            1.0,
            2.0 * min(
                (np.sum(differences <= 0) + 1) / (args.bootstrap + 1),
                (np.sum(differences >= 0) + 1) / (args.bootstrap + 1),
            ),
        )),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
