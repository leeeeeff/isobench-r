#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_TERMS = ["GO:0000978", "GO:0003700", "GO:0003677"]
KEY = ["gene_symbol", "reference_isoform", "alternative_isoform"]
PRISM_COLUMNS = {
    "GO:0000978": "head_GO_0000978_delta",
    "GO:0003700": "head_GO_0003700_delta",
    "GO:0003677": "head_GO_0003677_delta",
}


def clean(values) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def load_npz(path: Path) -> tuple[dict[str, dict[str, float]], set[str]]:
    payload = np.load(path, allow_pickle=False)
    ids = clean(payload["isoform_ids"])
    terms = clean(payload["terms"])
    values = np.asarray(payload["scores"], dtype=float)
    if values.shape != (len(ids), len(terms)):
        raise SystemExit(f"Invalid prediction matrix shape: {path}")
    wanted = [index for index, term in enumerate(terms) if term in TARGET_TERMS]
    scores = {
        isoform: {terms[column]: float(values[row, column]) for column in wanted}
        for row, isoform in enumerate(ids)
    }
    return scores, {terms[column] for column in wanted}


def load_deepgoplus(path: Path) -> tuple[dict[str, dict[str, float]], set[str]]:
    scores: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if not fields or not fields[0]:
                continue
            row = {term: 0.0 for term in TARGET_TERMS}
            for item in fields[1:]:
                if "|" not in item:
                    continue
                term, value = item.rsplit("|", 1)
                if term in row:
                    row[term] = float(value)
            scores[fields[0]] = row
    return scores, set(TARGET_TERMS)


def prediction_spec(value: str) -> tuple[str, str, Path]:
    model, remainder = value.split("=", 1)
    file_format, path = remainder.split(":", 1)
    if file_format not in {"npz", "deepgoplus"}:
        raise argparse.ArgumentTypeError("Prediction format must be npz or deepgoplus")
    return model, file_format, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TFIso-DNA model/pair long table")
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--scored-pairs", required=True)
    parser.add_argument(
        "--prediction", action="append", default=[], type=prediction_spec,
        help="MODEL=npz:path or MODEL=deepgoplus:path",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pairs, sep="\t")
    scored = pd.read_csv(args.scored_pairs, sep="\t")
    scored = scored[KEY + list(PRISM_COLUMNS.values())]
    pairs = pairs.merge(scored, on=KEY, how="left", validate="one_to_one")
    rows: list[dict] = []
    coverage: list[dict] = []

    for term, column in PRISM_COLUMNS.items():
        present = pd.to_numeric(pairs[column], errors="coerce").notna()
        coverage.append({"model_id": f"PRISM-{term}", "term": term, "supported": True,
                         "pairs_scored": int(present.sum()), "pairs_total": len(pairs)})
        for row in pairs[present].itertuples():
            rows.append({
                "pair_id": row.pair_id, "gene_id": row.gene_symbol,
                "family_id": row.tf_family, "term": term,
                "model_id": f"PRISM-{term}", "model_class": "PRISM",
                "is_baseline": False, "assay_pdi_decrease": bool(row.assay_pdi_decrease),
                "observed_loss": float(row.observed_loss),
                "loss_score": -float(getattr(row, column)),
                "reference_score": np.nan, "alternative_score": np.nan,
            })

    pair_isoforms = set(pairs["reference_isoform"]) | set(pairs["alternative_isoform"])
    for model, file_format, path in args.prediction:
        scores, supported = load_npz(path) if file_format == "npz" else load_deepgoplus(path)
        missing_isoforms = sorted(pair_isoforms - set(scores))
        if missing_isoforms:
            raise SystemExit(f"{model} misses {len(missing_isoforms)} isoforms: {missing_isoforms[:5]}")
        for term in TARGET_TERMS:
            is_supported = term in supported
            pair_count = len(pairs) if is_supported else 0
            coverage.append({"model_id": model, "term": term, "supported": is_supported,
                             "pairs_scored": pair_count, "pairs_total": len(pairs)})
            if not is_supported:
                continue
            for row in pairs.itertuples():
                reference = float(scores[str(row.reference_isoform)].get(term, 0.0))
                alternative = float(scores[str(row.alternative_isoform)].get(term, 0.0))
                rows.append({
                    "pair_id": row.pair_id, "gene_id": row.gene_symbol,
                    "family_id": row.tf_family, "term": term,
                    "model_id": model, "model_class": model.split("-")[0],
                    "is_baseline": False, "assay_pdi_decrease": bool(row.assay_pdi_decrease),
                    "observed_loss": float(row.observed_loss),
                    "loss_score": reference - alternative,
                    "reference_score": reference, "alternative_score": alternative,
                })

    baselines = {
        "Baseline-DBD-loss": "DBD_pct_lost_in_alt",
        "Baseline-length": "relative_abs_length_difference",
        "Baseline-sequence-divergence": "sequence_divergence",
        "Baseline-ESM-L30-distance": "l30_distance",
    }
    for model, column in baselines.items():
        for row in pairs.itertuples():
            rows.append({
                "pair_id": row.pair_id, "gene_id": row.gene_symbol,
                "family_id": row.tf_family, "term": "GLOBAL",
                "model_id": model, "model_class": "baseline", "is_baseline": True,
                "assay_pdi_decrease": bool(row.assay_pdi_decrease),
                "observed_loss": float(row.observed_loss),
                "loss_score": float(getattr(row, column)),
                "reference_score": np.nan, "alternative_score": np.nan,
            })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    long = pd.DataFrame(rows)
    long.to_csv(output / "direct_scores.tsv", sep="\t", index=False)
    coverage_frame = pd.DataFrame(coverage)
    coverage_frame.to_csv(output / "model_term_coverage.tsv", sep="\t", index=False)
    summary = {
        "pairs": int(pairs.shape[0]),
        "models_including_baselines": int(long["model_id"].nunique()),
        "prediction_rows": int(len(long)),
        "unsupported_combinations": coverage_frame.loc[
            ~coverage_frame["supported"], ["model_id", "term"]
        ].to_dict("records"),
    }
    (output / "table_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
