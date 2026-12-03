#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_TERMS = ["GO:0000978", "GO:0003700", "GO:0003677"]
KEY = ["gene_symbol", "reference_isoform", "alternative_isoform"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare locked TFIso DNA direct-assay track")
    parser.add_argument("--p82-pairs", required=True)
    parser.add_argument("--p39-features", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pairs = pd.read_csv(args.p82_pairs, sep="\t")
    features = pd.read_csv(args.p39_features, sep="\t")
    if len(pairs) != 51 or pairs.duplicated(KEY).any():
        raise SystemExit("P82 DNA cohort must contain exactly 51 unique pairs")
    extra = features[KEY + ["tf_family", "l30_distance"]].drop_duplicates(KEY)
    if extra.duplicated(KEY).any():
        raise SystemExit("P39 features contain duplicate pair keys")
    pairs = pairs.merge(extra, on=KEY, how="left", validate="one_to_one")
    required = [
        "reference_sequence", "alternative_sequence", "assay_pdi_decrease",
        "pdi_fraction_delta", "DBD_pct_lost_in_alt", "sequence_divergence",
        "relative_abs_length_difference", "tf_family", "l30_distance",
    ]
    if pairs[required].isna().any().any():
        missing = pairs[required].isna().sum()
        raise SystemExit(f"Missing locked cohort values: {missing[missing > 0].to_dict()}")

    pairs.insert(
        0,
        "pair_id",
        pairs["gene_symbol"].astype(str)
        + "::" + pairs["reference_isoform"].astype(str)
        + "::" + pairs["alternative_isoform"].astype(str),
    )
    pairs["observed_loss"] = -pd.to_numeric(pairs["pdi_fraction_delta"])
    pairs["assay_pdi_decrease"] = pairs["assay_pdi_decrease"].astype(bool)

    sequences: dict[str, str] = {}
    for row in pairs.itertuples():
        for isoform, sequence in [
            (str(row.reference_isoform), str(row.reference_sequence)),
            (str(row.alternative_isoform), str(row.alternative_sequence)),
        ]:
            previous = sequences.setdefault(isoform, sequence)
            if previous != sequence:
                raise SystemExit(f"Conflicting exact sequence for {isoform}")
    if len(sequences) > 102:
        raise SystemExit("Unexpected number of unique isoforms")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(output / "pairs.tsv", sep="\t", index=False)
    with (output / "exact_isoforms.fasta").open("w", encoding="utf-8") as handle:
        for isoform, sequence in sorted(sequences.items()):
            handle.write(f">{isoform}\n{sequence}\n")
    (output / "isoform_ids.txt").write_text(
        "\n".join(sorted(sequences)) + "\n", encoding="utf-8"
    )
    (output / "target_terms.txt").write_text(
        "\n".join(TARGET_TERMS) + "\n", encoding="utf-8"
    )
    summary = {
        "pairs": int(len(pairs)),
        "genes": int(pairs["gene_symbol"].nunique()),
        "families": int(pairs["tf_family"].nunique()),
        "unique_isoforms": int(len(sequences)),
        "assay_loss_positive": int(pairs["assay_pdi_decrease"].sum()),
        "target_terms": TARGET_TERMS,
    }
    (output / "cohort_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
