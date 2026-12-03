from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .io import write_table


def generate_demo(output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(83)
    samples = []
    labels = []
    predictions = []
    for gene_index in range(18):
        gene = f"G{gene_index:02d}"
        split = "train" if gene_index < 6 else "validation" if gene_index < 9 else "test"
        isoforms = 1 if gene_index % 3 == 0 else 2 + (gene_index % 2)
        gene_labels = {"GO:A": int(gene_index % 2 == 0), "GO:B": int(gene_index % 4 in {0, 1})}
        for label_id, value in gene_labels.items():
            labels.append(
                {
                    "entity_id": gene,
                    "label_id": label_id,
                    "value": value,
                    "label_level": "gene",
                    "provenance": "synthetic-gene-inheritance",
                }
            )
        for isoform_index in range(isoforms):
            isoform = f"{gene}-I{isoform_index + 1}"
            sequence_hash = hashlib.sha256(isoform.encode()).hexdigest()
            length = 180 + gene_index * 7 + isoform_index * 23
            samples.append(
                {
                    "isoform_id": isoform,
                    "gene_id": gene,
                    "species": "synthetic",
                    "split": split,
                    "sequence_sha256": sequence_hash,
                    "homology_cluster": f"HC{gene_index:02d}",
                    "sequence_length": length,
                    "sequence_divergence": isoform_index / max(isoforms - 1, 1),
                    "expression_magnitude": float(rng.lognormal()),
                    "network_degree": gene_index % 5,
                }
            )
            if split != "test":
                continue
            for label_id, value in gene_labels.items():
                for seed in (1, 2, 3):
                    predictions.append(
                        {
                            "model_id": "resolution-model",
                            "run_id": "common-core",
                            "seed": seed,
                            "isoform_id": isoform,
                            "label_id": label_id,
                            "score": float(np.clip(0.18 + 0.62 * value + 0.04 * isoform_index + rng.normal(0, 0.025), 0, 1)),
                        }
                    )
                    predictions.append(
                        {
                            "model_id": "length-baseline",
                            "run_id": "common-core",
                            "seed": seed,
                            "isoform_id": isoform,
                            "label_id": label_id,
                            "score": float(np.clip((length - 150) / 300, 0, 1)),
                        }
                    )

    paths = {
        "samples": output_dir / "samples.tsv",
        "labels": output_dir / "labels.tsv",
        "predictions": output_dir / "predictions.tsv",
        "manifest": output_dir / "manifest.yaml",
    }
    write_table(pd.DataFrame(samples), paths["samples"])
    write_table(pd.DataFrame(labels), paths["labels"])
    write_table(pd.DataFrame(predictions), paths["predictions"])
    manifest = {
        "model_id": "synthetic-bundle",
        "version": "1.0",
        "protocol": "common-core",
        "score_semantics": "probability",
        "description": "Deterministic IsoBench-R integration fixture",
    }
    with paths["manifest"].open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return paths

