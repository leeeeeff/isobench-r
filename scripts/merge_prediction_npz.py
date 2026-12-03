#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def clean(values) -> list[str]:
    return [(value.decode() if isinstance(value, bytes) else str(value)) for value in values]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge prediction NPZ files by columns")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ids: list[str] | None = None
    all_terms: list[str] = []
    matrices: list[np.ndarray] = []
    for value in args.inputs:
        payload = np.load(value, allow_pickle=False)
        current_ids = clean(payload["isoform_ids"])
        if ids is None:
            ids = current_ids
        elif current_ids != ids:
            raise SystemExit(f"Isoform order mismatch in {value}")
        terms = clean(payload["terms"])
        matrix = np.asarray(payload["scores"], dtype=np.float32)
        if matrix.shape != (len(current_ids), len(terms)):
            raise SystemExit(f"Shape mismatch in {value}: {matrix.shape}")
        all_terms.extend(terms)
        matrices.append(matrix)
    if len(set(all_terms)) != len(all_terms):
        raise SystemExit("Duplicate terms across prediction files")
    assert ids is not None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        isoform_ids=np.asarray(ids),
        terms=np.asarray(all_terms),
        scores=np.concatenate(matrices, axis=1),
    )
    print(f"Merged {len(args.inputs)} files: isoforms={len(ids)} terms={len(all_terms)}")


if __name__ == "__main__":
    main()
