from __future__ import annotations

from typing import Any

import pandas as pd


def audit_leakage(samples: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    checks = [
        ("gene_split_overlap", "gene_id", "error"),
        ("homology_split_overlap", "homology_cluster", "error"),
        ("exact_sequence_split_overlap", "sequence_sha256", "error"),
    ]
    for name, column, severity in checks:
        nonblank = samples.dropna(subset=[column]).copy()
        nonblank = nonblank[nonblank[column].astype(str).str.strip().ne("")]
        if nonblank.empty:
            findings.append(
                {
                    "check": name,
                    "severity": "info" if column != "gene_id" else severity,
                    "status": "not_available",
                    "count": None,
                    "examples": [],
                }
            )
            continue
        crossing = nonblank.groupby(column)["split"].nunique()
        bad = crossing[crossing > 1]
        findings.append(
            {
                "check": name,
                "severity": severity,
                "status": "fail" if len(bad) else "pass",
                "count": int(len(bad)),
                "examples": [str(value) for value in bad.index[:10]],
            }
        )

    test_ids = set(samples.loc[samples["split"] == "test", "isoform_id"].astype(str))
    predicted_ids = set(predictions["isoform_id"].astype(str))
    missing = sorted(test_ids - predicted_ids)
    findings.append(
        {
            "check": "test_prediction_coverage",
            "severity": "warning",
            "status": "warn" if missing else "pass",
            "count": int(len(missing)),
            "examples": missing[:10],
            "coverage": float(len(test_ids & predicted_ids) / len(test_ids)) if test_ids else 0.0,
        }
    )

    optional_checks = [
        ("expression_sample_set", "expression_sample_overlap"),
        ("network_component", "network_component_overlap"),
    ]
    for column, name in optional_checks:
        if column not in samples:
            findings.append(
                {
                    "check": name,
                    "severity": "info",
                    "status": "not_available",
                    "count": None,
                    "examples": [],
                }
            )
            continue
        crossing = samples.groupby(column)["split"].nunique()
        bad = crossing[crossing > 1]
        findings.append(
            {
                "check": name,
                "severity": "warning",
                "status": "warn" if len(bad) else "pass",
                "count": int(len(bad)),
                "examples": [str(value) for value in bad.index[:10]],
            }
        )

    failed = [item for item in findings if item["severity"] == "error" and item["status"] == "fail"]
    return {
        "status": "fail" if failed else "pass",
        "n_error_findings": len(failed),
        "findings": findings,
    }
