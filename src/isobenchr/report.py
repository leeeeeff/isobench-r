from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .io import read_table


STYLE = """
:root{--ink:#17212b;--muted:#5f6b76;--paper:#f5f4ef;--card:#fff;--line:#d8d8d2;
--blue:#2457a6;--green:#287a55;--amber:#a66100;--red:#a33a31}*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}
header{padding:38px max(24px,calc((100% - 1180px)/2));background:#17212b;color:#fff}
header h1{margin:0;font-size:34px}header p{max-width:780px;color:#d8e0e7}
main{max-width:1180px;margin:0 auto;padding:24px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.card,section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:18px}
.card strong{display:block;font-size:24px}.muted{color:var(--muted)}.pass{color:var(--green)}.fail{color:var(--red)}
.warn{color:var(--amber)}h2{margin-top:0}table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px;border-bottom:1px solid #e9e9e4;text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#f1f3f4;cursor:pointer}
.table-wrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}
input{width:100%;padding:9px;margin:0 0 10px;border:1px solid var(--line);border-radius:7px}
.badge{display:inline-block;padding:3px 8px;border-radius:999px;background:#e9eef6;margin-right:5px}
details{margin-top:8px}code{background:#eef0f2;padding:2px 4px;border-radius:4px}
"""


SCRIPT = """
function filterTable(input,id){const q=input.value.toLowerCase();document.querySelectorAll('#'+id+' tbody tr').forEach(r=>r.style.display=r.innerText.toLowerCase().includes(q)?'':'none')}
document.querySelectorAll('th').forEach(th=>th.onclick=()=>{const table=th.closest('table'),body=table.tBodies[0],i=[...th.parentNode.children].indexOf(th);const rows=[...body.rows],asc=th.dataset.asc!=='1';rows.sort((a,b)=>{let x=a.cells[i].innerText,y=b.cells[i].innerText,nx=parseFloat(x),ny=parseFloat(y);if(!isNaN(nx)&&!isNaN(ny)){x=nx;y=ny}return(x>y?1:x<y?-1:0)*(asc?1:-1)});rows.forEach(r=>body.appendChild(r));th.dataset.asc=asc?'1':'0'})
"""


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _format_value(value: Any) -> str:
    if isinstance(value, (list, tuple, dict)):
        return html.escape(json.dumps(value, ensure_ascii=False))
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return html.escape(str(value))


def _table(frame: pd.DataFrame, table_id: str, limit: int = 2000) -> str:
    frame = frame.head(limit)
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    rows = []
    for _, row in frame.iterrows():
        rows.append("<tr>" + "".join(f"<td>{_format_value(value)}</td>" for value in row) + "</tr>")
    return (
        f'<input aria-label="Filter table" placeholder="Filter rows…" oninput="filterTable(this,\'{table_id}\')">'
        f'<div class="table-wrap"><table id="{table_id}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _artifact_frame(result_path: Path, result: dict[str, Any], name: str) -> pd.DataFrame:
    relative = result.get("artifacts", {}).get(name)
    if not relative:
        return pd.DataFrame()
    path = result_path.parent / relative
    return read_table(path) if path.exists() else pd.DataFrame()


def build_report(
    evaluation_path: str | Path,
    output_path: str | Path,
    direct_path: str | Path | None = None,
) -> None:
    evaluation_path = Path(evaluation_path)
    evaluation = _load_json(evaluation_path)
    direct = _load_json(direct_path) if direct_path else None
    cohort = evaluation.get("cohort", {})
    leakage = evaluation.get("leakage", {})
    macro = _artifact_frame(evaluation_path, evaluation, "macro_metrics")
    sensitivity = _artifact_frame(evaluation_path, evaluation, "operator_sensitivity")
    resolution = _artifact_frame(evaluation_path, evaluation, "resolution_audit")
    evidence = _artifact_frame(evaluation_path, evaluation, "evidence_cards")
    reproduction = _artifact_frame(evaluation_path, evaluation, "native_reproduction")

    cards = "".join(
        f'<div class="card"><span class="muted">{label}</span><strong>{value}</strong></div>'
        for label, value in (
            ("Isoforms", cohort.get("isoforms", 0)),
            ("Genes", cohort.get("genes", 0)),
            ("MIG genes", cohort.get("MIG_genes", 0)),
            ("Models", cohort.get("models", 0)),
            ("GO labels", cohort.get("labels", 0)),
        )
    )
    leak_class = "pass" if leakage.get("status") == "pass" else "fail"
    sections = [
        f'<section><h2>Evidence boundary</h2><p>G measures inherited gene-label prediction. '
        'R audits resolution behaviour and shortcut risk; it is not biological validation. '
        'D requires a separate direct assay. No composite score is produced.</p>'
        + (_table(evidence, "evidence") if not evidence.empty else "")
        + "</section>",
        f'<section><h2>Leakage audit</h2><p class="{leak_class}"><strong>{html.escape(str(leakage.get("status", "unknown")).upper())}</strong></p>'
        + _table(pd.DataFrame(leakage.get("findings", [])), "leakage")
        + "</section>",
        '<section><h2>Operator-aware macro metrics</h2><p class="muted">Native and common-core protocols must be displayed separately.</p>'
        + _table(macro, "macro")
        + "</section>",
        '<section><h2>Operator sensitivity</h2>' + _table(sensitivity, "sensitivity") + "</section>",
        '<section><h2>Resolution and shortcut audit</h2>' + _table(resolution, "resolution") + "</section>",
    ]
    if not reproduction.empty:
        sections.insert(
            1,
            '<section><h2>Native reproduction</h2><p class="muted">A headline is reproduced when the absolute difference is within its locked tolerance.</p>'
            + _table(reproduction, "native-reproduction")
            + "</section>",
        )

    if direct and direct_path:
        direct_path_obj = Path(direct_path)
        direct_metrics = _artifact_frame(direct_path_obj, direct, "direct_metrics")
        comparisons = _artifact_frame(direct_path_obj, direct, "direct_baseline_comparisons")
        direct_evidence = _artifact_frame(direct_path_obj, direct, "direct_evidence")
        sections.append(
            '<section><h2>Direct-assay evidence</h2><p class="muted">Supported requires family holdout, q&lt;0.05, and a positive lower bootstrap bound versus the strongest locked baseline.</p>'
            + _table(direct_evidence, "direct-evidence")
            + "<h3>Baseline comparisons</h3>"
            + _table(comparisons, "direct-comparisons")
            + "<h3>Endpoint metrics</h3>"
            + _table(direct_metrics, "direct-metrics")
            + "</section>"
        )

    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>IsoBench-R report</title>
<style>{STYLE}</style></head><body><header><h1>IsoBench-R</h1>
<p>Resolution-aware audit of isoform-function prediction. Protocol: <code>{html.escape(str(evaluation.get('protocol')))}</code></p></header>
<main><div class="cards">{cards}</div>{''.join(sections)}
<section><h2>Reproducibility</h2><details><summary>Input SHA-256</summary><pre>{html.escape(json.dumps(evaluation.get('input_sha256', {}), indent=2))}</pre></details></section>
</main><script>{SCRIPT}</script></body></html>"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
