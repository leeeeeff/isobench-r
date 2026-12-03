# IsoBench-R

IsoBench-R audits what an isoform-function benchmark actually measures. It keeps
gene-function prediction, within-gene resolution behaviour, and direct-assay
validation separate instead of collapsing them into one leaderboard score.

## Quick start

```bash
pip install -e .
isobenchr demo --output /tmp/isobenchr-demo
isobenchr validate \
  --manifest /tmp/isobenchr-demo/manifest.yaml \
  --samples /tmp/isobenchr-demo/samples.tsv \
  --labels /tmp/isobenchr-demo/labels.tsv \
  --predictions /tmp/isobenchr-demo/predictions.tsv
isobenchr evaluate \
  --manifest /tmp/isobenchr-demo/manifest.yaml \
  --samples /tmp/isobenchr-demo/samples.tsv \
  --labels /tmp/isobenchr-demo/labels.tsv \
  --predictions /tmp/isobenchr-demo/predictions.tsv \
  --output /tmp/isobenchr-demo/results --bootstrap 200
isobenchr report \
  --evaluation /tmp/isobenchr-demo/results/evaluation.json \
  --output /tmp/isobenchr-demo/report.html
```

The CLI accepts TSV/CSV everywhere. Parquet is supported when `pyarrow` or
`fastparquet` is installed. Every run records input SHA-256 hashes.

## Commands

- `validate`: reject malformed or ambiguous inputs before analysis.
- `evaluate`: compute four evaluation operators, SIG/MIG strata, resolution
  diagnostics, leakage checks, bootstrap intervals, and evidence cards.
- `tfiso-import`: convert the existing P12 pair table into the direct-assay
  long format using a locked mapping file.
- `direct-evaluate`: evaluate directional assay agreement and compare models
  with prespecified baselines.
- `report`: build one self-contained, sortable HTML report.
- `reproduce`: inspect registered model runners; execution requires the
  explicit `--execute` flag.
- `demo`: generate a deterministic end-to-end fixture.
- `diffuse-d2-build`: create standardized Dataset #2 inputs plus locked
  prevalence, ESM2-centroid, and optional ESM2-kNN baselines.
- `isoresolve-import`: preserve the official demo metric while converting its
  per-isoform scores to the same operator-aware evaluation schema.
- `crossisofun-import`: convert a completed official `iso_score.txt` matrix and
  its locked GO mapping into the shared schema.

`compat/torch_scatter` is a deliberately narrow PyTorch `scatter_reduce` shim
for the sole `scatter_max(..., dim=-1)` call used by CrossIsoFun. It keeps the
official source tree unchanged and is covered by a numerical unit test.

The scientific rules and claim boundaries are frozen in [PROTOCOL.md](PROTOCOL.md).
