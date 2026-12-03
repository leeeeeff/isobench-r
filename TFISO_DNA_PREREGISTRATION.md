# IsoBench-R TFIso-DNA direct-assay preregistration

Status: frozen before external-model predictions are generated or inspected.

## Question

Can frozen protein-function predictors rank natural alternative isoforms that lose
DNA-binding capacity, using direct eY1H measurements rather than inherited gene GO
labels?

## Cohort and endpoint

- The 51 exact natural TFIso reference/alternative pairs locked in P82.
- Binary primary endpoint: existing `assay_pdi_decrease` without relabeling.
- Continuous secondary endpoint: `reference PDI fraction - alternative PDI fraction`.
- Resampling unit: TF family from P39. No assay labels enter model execution.

## GO targets

- Biological primary: GO:0000978, RNA polymerase II cis-regulatory region
  sequence-specific DNA binding.
- Cross-model common primary: GO:0003700, DNA-binding transcription factor activity.
- Secondary: GO:0003677, DNA binding.
- Unsupported model/term combinations remain explicit abstentions and are not zero-filled.

## Frozen models

- Existing PRISM DNA-binding heads preserved in the P12 scored-pair table.
- DeepGOPlus hybrid.
- DeepGOPlus CNN-only.
- DeepGOPlus annotation transfer with global-identity masking at 0.95 and 0.50.
- BLAST-GOA unmasked and with the same 0.95/0.50 masking.
- DeepFRI DeepCNN for the terms supported by its frozen molecular-function model.

CrossIsoFun and IsoResolve are excluded because their required expression/network
inputs cannot be constructed from an isolated sequence pair without changing the
method.

## Locked baselines

- DBD percentage lost in the alternative isoform.
- Relative absolute length difference.
- Sequence divergence.
- ESM-2 layer-30 distance.

All GO model loss scores are `reference score - alternative score`; larger values
therefore predict loss. Distance baselines retain their original positive orientation.

## Metrics

- Average precision is primary because loss is common and the cohort is small.
- AUROC, Spearman correlation to continuous loss, and top-11/top-19 matched-call
  precision are secondary.
- Report coverage and the number of distinct genes/families.
- Use 5,000 TF-family cluster bootstrap replicates for confidence intervals and paired
  AP differences. A difference is supported only if its 95% interval excludes zero.

## Claim boundary

Success supports isoform-level DNA-binding-loss ranking on this retrospective direct
assay. It does not establish motif identity, endogenous chromatin occupancy, disease
association, or prospective clinical utility. Reference-based methods must always be
shown with their masked counterparts.
