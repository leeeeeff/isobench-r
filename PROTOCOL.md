# IsoBench-R v0.1 locked protocol

## Claim boundary

Inherited gene labels can validate gene-function classification, but cannot by
themselves establish which sibling isoform performs that function. Within-gene
score variation is therefore a diagnostic, not biological ground truth.

Evidence is reported independently:

- **G** — gene-function performance was measured under declared operators.
- **R** — resolution behaviour, stability, shortcuts, and leakage were audited.
- **D** — direct-assay support passed a prespecified test, or is explicitly
  marked provisional, unsupported, or not evaluated.

No composite score is calculated.

## Locked operators

1. `isoform_row`: each isoform is one equally weighted row.
2. `gene_balanced`: isoforms receive weight `1 / isoforms_in_gene`.
3. `gene_max`: scores are reduced to the maximum within each gene.
4. `gene_mean`: scores are reduced to the mean within each gene.

AUPRC is primary. AUROC, Fmax, ECE, prevalence, sample count, gene count, and a
gene-cluster bootstrap interval are secondary. Results are stratified into all,
single-isoform genes (SIG), and multi-isoform genes (MIG).

## Direct-assay gate

For paired TFIso endpoints, directional AUPRC is primary; sign accuracy,
AUROC, and Spearman correlation are secondary. A model is `D-supported` only
when all of the following hold:

1. the family-level holdout flag is present;
2. the BH-adjusted gene-block sign-permutation q-value is below 0.05;
3. the lower 95% gene-bootstrap bound for AUPRC improvement over the strongest
   prespecified baseline is above zero.

Gene-held-out results that satisfy the statistical conditions are
`D-provisional`, never `D-supported`.

## Reproduction policy

Native reproduction and common-core comparison are different protocols and
must remain visibly separated. A native headline metric within absolute 0.02 of
the published value is called reproduced. Missing or unofficial implementations
are labelled as such and are not silently promoted to primary evidence.

