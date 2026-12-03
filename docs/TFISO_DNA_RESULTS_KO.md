# IsoBench-R TFIso-DNA direct-assay 결과

기준일: 2026-09-22

## 결론

동일한 51개 exact natural TFIso pair에서 PRISM, DeepGOPlus, DeepFRI,
BLAST-GOA를 직접 eY1H DNA-binding loss로 비교했다. 이 평가는 gene-inherited
GO label이 아니라 실제 reference/alternative isoform의 결합 변화가 정답이다.

가장 assay-aligned된 GO:0000978에서는 PRISM이 AP 0.9070으로 가장 높았다.
GO:0003677과 GO:0003700에서는 DeepGOPlus sequence CNN이 각각 AP 0.9216,
0.9215로 가장 높았고, hybrid는 GO:0003677에서 AP 0.9270이었다. 그러나 어느
GO 모델도 가장 강한 ESM-2 layer-30 distance baseline(AP 0.9063)을 TF-family
bootstrap에서 유의하게 넘지는 못했다.

따라서 자연 아이소폼의 DNA-binding loss가 sequence representation에 포착된다는
양성 근거는 외부 모델에서도 재현됐지만, PRISM의 독점적 SOTA 또는 복잡한 GO
head의 단순 ESM distance 대비 우월성은 입증되지 않았다.

## 잠금 코호트

- 51 reference/alternative pair
- 35 TF gene
- 16 TF family
- 86 unique exact amino-acid sequence
- eY1H binding-loss positive 35/51
- 5,000 TF-family cluster bootstrap, seed 8501

## 주 결과

### GO:0000978 — sequence-specific DNA binding

| 모델 | AP | 95% family-bootstrap CI | AUROC | Top-11 precision |
|---|---:|---:|---:|---:|
| PRISM GO head | 0.9070 | [0.8218, 0.9683] | 0.7911 | 1.000 |
| DeepGOPlus CNN-only | 0.8966 | [0.7041, 0.9752] | 0.7589 | 1.000 |
| BLAST-GOA unmasked | 0.8830 | [0.8171, 0.9796] | 0.7277 | 1.000 |
| DeepGOPlus hybrid | 0.8603 | [0.6705, 0.9755] | 0.7000 | 0.909 |
| BLAST-GOA GI50-masked | 0.8243 | [0.7368, 0.9187] | 0.6205 | 1.000 |
| DeepGOPlus transfer GI50-masked | 0.7270 | [0.6138, 0.8753] | 0.4518 | 0.727 |

PRISM과 ESM-distance의 AP 차이는 +0.0006, 95% CI
[-0.0463, 0.0556]이었다. DeepGOPlus CNN-only와 PRISM의 차이도 -0.0104,
CI [-0.1928, 0.0854]로 유의하지 않았다.

### GO:0003700 — DNA-binding transcription factor activity

| 모델 | AP | 95% family-bootstrap CI | AUROC | Top-19 precision |
|---|---:|---:|---:|---:|
| DeepGOPlus CNN-only | 0.9215 | [0.7862, 0.9816] | 0.8089 | 1.000 |
| DeepGOPlus hybrid | 0.9121 | [0.7771, 0.9706] | 0.7946 | 0.947 |
| PRISM GO head | 0.8853 | [0.8213, 0.9613] | 0.7446 | 0.947 |
| BLAST-GOA GI50-masked | 0.8243 | [0.7372, 0.9172] | 0.6116 | 0.895 |
| BLAST-GOA unmasked | 0.8131 | [0.7306, 0.9481] | 0.6643 | 0.895 |
| DeepFRI DeepCNN | 0.7745 | [0.6783, 0.9210] | 0.6214 | 0.842 |
| DeepGOPlus transfer GI50-masked | 0.7041 | [0.5923, 0.8577] | 0.4571 | 0.632 |

DeepGOPlus CNN-only와 ESM-distance의 차이는 +0.0152, CI
[-0.0983, 0.0773]였다. DeepGOPlus CNN-only와 PRISM의 차이도 +0.0362,
CI [-0.1108, 0.1058]로 유의하지 않았다.

### GO:0003677 — DNA binding

DeepGOPlus hybrid AP는 0.9270, CNN-only는 0.9216, PRISM은 0.8892,
DeepFRI는 0.8562였다. Hybrid와 ESM-distance의 차이는 +0.0206,
CI [-0.1092, 0.0812]였다. DeepGOPlus hybrid와 CNN-only는 연속 eY1H loss와도
각각 rho 0.663, 0.665의 상관을 보였다.

## 고정 기준선

| 기준선 | AP | AUROC | Top-11 | Top-19 |
|---|---:|---:|---:|---:|
| ESM-2 layer-30 distance | 0.9063 | 0.7625 | 1.000 | 1.000 |
| Sequence divergence | 0.8893 | 0.7464 | 1.000 | 0.895 |
| Relative length difference | 0.8767 | 0.7429 | 0.909 | 0.947 |
| DBD loss | 0.8511 | 0.7357 | 1.000 | 0.895 |

DBD loss는 연속 assay loss와 가장 해석 가능한 구조적 관계(rho 0.460)를
제공하지만 전체 ranking AP는 ESM distance보다 낮았다. 이는 DBD loss를
mechanistic evidence layer로 유지하되 독립 SOTA predictor로 두지 않는 P85의
결론과 일치한다.

## Homology 결과

DeepGOPlus hybrid와 BLAST-GOA unmasked는 일부 신호를 보였으나, identity-masked
annotation transfer는 대체로 약했다. DeepGOPlus GI50-masked transfer는 세 GO에서
AP 0.704--0.727이었고 PRISM 및 ESM-distance보다 유의하게 낮았다. 이 결과는
같은 유전자의 자연 아이소폼 기능 차이를 찾는 문제에서는 원거리 annotation
transfer보다 sequence representation의 상대 변화가 더 적합하다는 근거다.

## 주장 경계

허용되는 주장:

- 자연 아이소폼 DNA-binding loss는 여러 frozen sequence-neural representation에서
  재현되는 직접 assay 양성 신호다.
- PRISM은 assay-aligned GO:0000978에서 수치상 1위이며 top-11이 모두 assay loss다.
- DeepGOPlus CNN은 GO:0003677/GO:0003700에서 수치상 1위이며 top-19까지 강하다.
- homology-masked transfer보다 representation-only 접근이 이 코호트에 적합하다.

허용되지 않는 주장:

- PRISM이 DeepGOPlus 또는 ESM distance보다 통계적으로 우수하다.
- 이 결과가 motif identity, endogenous occupancy 또는 AD association을 입증한다.
- 현재 v17f* 96-GO head를 평가했다고 표현한다. 세 DNA-binding GO는 96-GO
  panel에 없으므로 여기의 PRISM 점수는 기존 P12 DNA-binding head다.

## 산출물

- `TFISO_DNA_PREREGISTRATION.md`
- `artifacts/tfiso_dna/direct_scores.tsv`
- `artifacts/tfiso_dna/model_term_coverage.tsv`
- `artifacts/tfiso_dna/evaluation/model_metrics.tsv`
- `artifacts/tfiso_dna/evaluation/paired_ap_comparisons.tsv`
- `artifacts/tfiso_dna/evaluation/evaluation_summary.json`
