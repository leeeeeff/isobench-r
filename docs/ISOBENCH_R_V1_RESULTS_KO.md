# IsoBench-R v1 결과 요약

기준일: 2026-09-22

## 결론

IsoBench-R의 공통 96-GO 평가축과 공식 재현축을 모두 실행했다. 공통축은 동일한
7,707개 test isoform, 3,861개 gene, 96개 GO term, gene-mean 집계를 사용한다.
PRISM 계열에서는 v17f*가 기존 ESM2-MLP보다 우수했지만, 전체 순위에서는
DeepGOPlus와 BLAST-GOA가 앞섰다. 다만 이 두 모델의 우위에는 테스트 서열과 참조
DB의 광범위한 중복이 포함되어 있어 de novo 일반화 성능으로 해석할 수 없다.

후속 reference-masked 평가에서 v17f* AUPRC 0.3099는 DeepGOPlus CNN-only
0.2603보다 높았지만, DeepGOPlus의 동결 annotation DB를 이용한 transfer는
global identity 0.50 이상 hit를 제거해도 0.3363으로 더 높았다.

## 96-GO 공통 코호트 핵심 결과

| 순위 | 모델 | macro AUPRC | macro AUROC | Fmax | 지원 GO |
|---:|---|---:|---:|---:|---:|
| 1 | DeepGOPlus | 0.6327 | 0.9742 | 0.6578 | 96/96 |
| 2 | BLAST-GOA | 0.5481 | 0.9275 | 0.6374 | 95/96 |
| 3 | PRISM-D2-v17f* | 0.3099 | 0.8623 | 0.3886 | 96/96 |
| 4 | PRISM-D2-ESM2-MLP | 0.2923 | 0.8453 | 0.3648 | 96/96 |
| 5 | DeepFRI-DeepCNN | 0.1448 | 0.6845 | 0.2089 | 89/96 |

미지원 GO를 제외한 보조 지표에서 BLAST-GOA는 AUPRC 0.5538, DeepFRI는
0.1550이다. 주 결과는 사전에 고정한 96개 전체를 유지하고, 지원-term 결과는
coverage 차이를 설명하는 보조 분석으로만 사용한다.

v17f*는 기존 PRISM 대비 AUPRC가 0.0176, AUROC가 0.0170, Fmax가 0.0238
상승했다. 따라서 현재 PRISM 내부 SOTA는 v17f*이다.

## 동질성 감사

DeepGOPlus 번들 학습 DB와 비교하면 test isoform의 46.7%가 100% identity와
99% 이상 query coverage를 동시에 만족하며, 56.5%가 99% identity와 95% 이상
coverage를 만족한다. SwissProt에서는 각각 56.0%, 66.9%이다.

따라서 DeepGOPlus와 BLAST-GOA의 전체 코호트 성능은 다음 두 요소가 합쳐진 값이다.

1. 이미 알려진 단백질 또는 거의 동일한 단백질의 annotation transfer
2. 참조 DB에 없는 서열에 대한 모델 일반화

두 요소를 분리하지 않은 채 “PRISM보다 기능 추론 능력이 우수하다”고 주장하면
안 된다. 이 결과는 오히려 IsoBench-R에 homology-blocked 평가축이 반드시
필요하다는 직접적인 근거다.

DeepGOPlus 학습 DB만 기준으로 gene-safe global-identity < 0.50 코호트를 만들면
407 gene/655 isoform이 남는다. 이 탐색적 코호트에서 v17f* AUPRC는 0.4421,
기존 PRISM은 0.3592, DeepFRI는 0.1957이다. BLAST-GOA 0.6035와 DeepGOPlus
0.5259는 SwissProt 중복을 동시에 제거하지 않은 값이므로 공정한 novelty 순위로
사용하지 않는다.

DeepGOPlus 학습 DB와 SwissProt의 합집합을 기준으로 gene-safe cutoff를 적용하면
global-identity < 0.50에는 34 gene/45 isoform, < 0.95에는 116 gene/177 isoform만
남는다. 즉 현재 Dataset #2는 엄격한 외부 novelty 성능을 안정적으로 추정하기에는
너무 많은 알려진 인간 단백질을 포함한다.

## Reference-masked 평가

작은 union-novel subset만 사용하는 대신 전체 3,861 gene을 유지하면서 lookup
강도를 제어하는 평가를 추가했다.

- DeepGOPlus-CNN-only: DIAMOND annotation transfer를 완전히 제거하고 동결된
  DeepGOPlus CNN과 GO 전파만 사용
- DeepGOPlus-transfer-GI95/GI50-masked: DeepGOPlus의 동결 train DB와 전체
  propagated annotation을 사용하되 각 hit의 `identity × query coverage`가 각각
  0.95 또는 0.50 이상이면 제거. 이것을 주 homology-transfer 기준선으로 사용한다.
- BLAST-GOA-GI95/GI50-masked: SwissProt 검색에서 같은 masking을 적용했지만
  사용 가능한 GOA가 human-only라 비인간 ortholog 주석이 누락된다. 따라서 이 값은
  탐색적 보조 결과이며 주 결론에는 사용하지 않는다.

주요 gene-mean macro AUPRC는 다음과 같다.

| 모델/조건 | AUPRC |
|---|---:|
| DeepGOPlus hybrid, unmasked | 0.6327 |
| DeepGOPlus transfer GI95-masked | 0.4308 |
| DeepGOPlus transfer GI50-masked | 0.3363 |
| PRISM-v17f* | 0.3099 |
| 기존 PRISM | 0.2923 |
| DeepGOPlus CNN-only | 0.2603 |
| DeepFRI-DeepCNN | 0.1448 |

PRISM 자체 train–test 동질성도 별도로 감사했다. Dataset #2 train 단백질과 test
단백질의 full-exact 비율은 0.12%, near-exact 비율은 0.39%였다. Gene-safe
global-identity < 0.50 코호트에도 3,392 gene/6,952 isoform이 남았으며, 여기서
v17f* AUPRC 0.3026, 기존 PRISM 0.2806이었다. 즉 v17f* 개선은 가까운 train
homolog를 제거해도 유지된다.

500회 paired gene-cluster bootstrap 결과는 다음과 같다.

| 비교 | AUPRC 차이 | 95% CI | Bonferroni p |
|---|---:|---:|---:|
| v17f* − 기존 PRISM, 전체 | +0.0176 | [0.0085, 0.0272] | 0.0240 |
| v17f* − 기존 PRISM, D2-train GI<0.50 | +0.0219 | [0.0135, 0.0314] | 0.0240 |
| v17f* − DeepGOPlus CNN-only | +0.0496 | [0.0319, 0.0670] | 0.0240 |
| v17f* − DeepGOPlus transfer GI50 | −0.0263 | [−0.0485, −0.0102] | 0.0479 |
| v17f* − DeepGOPlus transfer GI95 | −0.1209 | [−0.1434, −0.1032] | 0.0240 |

따라서 허용되는 강한 주장은 “v17f*가 비교한 sequence-neural
representation-only 기준선보다 높고, 기존 PRISM 대비 개선은 train homolog를
통제해도 유지된다”이다. Homology annotation transfer보다 높다는 주장은 할 수
없다. 오히려 50% global-identity 이상 hit까지 제거한 원격 transfer가 아직
v17f*보다 유의하게 높다는 것이 현재의 정직한 결론이다.

## v17f* 구성요소 절제실험

v17f*의 개선이 단순한 입력 차원 증가나 loss 선택에서 생긴 것인지 확인하기 위해
동일한 Dataset #2 split, 96 GO, 5 seed, gene-mean 평가에서 입력과 loss만 바꿨다.

| 구성 | macro AUPRC | macro AUROC | Fmax | ECE |
|---|---:|---:|---:|---:|
| layer30 + delta, focal (v17f*) | 0.3099 | 0.8623 | 0.3886 | 0.1059 |
| layer30 + delta, BCE | 0.3077 | 0.8606 | 0.3803 | 0.0061 |
| delta-only, focal | 0.3029 | 0.8563 | 0.3783 | 0.1036 |
| layer15-only, focal | 0.2930 | 0.8601 | 0.3696 | 0.0961 |
| layer30 + zero-delta, focal | 0.2853 | 0.8690 | 0.3611 | 0.1077 |
| layer30-only, focal | 0.2786 | 0.8677 | 0.3486 | 0.1103 |

500회 paired gene-cluster bootstrap에서 v17f*는 같은 입력 차원의
`layer30 + zero-delta`보다 AUPRC가 0.0246 높았고 95% CI는
[0.0152, 0.0339]였다. `delta-only`보다도 0.0070 높았으며 CI는
[0.0023, 0.0123]였다. 따라서 최종 층 표현과 층간 변화량은 각각 정보를 제공하고,
개선은 단순한 파라미터 또는 입력 차원 증가로 설명되지 않는다.

반면 focal과 BCE의 차이는 +0.0022, 95% CI [-0.0022, 0.0073]로 유의하지
않았다. BCE는 ECE가 0.0061로 훨씬 낮으므로, 논문의 표현 학습 주 결과는 기존
v17f* AUPRC를 유지하되 실제 확률을 사용하는 응용에서는 BCE 변형을 우선한다.
즉 논문의 기전적 기여는 focal loss가 아니라 `final-layer + layer-delta` 표현이다.

## 두 평가축의 역할

- 공통 96-GO 축: PRISM-v17f*, 기존 PRISM, DeepGOPlus, DeepFRI, BLAST-GOA를
  같은 isoform/GO/metric으로 비교한다.
- 공식 재현 축: 입력 자원이 다른 CrossIsoFun과 IsoResolve는 공식 데이터와 공식
  파이프라인으로 재현한다. 이를 Dataset #2 수치와 직접 순위화하지 않는다.
- TFIso-DNA direct-assay 축: 51개 natural isoform pair에서 eY1H binding loss를
  정답으로 PRISM, DeepGOPlus, DeepFRI, BLAST-GOA를 비교한다. GO:0000978에서
  PRISM AP 0.9070, GO:0003677/GO:0003700에서 DeepGOPlus CNN 계열 AP
  0.9215--0.9270이었지만, 최강 ESM-distance baseline AP 0.9063 대비 차이는
  모두 family-bootstrap CI가 0을 포함했다.

IsoResolve 공식 demo는 AUC 0.8688, AUPRC 0.1432를 재현했다. IsoBench-R
gene-max 값은 AUROC 0.868819, AUPRC 0.147257로 사전 허용오차 0.02 이내다.
CrossIsoFun 공식 full schedule(50+120+150 epoch)도 완료했으며, 503 isoform,
282 gene, 20 GO의 native demo에서 gene-mean macro AUPRC는 0.0611이다.

## 논문에서 허용되는 주장

- v17f*는 동일한 Dataset #2 96-GO 조건에서 기존 PRISM보다 우수하다.
- 용량을 맞춘 zero-delta 대조와 단일 입력 대조에서 layer-delta의 독립적 기여가
  paired bootstrap으로 지지된다.
- 이 개선은 PRISM train 단백질과 global identity < 0.50인 큰 gene-safe
  코호트에서도 유지되며 paired bootstrap으로 지지된다.
- reference lookup을 제거한 DeepGOPlus CNN-only보다 v17f*가 우수하다.
- 동결 annotation DB를 이용한 homology transfer는 GI50 masking 후에도
  v17f*보다 높으므로, 전체 SOTA가 아니라 representation-only SOTA로 제한한다.
- 동질성 기반 방법은 현재 인간 test set에서 강력하지만, 참조 DB 중복이 성능의
  주요 구성요소다.
- PRISM의 실질적 가치는 알려진 서열 lookup과 다른 축인 isoform-sensitive 표현 및
  직접 assay 검증에서 입증해야 한다.
- feature-token과 total-charge 모델은 M1H/PDI 같은 직접 assay endpoint 모델이며,
  범용 96-GO 예측기로 가장해 이 표에 넣지 않는다.

## 남은 논문급 작업

1. 발표용 주 결과에는 전체 공통축과 동질성 감사를 함께 제시한다.
2. Reference-masked 비교축은 완성했지만, 독립 biological novelty SOTA 주장을
   위해서는 시간 분할 또는 새 assay 기반 외부 데이터셋이 여전히 필요하다.
3. direct-assay 축은 외부 모델 비교까지 완료했고 자연 아이소폼 DNA-binding의
   양성 신호는 재현됐다. 다만 어떤 GO head도 ESM-distance를 유의하게 넘지 못해
   모델 우위 판정은 여전히 `D-unsupported`이며 독립 family/assay holdout이 필요하다.
4. 96 GO는 Alzheimer/brain 편향을 분석한 뒤 범용 패널을 별도로 확장한다.
5. 뇌·질병 사례 83행을 누출 없이 감사했으나, Dataset #2 test이면서 독립 DTU,
   PPI, domain event, 식별된 isoform pair를 모두 만족한 사례는 0개였다. 기존
   KIF21B/NDUFS4/DLG1/PTPRF는 모두 train 유전자이므로 test 양성 사례로 쓰지 않는다.

## 보존된 핵심 산출물

- `artifacts/d2_common_core/primary_gene_mean_comparison.tsv`
- `artifacts/d2_common_core/supported_term_macro_metrics.tsv`
- `artifacts/d2_common_core/homology_stratified_gene_mean.tsv`
- `artifacts/d2_common_core/deepgoplus_train_summary.json`
- `artifacts/d2_common_core/swissprot_summary.json`
- `artifacts/d2_common_core/deepgoplus_reference_cohort_summary.tsv`
- `artifacts/d2_common_core/union_reference_cohort_summary.tsv`
- `artifacts/reference_masked/reference_masked_gene_mean.tsv`
- `artifacts/reference_masked/prism_training_homology_gene_mean.tsv`
- `artifacts/reference_masked/paired_bootstrap_comparisons.tsv`
- `artifacts/reference_masked/summary.json`
- `artifacts/reference_masked/cohort_summary.tsv`
- `artifacts/v17f_ablation/v17f_ablation_gene_mean.tsv`
- `artifacts/v17f_ablation/paired_bootstrap/*.json`
- `artifacts/brain_case_audit/summary.json`
- `artifacts/brain_case_audit/all_cases_audited.tsv`
- `artifacts/tfiso_dna/evaluation/model_metrics.tsv`
- `artifacts/tfiso_dna/evaluation/paired_ap_comparisons.tsv`
