# IsoBench-R v0 구현 및 실행 현황

기준일: 2026-09-22

## 완료된 구현

- 표준 manifest/samples/labels/predictions/direct-assay 스키마와 선행 검증기
- isoform-row, gene-balanced, gene-max, gene-mean 평가 연산자
- 전체/SIG/MIG 분리, AUPRC·AUROC·Fmax·ECE 및 gene-cluster bootstrap
- gene·homology cluster·동일 서열·coverage 누출 감사
- sibling score 분산, seed 순위 안정성, shortcut correlation 감사
- G/R/D 근거 카드와 단일 종합 점수를 만들지 않는 claim boundary
- TFIso P12 pair adapter, gene-block permutation, locked baseline 비교
- Dataset #2 표준 변환기와 prevalence·ESM2-centroid·ESM2-kNN 기준선
- IsoResolve 및 CrossIsoFun 공식 출력 adapter
- self-contained sortable HTML 보고서와 SHA-256 기록
- Dataset #2 v17f* multi-label predictor와 layer-15/layer-30 feature adapter
- DeepGOPlus·DeepFRI·BLAST-GOA Dataset #2 공통 입력/출력 adapter
- GO `is_a`/`part_of` 조상 전파를 포함한 BLAST-GOA scorer
- 참조 DB 동질성 감사와 gene-safe novelty cohort 생성기
- DeepGOPlus CNN-only 및 BLAST global-identity-masked 평가축
- D2 train–test homology audit와 paired gene-cluster bootstrap 비교
- v17f* layer/delta/capacity/loss 절제실험과 paired bootstrap runner
- train/test 누출과 독립 DTU/PPI/domain 근거를 고정한 뇌·질병 사례 감사기
- TFIso-DNA exact-pair external-model track, model-term coverage audit 및 벡터화
  TF-family paired bootstrap
- 18개 unit/integration test 통과

## 완료된 실데이터 실행

### DIFFUSE Dataset #2 common-core

- 전체 39,375 isoform·19,303 gene 중 test 7,707 isoform·3,861 gene
- 96 GO term, 2,219,616 prediction, test coverage 100%
- train/test gene overlap 없음
- sequence hash와 homology cluster는 원 자료에 없어 `N/A`이며 통과로 위장하지 않음
- ESM2-kNN macro AUPRC:
  - isoform-row 0.134668
  - gene-balanced 0.147289
  - gene-max 0.150490
  - gene-mean 0.165599
  - operator range 0.030931

### Dataset #2 96-GO 모델 비교

- DeepGOPlus gene-mean macro AUPRC 0.632661
- BLAST-GOA 0.548065
- PRISM-v17f* 0.309916
- 기존 PRISM ESM2-MLP 0.292337
- DeepFRI-DeepCNN 0.144847
- v17f*가 현재 PRISM 내부 SOTA
- DeepGOPlus 학습 DB test full-exact 비율 46.7%, SwissProt 56.0%
- 위 중복 때문에 homology 모델의 전체 성능을 de novo 일반화로 해석하지 않음
- reference-masked AUPRC: v17f* 0.309916, BLAST GI95 0.277247,
  DeepGOPlus CNN-only 0.260303, BLAST GI50 0.191621
- 주 homology 기준선인 DeepGOPlus frozen annotation transfer는 GI95 0.430795,
  GI50 0.336250으로 v17f*보다 높음
- D2-train GI<0.50 3,392 gene에서 v17f* 0.302585, 기존 PRISM 0.280642
- v17f*의 기존 PRISM/CNN-only 대비 paired bootstrap 95% CI는 0보다 크지만,
  DeepGOPlus transfer GI50/GI95 대비 차이는 음수이며 Bonferroni 보정 후 p<0.05
- v17f* 절제실험 AUPRC: concat+focal 0.309916, concat+BCE 0.307684,
  delta-only 0.302872, layer15 0.293050, capacity-matched zero-delta 0.285317,
  layer30 0.278578
- concat+focal은 zero-delta보다 +0.024600 (95% CI 0.015165--0.033916),
  delta-only보다 +0.007044 (0.002312--0.012263) 높아 layer-delta와 final-layer의
  상보성이 지지됨
- focal 대비 BCE 차이는 +0.002233 (95% CI -0.002170--0.007348)로 유의하지
  않으며 BCE ECE 0.006055가 focal 0.105880보다 낮아 확률 응용에는 BCE를 권고
- 뇌·질병 후보 83행 중 Dataset #2 test는 9행이었으나 독립 DTU, PPI,
  domain event, isoform pair를 모두 만족한 잠금 사례는 0개; KIF21B, NDUFS4,
  DLG1, PTPRF는 모두 train 유전자라 독립 test 양성 사례에서 제외

### IsoResolve native reproduction

- 공식 commit `397298e5e84099e14c070d4a5ed718551197b3f8`
- 공식 demo를 수정 없이 실행: AUC 0.8688, AUPRC 0.1432
- IsoBench-R gene-max: AUROC 0.868819, AP 0.147257
- 두 headline 모두 절대 오차 0.02 이내로 `reproduced`
- 동일 score의 AP는 isoform-row 0.095156, gene-balanced 0.041616,
  gene-max 0.147257, gene-mean 0.037700으로 operator range 0.109557

### TFIso direct-assay

- 165 pair·111 gene, M1H/eY1H 두 endpoint, 6개 model/baseline score
- PRISM endpoint들은 direction permutation에서 신호를 보였지만 가장 강한 잠금
  baseline 대비 AUPRC 개선의 95% 하한이 모두 0 이하
- family holdout도 아직 없으므로 5개 PRISM direct evidence는 모두 `D-unsupported`
- 이 판정은 사후 endpoint 선택 없이 잠금 기준을 적용한 결과임
- 외부 모델 직접 비교 완료: 51 pair, 35 gene, 16 TF family, 86 exact isoform
- GO:0000978 PRISM AP 0.906961, DeepGOPlus CNN-only 0.896558,
  BLAST-GOA unmasked 0.882972
- GO:0003700 DeepGOPlus CNN-only AP 0.921500, PRISM 0.885288,
  DeepFRI 0.774481
- GO:0003677 DeepGOPlus hybrid AP 0.926971, CNN-only 0.921644,
  PRISM 0.889175
- 최강 ESM L30 distance baseline AP 0.906324 대비 모든 GO model 차이의
  5,000회 TF-family bootstrap CI가 0을 포함하므로 모델 우위 주장은 유지하지 않음

## 공식 모델 상태

- IsoResolve: native reproduction 완료; 필요한 expression/network 입력이 다른 관계로
  Dataset #2 강제 이식 대신 공식 재현축으로 유지
- CrossIsoFun: 공식 commit `32c31b6aa12e2b45f82f0f785902b5fcce0387ad`
  고정, 공식 데이터 로딩·모델 생성·GPU CycleGAN epoch 1 진입 확인
- CrossIsoFun의 유일한 환경 blocker였던 `torch_scatter.scatter_max`는 공식 소스를
  수정하지 않는 PyTorch `scatter_reduce_` 호환 shim으로 해결하고 수치 테스트 완료
- 공식 코드는 50+120+150 epoch를 hard-code하므로 정식 실행은
  `scripts/run_crossisofun_native.sh`로 분리
- CrossIsoFun full schedule(50+120+150 epoch) native 실행 완료
- DeepGOPlus·DeepFRI·BLAST-GOA는 Dataset #2 7,707 isoform × 96 GO 공통축 완료
- feature-token/total-charge는 범용 GO 모델이 아니라 direct-assay endpoint 모델이므로
  공통 GO 순위에서 제외

## 핵심 산출물

- `reports/isobench_r/ISOBENCH_R_V0_REPORT.html`
- `reports/isobench_r/ISORESOLVE_NATIVE_REPORT.html`
- `reports/isobench_r/dataset2_common_core/evaluation/`
- `reports/isobench_r/native_isoresolve/evaluation/`
- `reports/isobench_r/v0_engine_validation/direct/`
- `reports/isobench_r/SHA256SUMS.txt`
