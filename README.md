# MulT-EHR Task A/B: 데이터 품질을 반영한 임상 시계열 예측 파이프라인

MIMIC-IV 기반 환자 중심(patient-centered) EHR 타임라인으로부터 만성질환의 신규 발생(Task A)과
관리 실패(Task B)를 예측하는 파이프라인이다. 기존 [MulT-EHR](https://doi.org/10.1016/j.neunet.2024.106644)의
공유 이종 그래프(heterogeneous graph) 인코더 구조를 그대로 활용한다.

## 배경 및 동기

실제 EHR 데이터는 환자, 방문, 진단, 처방, 검사 이벤트가 각각 다른 테이블에 나뉘어 있고, 관측
시점과 간격이 환자마다 모두 다르다. 검사 이력을 단일 요약값(마지막 측정값, 단순 평균)으로
축약하면 임상적으로 중요한 정보, 즉 수치가 얼마나 빠르게 변하는지, 얼마나 불안정한지, 마지막
방문 이후 얼마나 시간이 지났는지가 그대로 사라진다. 이 파이프라인은 그 신호를 직접 계산한
temporal feature로 유지하고, 이를 patient/visit/diagnosis/prescription 구조를 반영하는 그래프
인코더와 결합하여 환자의 임상 궤적과 관계적 맥락을 함께 예측에 반영한다.

## Task 정의

| Task | 대상 코호트 | 예측 목표 |
|---|---|---|
| Task A (Occurrence) | 아직 고혈압/당뇨병 진단이 없는 방문 | 향후 일정 기간(기본 365일) 내 HTN/DM이 새로 진단될지 여부 |
| Task B (Failure) | 이미 고혈압/당뇨병 진단이 있는 방문 | 향후 6개월 내 HbA1c 상승, 항고혈압제/항당뇨제 복약 중단, 재입원 중 관리 실패에 해당하는 사건 발생 여부 |

두 레이블 모두 `patients`, `admissions`, `diagnoses_icd`, `prescriptions`, `labevents` 다섯 개
원본 테이블만으로 방문 단위로 계산한다. chartevents/vitalsign 테이블은 다루지 않으므로, Task B의
혈압 상승(BP rise)은 다섯 개 테이블 어디에도 혈압 수치가 없어 레이블에 포함하지 않았다. 결과를
관측할 수 있는 후속 기간(follow-up)이 충분하지 않은 방문은 임의로 음성 처리하지 않고 학습/평가
대상에서 제외한다.

## Temporal Feature Engineering

설정 가능한 검사 항목 목록(기본값: glucose, HbA1c, creatinine, sodium, potassium)에 대해, 각
방문 시점에서 해당 환자의 그 시점까지의 이력을 바탕으로 다음 4가지 feature를 계산한다.

1. 최근 3회 측정 평균 (recent-3 mean)
2. 검사값 변화율 (rate of change) — 이번 방문 값과 직전 관측값의 차이
3. 검사값 표준편차 (rolling std) — 최근 3회 방문 기준 변동성
4. 방문 간격 Δt — 직전 방문으로부터 경과 일수

기본 설정 기준 검사 항목 5개 × feature 3개 + 공통 Δt로 총 16차원의 temporal feature 벡터가
방문마다 생성되며, 그래프 인코더가 만든 visit embedding과 결합되어 출력층으로 전달된다.

## 모델 구조

- 공유 인코더(shared encoder): 원본 MulT-EHR의 HGT(heterogeneous graph transformer)를 그대로
  사용하며, `patient` / `visit` / `diagnosis` / `prescription` 노드로 구성된 그래프 위에서
  동작한다.
- Temporal fusion: 각 visit 노드의 HGT 임베딩에 해당 방문의 temporal feature 벡터를 concat한
  뒤 출력층에 전달한다.
- Task-specific output layer: 공유 인코더 위에 `task_a`, `task_b` 두 개의 독립적인 선형
  출력층을 두고, task별로 forward를 각각 수행하되 옵티마이저는 공유한다.
- Loss: Task A는 Cross-Entropy, 희귀 이벤트에 가까운 Task B는 클래스 불균형 완화를 위해
  Focal Loss(γ=2.0)를 사용한다.
- 클래스 불균형 처리: Task A는 undersampling(다수 클래스를 소수 클래스 개수만큼 줄임), Task B는
  oversampling(소수 클래스를 다수 클래스 개수만큼 복제)을 학습 배치에 적용한다 (`sampling.py` 참고).

## 저장소 구조

```
preprocess.py                    원본 MIMIC-IV CSV -> 환자 중심 타임라인 -> temporal feature
                                  -> Task A/B 레이블 -> 환자 단위 split
construct_graph/graph_constructor.py   preprocess.py 결과물로 patient/visit/diagnosis/
                                  prescription DGL heterograph 구성
get_graph.py                     전처리 + 그래프 생성을 한 번에 실행하는 entrypoint
data.py                          그래프, temporal feature, 레이블, split 로딩
sampling.py                      undersample(Task A) / oversample(Task B)
models/GNN.py, models/HGT.py     공유 HGT 인코더 + task_a/task_b 출력층
losses.py                        FocalLoss
metrics.py                       binary task용 AUROC / AUPRC / Precision@10%
parse.py                         config로부터 optimizer / model / loss 생성
cli_args.py                      커맨드라인 인자 파싱 및 config 오버라이드
trainers/train_task_ab.py        Task A + Task B 결합 학습 루프
main.py                          학습 entrypoint
configs/construct_graph/MIMIC4.yml   전처리 config (raw 경로, 검사 itemid, 레이블 윈도우,
                                  약물 키워드, split 비율)
configs/HGT_TaskAB_MIMIC4.yml    학습 config (모델, optimizer, loss, checkpoint)
```

## 환경 설정

```bash
pip install pandas pyarrow pyyaml numpy scikit-learn torch dgl tqdm wandb
```

[MIMIC-IV](https://physionet.org/content/mimiciv/) 접근 권한(PhysioNet 자격 취득)과 `hosp/`
모듈 로컬 다운로드가 필요하다. `patients.csv(.gz)`, `admissions.csv(.gz)`,
`diagnoses_icd.csv(.gz)`, `prescriptions.csv(.gz)`, `labevents.csv(.gz)`가 해당 경로 안에
있어야 한다.

## 파이프라인 실행 방법

1단계 — 전처리 + 그래프 생성: 원본 `hosp/` 테이블을 읽어 환자 타임라인 parquet 파일과, 학습에
쓰이는 DGL 그래프/레이블/temporal feature/split을 생성한다.

```bash
python get_graph.py --data_path /path/to/mimic-iv/hosp
```

자주 쓰는 옵션들 (모두 선택 사항이며, 검사 itemid나 레이블 윈도우, 약물 키워드, split 비율 등
나머지 설정은 `configs/construct_graph/MIMIC4.yml`에서 관리한다):

```bash
python get_graph.py \
  --data_path /path/to/mimic-iv/hosp \
  --processed_path ./data/processed/ \
  --graph_output_path ./data/graphs/
```

그래프 생성 없이 temporal feature/레이블 전처리만 실행하려면:

```bash
python preprocess.py --data_path /path/to/mimic-iv/hosp
```

2단계 — 학습:

```bash
python main.py
```

yaml config를 직접 수정하지 않고도 주요 하이퍼파라미터를 커맨드라인에서 덮어쓸 수 있다.

```bash
python main.py \
  --config HGT_TaskAB_MIMIC4.yml \
  --lr 0.001 \
  --batch_size 2048 \
  --epochs 200 \
  --hidden_dim 256 \
  --focal_gamma 2.0
```

3단계 — 결과물: `checkpoint.path`(기본값 `./checkpoints/HGT_TaskAB_MIMIC4/`) 아래에 다음이
저장된다.

- `model_v<epoch>.pt` — 매 epoch 갱신되는 최신 checkpoint
- `best_model.pt` — Task A/Task B validation AUROC 평균 기준(`train.best_metric`으로
  `roc_auc` / `pr_auc` 선택 가능) 최고 성능 checkpoint
- `training_stats.json` — epoch별 train/val 지표
- `results.json` — 두 task의 test set AUROC / AUPRC / Precision@10%와 해당 run에 사용된
  하이퍼파라미터

## Citation

이 저장소는 원본 MulT-EHR 인코더를 기반으로 한다.

```
@article{chan2024multi,
  title={Multi-task heterogeneous graph learning on electronic health records},
  author={Chan, Tsai Hor and Yin, Guosheng and Bae, Kyongtae and Yu, Lequan},
  journal={Neural Networks},
  pages={106644},
  year={2024},
  publisher={Elsevier}
}
```
