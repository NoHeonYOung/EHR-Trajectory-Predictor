**[프로젝트 개요 및 작업 범위]**
현재 폴더에 있는 코드는 기존 `MuIT-EHR`의 원본 코드입니다. 
이 코드를 바탕으로 MIMIC-IV 데이터를 활용한 '다중 작업 임상 시계열 예측(Multi-task Clinical Time-Series Prediction)' 파이프라인을 새롭게 구축하려고 합니다.
* **구조 변경 및 삭제 허용:** 현재 원본 코드에 포함된 불필요한 시각화 코드(`.ipynb` 등), 벤치마크, 기타 제 프로젝트 목적과 무관한 파일들은 과감하게 삭제해 주세요. 오직 아래의 요구사항을 구현하는 데 필요한 핵심 파이프라인만 남도록 파일 및 디렉토리 구조를 자유롭게 재편(Refactoring)해도 좋습니다.

**[요구사항 1: 데이터 전처리 및 Temporal Feature 엔지니어링]**
* MIMIC-IV 원본 테이블(patients, admissions, diagnoses_icd, prescriptions, labevents)을 병합하여 환자 단위(Patient-centered)로 방문 이력을 시간순으로 정렬하는 전처리 스크립트(`preprocess.py` 등)를 작성해 주세요.
* 단순 요약 통계가 아닌, 시간 흐름을 반영하기 위해 각 방문 시점 기준으로 다음 4가지 Temporal Feature를 파생 변수로 계산해 주세요:
  1. 최근 3회 측정 평균
  2. 검사값 변화율
  3. 검사값 표준편차
  4. 방문 간격 (Delta t)

**[요구사항 2: 타겟 레이블(Label) 정의 및 데이터 분할]**
* 전처리 시 다음 두 가지 Task에 대한 레이블을 생성해 주세요.
  * Task A: 고혈압 또는 당뇨병이 없는 환자를 대상으로 향후 일정 기간 내 질병이 새롭게 발생할 가능성 (Occurrence)
  * Task B: 이미 고혈압 또는 당뇨병을 보유한 환자를 대상으로 향후 6개월 내 혈압 상승, HbA1c 증가, 복약 중단, 재입원 등 관리 실패 가능성 (Failure)
* 환자 단위(Patient-level)로 데이터를 Train 70%, Validation 15%, Test 15% 비율로 분할해 주세요.
* 클래스 불균형 해소를 위해 데이터 로더 단에서 Task A는 Undersampling을, Task B는 Oversampling을 적용해 주세요.

**[요구사항 3: MulT-EHR 모델 아키텍처 수정]**
* 기존 MulT-EHR의 공유 인코더(Shared Encoder) 구조는 유지하되, 요구사항 1에서 생성한 Temporal Feature가 기존 그래프 임베딩과 결합되어 입력될 수 있도록 Input 부분을 수정해 주세요.
* 인코더를 통과한 이후의 출력층을 2개의 독립적인 Task-specific Output Layer (Task A Head, Task B Head)로 분리해 주세요.

**[요구사항 4: 손실 함수(Loss) 및 학습 루프]**
* Task A와 Task B의 Loss를 각각 계산하여 훈련 시 합산(Joint 학습)하는 구조로 훈련 루프(Training Loop)를 변경해 주세요.
* 특히 희귀 이벤트 예측에 가까운 Task B의 편향을 막기 위해, Task B의 손실 함수는 일반 Cross-Entropy 대신 **Focal Loss (gamma=2.0)**를 적용하여 구현해 주세요.