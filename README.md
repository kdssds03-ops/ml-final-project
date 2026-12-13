# 전력 고객별 4주 앞 시간별 사용량 예측

기계학습실습 기말 개별 프로젝트입니다. 수업 실습과제처럼 Kaggle 형식(train 파일, test 파일, 제출 파일)으로 문제를 직접 만들고 풀었습니다.

포르투갈 전력 고객 329명의 2014-11-02 23시까지 사용 기록을 보고, 11월 3일 0시부터 4주(672시간) 동안 고객마다 매시간 몇 kWh를 쓸지 맞히는 문제입니다. 전력 회사가 다음 달 전력 구매량을 정할 때 쓰는 종류의 예측입니다.

| 항목 | 내용 |
|---|---|
| 데이터 | UCI ElectricityLoadDiagrams20112014 (15분 간격, CC BY 4.0). 1시간 단위 kWh 로 합산, 고객 329명 |
| 예측 대상 | 2014-11-03 00시 ~ 11-30 23시, 고객 329명 x 672시간 = 221,088개 |
| 학습 데이터 | 2011-01-01 ~ 2014-11-02 시간별 사용량. test 기간 값은 들어 있지 않음 |
| 지표 | WAPE = Σ\|정답 − 예측\| / Σ정답 (낮을수록 좋음) |
| 기준선 | 수업 base 노트북 순서: 고객 번호, 시각, 요일, 월 → GradientBoostingRegressor |

## 결과 (test)

| 방법 | test WAPE |
|---|---|
| 기준선 (GBR, 달력 특성 4개) | 0.6246 |
| 직전 4주 같은 요일·시각 평균 | 0.1998 |
| 지난주 같은 요일·시각 값 | 0.1756 |
| 작년 같은 시기 값 (올해 수준에 맞춤) | 0.1325 |
| 최종 LightGBM | 0.1120 |

기준선보다 82%, 학습 없이 과거 값을 베끼는 방법 중 가장 좋았던 작년 같은 시기보다 15% 낮습니다.

test 전에 과거 10개 시점(2013-11 ~ 2014-10)에서 같은 방식으로 검증했을 때 평균은 LightGBM 0.0917, 지난주 값 0.1098, 4주 평균 0.1149, 작년 같은 시기 0.1328 이었습니다. LightGBM 은 10번 모두 지난주 값보다 낮았지만 2014-08 한 번은 4주 평균(0.0744)이 LightGBM(0.0782)보다 나았습니다. 최종 설정을 이 10개 중 최근 5개로 골랐기 때문에 0.0917 은 실제보다 조금 좋게 나온 값일 수 있습니다.

test 점수가 검증 평균보다 나쁜 건 11월이 원래 어려운 달이었기 때문으로 보입니다. 지난주 값도 검증 평균 0.110 에서 test 0.176 으로 나빠졌습니다. 그리고 사용량이 가장 큰 고객 MT_362 의 평일 낮 사용량이 10월보다 40% 가량 줄었는데, 이 한 명이 전체 오차의 31% 를 차지했습니다.

## 풀이

자세한 설명과 그래프는 `notebooks/02_solution.ipynb` 에 있고, 여기에는 어떻게 풀었는지만 짧게 적었습니다.

지표는 WAPE 를 썼습니다. 고객마다 퍼센트 오차를 내서 평균하면(MAPE) 사용량이 0 에 가까운 시간에 값이 너무 커져서 쓰지 않았습니다.

4주 뒤를 맞혀야 해서 "어제 값"이나 "일주일 전 값"은 쓸 수 없습니다. 그 값도 test 기간 안에 있기 때문입니다(데이터 누수). 그래서 특성은 모두 11월 3일 0시 이전 기록으로만 만들었습니다. 11월 20일 목요일 14시를 맞힐 때는 10월 30일 목요일 14시 값을 보는 식입니다.

학습 데이터도 같은 상황으로 만들었습니다. 과거의 월요일 0시를 예측 시점으로 잡고 그 뒤 4주를 정답으로 두는 일을 2주 간격으로 70번 반복했습니다(rolling origin). 약 1,500만 행이 나와서 학습에는 25% 만 뽑아 썼습니다.

고객 크기가 시간당 1.6 kWh 에서 53,000 kWh 까지 차이 나서, 정답과 사용량 특성은 고객별 직전 4주 평균으로 나눈 값을 썼습니다. 예측한 뒤 다시 곱해서 kWh 로 되돌립니다. 이렇게 하면 329명을 모델 하나로 학습할 수 있습니다.

특성은 최근 1~8주의 같은 요일·시각 값, 최근 사용량 추세, 작년 같은 시기의 변화, 달력·공휴일, 고객 성격까지 24개입니다. 서머타임 전환일에 잘못 기록된 값은 전날 같은 시각 값으로 바꿨습니다.

모델은 LightGBM 입니다. 학습 행이 380만 개라 sklearn 의 GradientBoostingRegressor 로는 너무 오래 걸렸습니다. 검증은 무작위로 나누지 않고, 과거 10개 시점에서 그 전 데이터로만 학습해 뒤 4주를 맞히는 백테스트로 했습니다.

백테스트 평균 WAPE 는 다음과 같습니다. 모두 처음 설정(num_leaves=63, min_data_in_leaf=200)에서 하나씩만 바꾼 결과입니다.

| 실험 | 평균 WAPE | 결정 |
|---|---|---|
| L1 손실 | 0.0917 | 채택 |
| Huber 손실 | 0.0945 | |
| L2 손실 | 0.0954 | |
| doy(1년 중 몇 번째 날), month 추가 | 0.1013 | 뺌. 2014-06 fold 가 0.103 에서 0.187 로 나빠짐 |
| 작년 계절 특성 제거 | 0.0955 | 유지 |
| 고객 성격 특성 제거 | 0.0929 | 유지 (차이 작음) |
| 공휴일 특성 제거 | 0.0930 | 유지 (차이 작음) |

doy 와 month 를 넣으면 오히려 나빠졌습니다. 학습 데이터가 2년 남짓이라 특정 날짜를 외운 것으로 보입니다.

그리드서치는 6개 조합을 최근 5개 시점으로 비교했는데 0.0927 ~ 0.0948 로 차이가 작았고, num_leaves=63, min_data_in_leaf=1000 을 골랐습니다.

## 오차 분석 (test)

첫날 WAPE 는 0.071 이고 그 뒤로는 0.08 ~ 0.16 사이를 오르내립니다. 28일 중 모든 날에서 같은 날 지난주 값보다 낮았습니다.

규모 상위 25% 고객이 전체 오차의 87% 를 냅니다. WAPE 가 큰 고객 오차에 좌우되는 지표라서 그렇습니다. 오차 1위인 MT_362 는 11월 평일 낮(9~17시) 사용량이 직전 4주보다 40% 가량 줄었고, 모델은 그 일부만 따라갔습니다(이 고객 WAPE 0.189, 지난주 값 0.381).

특성 중요도(gain, 나무를 나눌 때 그 특성이 줄인 오차의 합)는 직전 4주 평균과 중앙값이 합쳐서 76%, 지난주 값이 9% 입니다. 작년 계절 특성은 중요도가 작게 나오지만 빼면 백테스트가 나빠집니다.

## 폴더 구성

```
competition/
  public/      train.parquet, test_x.csv.gz, sample_submission.csv.gz   (풀이용)
  private/     test_y.csv.gz(정답), score.py(채점)
src/
  make_dataset.py      원본 다운로드, 대회 파일 생성
  features.py          rolling origin 특성 생성, 서머타임 보정, WAPE
  run_experiments.py   백테스트(손실함수, 특성 제거, 그리드서치), results/backtest.json 저장
notebooks/
  01_baseline.ipynb    수업 base 노트북 형식 기준선 -> submissions/baseline.csv.gz
  02_solution.ipynb    EDA, 문제 재구성, 백테스트 결과, 최종 학습·제출, 오차 분석 -> submissions/final.csv.gz, figures/
results/backtest.json      백테스트 결과 (02 노트북이 불러옴)
submissions/baseline.csv.gz  기준선 제출 파일 (02 노트북이 비교에 씀)
```

제출 파일 형식은 `sample_submission.csv.gz` 와 같습니다. `id` 는 `test_x.csv.gz` 의 `id`, `target` 은 예측 사용량(kWh)입니다.

## 실행 방법 (Colab 기준)

따로 설치하거나 올릴 파일은 없습니다. 필요한 라이브러리(pandas, scikit-learn, lightgbm, pyarrow)는 Colab 에 이미 들어 있고, 데이터는 노트북 첫 셀이 이 저장소에서 받아 옵니다.

1. 아래 링크로 노트북을 엽니다.
   - 기준선: [01_baseline.ipynb](https://colab.research.google.com/github/kdssds03-ops/ml-final-project/blob/main/notebooks/01_baseline.ipynb)
   - 최종 풀이: [02_solution.ipynb](https://colab.research.google.com/github/kdssds03-ops/ml-final-project/blob/main/notebooks/02_solution.ipynb)
2. 메뉴에서 런타임 → 모두 실행을 누릅니다. Google 에서 작성한 노트북이 아니라는 경고가 뜨면 "무시하고 계속하기"를 누르면 됩니다. GPU 는 쓰지 않습니다.
3. 첫 셀이 저장소를 `/content/ml-final-project` 폴더로 받습니다. 데이터는 그 안의 `competition/public/`(풀이용)과 `competition/private/`(채점용 정답)에 있고, 경로는 노트북에 맞춰져 있어서 고칠 것이 없습니다.
4. 결과를 확인합니다.

| 노트북 | 확인할 곳 | 나와야 하는 값 | 새로 생기는 파일 |
|---|---|---|---|
| 01_baseline | [5] 셀 출력 | Validation WAPE 0.5402 | `submissions/baseline.csv.gz` |
| 02_solution | 5절 첫 번째 표 | 베이스라인 0.6246, 최종 LightGBM 0.1120 | `submissions/final.csv.gz`, `figures/`, `results/final_metrics.json` |

두 노트북은 따로 돌려도 됩니다. 02 가 비교에 쓰는 기준선 제출 파일은 저장소에 들어 있습니다. 라이브러리 버전이 다르면 소수점 넷째 자리가 조금 달라질 수 있습니다.

02 는 "4. 최종 학습과 제출"의 첫 셀(학습 표 만들기와 LightGBM 학습)이 가장 오래 걸립니다. 메모리는 가장 많을 때 약 5.5GB 라서 Colab 무료 런타임(약 12GB)에서 돌아갑니다. 중간에 세션이 끊기면 런타임 → 세션 다시 시작 및 모두 실행을 누르면 됩니다.

제출 파일만 따로 채점하려면 노트북 맨 아래에 새 셀을 만들어 실행합니다.

```
!cd ml-final-project && python competition/private/score.py submissions/baseline.csv.gz submissions/final.csv.gz
```

### 내 컴퓨터에서 돌릴 때

git 과 Python 3.11 이상이 필요합니다. 노트북을 Jupyter 로 열어 모두 실행하면 되고, Colab 과 마찬가지로 첫 셀이 저장소를 새로 받습니다. 코드를 고쳤다면 push 한 뒤에 돌려야 반영됩니다.

```bash
git clone https://github.com/kdssds03-ops/ml-final-project.git
cd ml-final-project
pip install -r requirements.txt
jupyter notebook notebooks/02_solution.ipynb
```

### 데이터와 백테스트를 처음부터 다시 만들 때

결과 파일이 저장소에 들어 있어서 채점이나 확인에는 필요 없습니다. 저장소 최상위 폴더에서 돌립니다.

```bash
python src/make_dataset.py        # 원본(약 260MB) 다운로드 후 competition/ 파일 생성
python src/run_experiments.py     # 백테스트 전체 (약 1시간), results/backtest.json 저장
```

데이터는 과제 용량 제한(25MB) 때문에 train 은 parquet, 나머지는 gzip 으로 압축한 CSV 로 저장했고 전부 합쳐 18MB 입니다.

## 데이터 출처

Trindade, A. (2015). ElectricityLoadDiagrams20112014 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86 (CC BY 4.0)

15분 간격 kW 값을 1시간 단위 kWh 로 합치고, test 시작 전까지 계속 사용 중인 고객 329명을 골라 2014-11-02 23시를 기준으로 train 과 test 로 나눴습니다(`src/make_dataset.py`). 원본(압축을 풀면 약 700MB)은 저장소에 넣지 않았고 `make_dataset.py` 가 다시 받습니다.
