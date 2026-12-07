"""백테스트(시간 순서를 지키는 교차검증) 실험을 돌리고 결과를 results/backtest.json 에 저장한다.

실행: python src/run_experiments.py      (저장소 최상위 폴더에서, 약 1시간)

1. 단순 예측 3가지 (지난주 값, 직전 4주 평균, 작년 같은 시기)
2. LightGBM 손실함수 비교 (L1 / L2 / Huber)
3. 특성 묶음을 빼거나 넣어 보는 실험 (ablation)
4. 그리드서치 (num_leaves x min_data_in_leaf)
5. 고른 설정으로 다시 평가
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES, build_many, fix_dst, load_train, wape

ROOT = Path(__file__).resolve().parents[1]

# 학습용 예측 시점(origin): 2주 간격 월요일 70개. 정답 4주가 test 시작 전에 끝나야 한다
TRAIN_ORIGINS = pd.date_range("2012-02-06", "2014-10-06", freq="14D")
# 검증 시점 10개: 계절이 고르게 섞이도록 2013년 11월 ~ 2014년 10월
VAL_ORIGINS = pd.to_datetime(["2013-11-04", "2013-12-02", "2014-01-27", "2014-03-24", "2014-04-21",
                              "2014-06-16", "2014-07-14", "2014-08-11", "2014-09-08", "2014-10-06"])

BASE_PARAMS = dict(objective="l1", learning_rate=0.08, num_leaves=63, min_data_in_leaf=200,
                   bagging_fraction=0.7, bagging_freq=1, feature_fraction=0.8,
                   verbose=-1, num_threads=8, seed=0)
N_TREES = 400
SAMPLE_FRAC = 0.25      # 학습 행의 25% 만 무작위로 사용 (1,500만 행 -> 약 380만 행, 속도 때문)

# 날짜 자체를 나타내는 doy, month 는 실험에서 점수를 떨어뜨려 뺐다 -> 최종 특성 24개
FINAL_FEATURES = [f for f in FEATURES if f not in ("doy", "month")]

# 특성 묶음 (빼 보는 실험용)
LAST_YEAR = ["ly_rel", "ly_ratio"]
CLIENT_TRAITS = ["cv", "zero_frac", "log_scale", "night_ratio", "weekend_ratio"]
HOLIDAY = ["holiday", "offday", "special", "lw_holiday"]


def clean_train_rows(D):
    """학습에 쓰기 곤란한 행을 정리한다."""
    # 직전 4주에 0 인 시간이 절반 이상인 고객(계량기 미설치·중단)은 그 origin 에서 패턴을 배울 수 없어 뺀다
    D = D[(D.zero_frac < 0.5) & (D.scale > 0.01)].reset_index(drop=True)
    D["yn"] = D["yn"].clip(0, 5)      # 직전 4주 평균의 5배 이상은 5로 자름 (0.1% 미만)
    return D


def fit(D, rows, feats, params=None):
    """rows 에 해당하는 행으로 LightGBM 을 학습한다. 맞히는 값은 상대 사용량 yn."""
    p = dict(BASE_PARAMS, **(params or {}))
    ds = lgb.Dataset(D.loc[rows, feats].to_numpy(np.float32), D["yn"].values[rows])
    return lgb.train(p, ds, N_TREES)


def predict(model, df, feats):
    """상대 사용량을 예측한 뒤 고객 크기(scale)를 곱해 kWh 로 되돌린다."""
    return np.clip(model.predict(df[feats].to_numpy(np.float32)), 0, None) * df["scale"].values


def backtest(D, DV, U, feats=FINAL_FEATURES, params=None, folds=VAL_ORIGINS):
    """검증 시점마다, 그 전에 정답 구간이 끝난 행으로만 학습하고 뒤 4주를 맞힌다. fold 별 WAPE 목록을 돌려준다."""
    scores = []
    for v in folds:
        rows = ((D.origin + pd.Timedelta(days=28) <= v).values) & (U < SAMPLE_FRAC)
        model = fit(D, rows, feats, params)
        va = DV[DV.origin == v]
        scores.append(wape(va.y, predict(model, va, feats)))
    return scores


def main():
    w = fix_dst(load_train(ROOT / "competition" / "public" / "train.parquet"))
    A, idx = w.values.astype(np.float64), w.index
    D = clean_train_rows(build_many(A, idx, TRAIN_ORIGINS))   # 학습 행
    DV = build_many(A, idx, VAL_ORIGINS)                       # 검증 행
    U = np.random.default_rng(0).random(len(D))                # 25% 를 뽑기 위한 난수 (실험마다 같은 행)
    print("학습 행:", len(D), " 검증 행:", len(DV))

    res = {"folds": [str(v.date()) for v in VAL_ORIGINS]}

    def run(name, **kw):
        res[name] = backtest(D, DV, U, **kw)
        print(f"{name:<20} 평균 WAPE {np.mean(res[name]):.4f}", flush=True)

    # 1) 단순 예측: 학습 없이 과거 값을 그대로 쓴다
    by_origin = list(DV.groupby("origin"))
    res["naive_last_week"] = [wape(g.y, g.lw1 * g.scale) for _, g in by_origin]
    res["naive_4week_mean"] = [wape(g.y, g.w4mean * g.scale) for _, g in by_origin]
    res["naive_last_year"] = [wape(g.y, np.where(g.ly_rel.notna(), g.ly_rel, g.w4mean) * g.scale)
                              for _, g in by_origin]

    # 2) 손실함수
    run("lgbm_l1")
    run("lgbm_l2", params={"objective": "l2"})
    run("lgbm_huber", params={"objective": "huber"})

    # 3) 특성 묶음 넣기·빼기
    run("add_doy_month", feats=FEATURES)
    run("drop_last_year", feats=[f for f in FINAL_FEATURES if f not in LAST_YEAR])
    run("drop_client_traits", feats=[f for f in FINAL_FEATURES if f not in CLIENT_TRAITS])
    run("drop_holiday", feats=[f for f in FINAL_FEATURES if f not in HOLIDAY])

    # 4) 그리드서치 (시간 때문에 최근 5개 fold 로)
    res["grid"] = []
    for leaves in (31, 63, 127):
        for min_data in (200, 1000):
            p = {"num_leaves": leaves, "min_data_in_leaf": min_data}
            scores = backtest(D, DV, U, params=p, folds=VAL_ORIGINS[-5:])
            res["grid"].append({**p, "wape": scores})
            print(f"num_leaves={leaves:<4} min_data_in_leaf={min_data:<5} 평균 WAPE {np.mean(scores):.4f}", flush=True)

    # 5) 그리드서치에서 고른 설정으로 10개 fold 전체를 다시 평가
    #    (설정을 이 중 최근 5개 fold 로 골랐으므로 이 평균은 조금 낙관적일 수 있음)
    best = min(res["grid"], key=lambda r: np.mean(r["wape"]))
    res["final_params"] = {"num_leaves": best["num_leaves"], "min_data_in_leaf": best["min_data_in_leaf"]}
    run("lgbm_final", params=res["final_params"])

    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results" / "backtest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
