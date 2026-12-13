"""4주(672시간) 앞 시간별 전력 사용량 예측을 위한 학습 데이터 생성.

핵심 아이디어
1. 예측 시점(origin)을 하나 정하면, 그 이전 데이터만으로 특성을 만들고 이후 672시간을 정답으로 쓴다.
   origin 을 과거 여러 날짜로 옮겨 가며 같은 작업을 반복하면 학습 데이터가 여러 벌 생긴다 (rolling origin).
2. 고객마다 사용량 크기가 만 배 넘게 다르므로, 직전 4주 평균(scale)으로 나눈 '상대 사용량'을 예측한다.
   그러면 모든 고객을 모델 하나로 학습할 수 있다.
3. 미래 시각 t 의 특성은 origin 이전 값만 쓴다. t-7일 같은 '고정 지연'은 4주 앞에서는 미래가 되므로 쓰지 않고,
   "origin 직전 1주의 같은 요일·시각" 처럼 origin 기준으로 정의한다.
"""
import numpy as np
import pandas as pd

H = 28 * 24          # 예측 구간 길이 (시간)
WEEK = 7 * 24
YEAR = 364 * 24      # 52주 전 = 같은 요일

# 포르투갈 공휴일 (2013~2015년에는 성체축일, 10/5, 11/1, 12/1 이 일시 폐지됨)
HOLIDAYS = pd.to_datetime([
    "2011-01-01", "2011-04-22", "2011-04-24", "2011-04-25", "2011-05-01", "2011-06-10", "2011-06-23",
    "2011-08-15", "2011-10-05", "2011-11-01", "2011-12-01", "2011-12-08", "2011-12-25",
    "2012-01-01", "2012-04-06", "2012-04-08", "2012-04-25", "2012-05-01", "2012-06-07", "2012-06-10",
    "2012-08-15", "2012-10-05", "2012-11-01", "2012-12-01", "2012-12-08", "2012-12-25",
    "2013-01-01", "2013-03-29", "2013-03-31", "2013-04-25", "2013-05-01", "2013-06-10", "2013-08-15",
    "2013-12-08", "2013-12-25",
    "2014-01-01", "2014-04-18", "2014-04-20", "2014-04-25", "2014-05-01", "2014-06-10", "2014-08-15",
    "2014-12-08", "2014-12-25",
])
# 공휴일은 아니지만 사용 패턴이 크게 다른 날 (성탄 전야, 연말)
SPECIAL = pd.to_datetime(["2011-12-24", "2011-12-31", "2012-12-24", "2012-12-31",
                          "2013-12-24", "2013-12-31", "2014-12-24", "2014-12-31"])

# 서머타임 전환일: 원본은 3월에 1시간이 0, 10월에 1시간이 2배로 기록됨
DST_DAYS = pd.to_datetime(["2011-03-27", "2011-10-30", "2012-03-25", "2012-10-28",
                           "2013-03-31", "2013-10-27", "2014-03-30", "2014-10-26"])


def load_train(path):
    """train.parquet -> (시각 x 고객) 표"""
    return pd.read_parquet(path)


def fix_dst(w):
    """서머타임 전환일의 0~1시 값을 전날 같은 시각 값으로 바꾼다."""
    w = w.copy()
    for d in DST_DAYS:
        for hr in (0, 1):
            t = d + pd.Timedelta(hours=hr)
            if t in w.index:
                w.loc[t] = w.loc[t - pd.Timedelta(days=1)].values
    return w


def day_flags(ts):
    """시각 배열 -> (공휴일 여부, 일요일·공휴일 여부, 특별일 여부)"""
    day = ts.normalize()
    hol = day.isin(HOLIDAYS)
    off = hol | (ts.dayofweek == 6)
    return hol.astype(np.int8), off.astype(np.int8), day.isin(SPECIAL).astype(np.int8)


def build_origin(A, index, i, with_target=True):
    """origin 위치 i (index[i] 가 월요일 0시) 에서 이후 672시간 x 모든 고객의 특성 행을 만든다.

    A: (시각 수 x 고객 수) numpy 배열. i 이전 행만 특성에 사용한다.
    반환: 672시간 x 329명 = 221,088행의 표. 한 행이 (몇 시간 뒤 k, 고객 c) 하나.

    순서: (1) 과거 기록에서 고객별 요약값을 만든다 (2) 미래 672시간 x 고객 모든 조합의 행 번호를 만든다
          (3) 요약값에서 각 행에 해당하는 값을 꺼내 특성 표를 만든다
    """
    C = A.shape[1]
    hist = A[:i]
    eps = 1e-3

    # 고객별 기준 크기: 직전 4주 시간당 평균
    scale = hist[-4 * WEEK:].mean(0) + eps

    # (1) 과거 기록 요약. 아래 배열은 모두 (주 안의 위치 168칸 x 고객) 모양이다.
    #     origin 이 월요일 0시이므로 0번 칸 = 월요일 0시, 167번 칸 = 일요일 23시
    w1 = hist[-WEEK:]
    w2 = hist[-2 * WEEK:-WEEK]
    w4 = hist[-4 * WEEK:].reshape(4, WEEK, C)          # 직전 4주를 (4주 x 168칸 x 고객)으로 접는다
    w8 = hist[-8 * WEEK:].reshape(8, WEEK, C).mean(0)  # 직전 8주를 같은 칸끼리 평균
    w4mean, w4med, w4std = w4.mean(0), np.median(w4, 0), w4.std(0)   # 4주 중 같은 요일·시각끼리 평균·중앙값·표준편차
    lastday = hist[-24:]                       # 직전 하루의 시간대별 값

    # 52주 전(같은 요일) 같은 구간과, 그 직전 4주 -> 작년의 '4주 뒤 변화율'
    ly = A[i - YEAR:i - YEAR + H]
    ly_prev = A[i - YEAR - 4 * WEEK:i - YEAR].mean(0)
    ly_next = ly.mean(0)
    # 작년 값이 믿을 만할 때만 쓴다: 작년 사용량이 지금의 20% 도 안 되거나(그때는 아직 고객이 아니었음)
    # 작년 직전 4주에 0 이 5% 넘게 있으면(기록 누락) NaN 으로 두고, LightGBM 이 빈 값으로 처리한다
    ly_valid = (ly_prev > 0.2 * scale) & ((A[i - YEAR - 4 * WEEK:i - YEAR] == 0).mean(0) < 0.05)

    # (2) 미래 672시간 x 고객 329명의 모든 조합. k = [0,0,...,0,1,1,...], c = [0,1,...,328,0,1,...]
    k = np.repeat(np.arange(H), C)            # 미래 시간 번호 0~671
    c = np.tile(np.arange(C), H)              # 고객 번호
    s = scale[c]
    kw = k % WEEK                              # 주 안의 위치 (origin 이 월요일 0시이므로 요일·시각과 같음)
    ts = index[i] + pd.to_timedelta(k, unit="h")
    hol, off, special = day_flags(ts)

    # 직전 1주 같은 요일이 공휴일이었다면 (예: 지난 월요일이 공휴일) 그 값은 덜 믿을 만하다
    lw_ts = index[i - WEEK] + pd.to_timedelta(kw, unit="h")
    lw_hol, _, _ = day_flags(lw_ts)

    with np.errstate(invalid="ignore", divide="ignore"):
        ly_ratio = np.where(ly_valid, ly_next / ly_prev, np.nan)
        ly_rel = np.where(ly_valid[c], ly[k, c] / ly_prev[c], np.nan)

    # (3) w1[kw, c] 는 "각 행의 주 안 위치 kw, 고객 c 에 해당하는 칸"을 한꺼번에 꺼내는 numpy 인덱싱이다.
    #     for 문으로 221,088번 꺼내는 것과 결과는 같고 훨씬 빠르다. 꺼낸 값은 scale(s)로 나눠 상대값으로 만든다
    f = pd.DataFrame({
        "client": c.astype(np.int16),
        "k": k.astype(np.int16),
        "hday": (k // 24).astype(np.int8),          # 몇 일 뒤인지 (0~27)
        "hour": ts.hour.astype(np.int8),
        "dow": ts.dayofweek.astype(np.int8),
        "month": ts.month.astype(np.int8),
        "doy": ts.dayofyear.astype(np.int16),
        "holiday": hol, "offday": off, "special": special, "lw_holiday": lw_hol,
        # 최근 패턴 (모두 scale 로 나눈 상대값)
        "lw1": w1[kw, c] / s,
        "lw2": w2[kw, c] / s,
        "w4mean": w4mean[kw, c] / s,
        "w4med": w4med[kw, c] / s,
        "w4std": w4std[kw, c] / s,
        "w8mean": w8[kw, c] / s,
        "lastday": lastday[k % 24, c] / s,
        # 최근 수준 변화
        "trend_1w": (w1.mean(0) / scale)[c],
        "trend_8w": (hist[-8 * WEEK:].mean(0) / scale)[c],
        "trend_13w": (hist[-13 * WEEK:].mean(0) / scale)[c],
        # 작년 같은 시기 (계절 변화)
        "ly_rel": ly_rel.astype(np.float32),                   # 작년 같은 시각 / 작년 직전 4주 평균
        "ly_ratio": ly_ratio[c].astype(np.float32),           # 작년 4주 뒤 평균 / 작년 직전 4주 평균
        # 고객 성격
        "cv": (hist[-4 * WEEK:].std(0) / scale)[c],                       # 변동성
        "zero_frac": ((hist[-4 * WEEK:] < eps).mean(0))[c],               # 0 인 시간 비율
        "log_scale": np.log(s),                                            # 고객 규모
        "night_ratio": (w4mean[np.arange(WEEK) % 24 < 6].mean(0) / scale)[c],  # 새벽 사용 비율
        "weekend_ratio": (w4mean[5 * 24:].mean(0) / scale)[c],             # 주말 사용 비율
    })
    for col in f.columns:                      # 메모리를 아끼려고 float32 로
        if f[col].dtype == np.float64:
            f[col] = f[col].astype(np.float32)
    f["scale"] = s.astype(np.float32)
    f["origin"] = index[i]
    if with_target:
        y = A[i:i + H][k, c]
        f["y"] = y.astype(np.float32)
        f["yn"] = (y / s).astype(np.float32)                  # 모델이 맞히는 값 = 상대 사용량
    return f


# doy, month 는 실험에서 점수를 떨어뜨려 최종 모델에서는 뺐다 (run_experiments.FINAL_FEATURES, 24개)
FEATURES = ["hday", "hour", "dow", "month", "doy", "holiday", "offday", "special", "lw_holiday",
            "lw1", "lw2", "w4mean", "w4med", "w4std", "w8mean", "lastday",
            "trend_1w", "trend_8w", "trend_13w", "ly_rel", "ly_ratio",
            "cv", "zero_frac", "log_scale", "night_ratio", "weekend_ratio"]


def build_many(A, index, origins, with_target=True):
    """여러 origin 의 특성 표를 위아래로 붙인다 (rolling origin)."""
    pos = index.get_indexer(origins)
    assert (pos >= 0).all(), "origin 이 데이터 범위 밖"
    return pd.concat([build_origin(A, index, i, with_target) for i in pos], ignore_index=True)


def set_korean_font():
    """그래프 한글 표시. 설치된 한글 폰트 중 하나를 고른다. Colab 에는 한글 폰트가 없어서 나눔 폰트를 설치한다."""
    import glob, subprocess, sys
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if "google.colab" in sys.modules and not glob.glob("/usr/share/fonts/truetype/nanum/*.ttf"):
        subprocess.run("apt-get -qq install -y fonts-nanum > /dev/null", shell=True)
    for path in glob.glob("/usr/share/fonts/truetype/nanum/*.ttf"):
        font_manager.fontManager.addfont(path)
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("AppleGothic", "Malgun Gothic", "NanumGothic"):
        if name in names:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def wape(y, p):
    """WAPE = sum|y - p| / sum|y|"""
    y = np.asarray(y, dtype=float)
    return np.abs(y - np.asarray(p, dtype=float)).sum() / np.abs(y).sum()
