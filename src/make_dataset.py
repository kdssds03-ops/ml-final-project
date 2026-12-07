"""UCI ElectricityLoadDiagrams20112014 원본으로 대회용 파일을 만든다.

실행: python src/make_dataset.py   (저장소 최상위 폴더에서)

만드는 파일
  competition/public/train.parquet         시간별 사용량(kWh), 행=시각, 열=고객  (2011-01-01 00시 ~ 2014-11-02 23시)
  competition/public/test_x.csv.gz           예측할 (고객, 시각) 목록             (2014-11-03 00시 ~ 2014-11-30 23시)
  competition/public/sample_submission.csv.gz
  competition/private/test_y.csv.gz          정답 (채점용)
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PUB = ROOT / "competition" / "public"
PRI = ROOT / "competition" / "private"

TEST_START = pd.Timestamp("2014-11-03 00:00")   # 월요일 0시 = 예측 시작 시점
TEST_END = pd.Timestamp("2014-11-30 23:00")     # 4주(28일 x 24시간 = 672시간)


def load_raw():
    """원본 zip 을 받아(처음 한 번) 15분 단위 표를 읽는다."""
    RAW.mkdir(parents=True, exist_ok=True)
    txt = RAW / "LD2011_2014.txt"
    if not txt.exists():
        print("원본 다운로드:", URL)
        data = urllib.request.urlopen(URL).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extract("LD2011_2014.txt", RAW)
    # 구분자 ';', 소수점 ',' (포르투갈식 표기)
    return pd.read_csv(txt, sep=";", decimal=",", index_col=0, parse_dates=True)


def to_hourly(q):
    """15분 kW -> 1시간 kWh.

    원본 시각은 15분 구간의 '끝' 시각이다 (첫 값 00:15, 마지막 값 2015-01-01 00:00).
    그래서 (00:00, 01:00] 구간의 4개 값을 더해 00시 값으로 붙인다 (closed=right, label=left).
    kW 값 x 0.25시간 = kWh.
    """
    return (q / 4).resample("1h", closed="right", label="left").sum()


def select_clients(h):
    """test 이전 데이터만 보고 예측 대상 고객을 고른다.

    - 2013-01-01 ~ 2014-11-02 사이 사용량 0 인 시간이 5% 미만 (2년 가까이 계속 사용 중)
    - 마지막 4주에도 0 인 시간이 5% 미만 (예측 시점에 살아있는 고객)
    """
    a = h.loc["2013-01-01":TEST_START - pd.Timedelta(hours=1)]
    last = h.loc[TEST_START - pd.Timedelta(days=28):TEST_START - pd.Timedelta(hours=1)]
    keep = ((a == 0).mean() < 0.05) & ((last == 0).mean() < 0.05)
    return list(h.columns[keep])


def main():
    q = load_raw()
    h = to_hourly(q)
    clients = select_clients(h)
    h = h[clients].round(3)
    print("고객 수:", len(clients), "/", q.shape[1])

    train = h.loc[:TEST_START - pd.Timedelta(hours=1)]
    test = h.loc[TEST_START:TEST_END]
    assert len(test) == 28 * 24

    PUB.mkdir(parents=True, exist_ok=True)
    PRI.mkdir(parents=True, exist_ok=True)
    train.index.name = "timestamp"
    # 과제 데이터 용량 제한(25MB) 때문에 CSV 대신 parquet(zstd 압축)으로 저장. 값은 소수 셋째 자리까지
    train.round(3).to_parquet(PUB / "train.parquet", compression="zstd", compression_level=22)

    # test: (고객, 시각) 을 한 행으로 펼친다. 고객 순서 -> 시각 순서
    long = test.stack().rename("target").reset_index()
    long.columns = ["timestamp", "client", "target"]
    long = long.sort_values(["client", "timestamp"]).reset_index(drop=True)
    long.insert(0, "id", np.arange(len(long)))
    long[["id", "client", "timestamp"]].to_csv(PUB / "test_x.csv.gz", index=False)
    long[["id"]].assign(target=0.0).to_csv(PUB / "sample_submission.csv.gz", index=False)
    long[["id", "target"]].to_csv(PRI / "test_y.csv.gz", index=False, float_format="%.3f")

    print("train:", train.shape, train.index.min(), "~", train.index.max())
    print("test :", len(long), "행", test.index.min(), "~", test.index.max())


if __name__ == "__main__":
    main()
