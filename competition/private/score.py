"""제출 파일 채점 (리더보드 역할).

사용: python competition/private/score.py submissions/baseline.csv.gz submissions/final.csv.gz
지표: WAPE = sum|정답 - 예측| / sum|정답|   (낮을수록 좋음)
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def wape(y, p):
    return (y - p).abs().sum() / y.abs().sum()


def main(paths):
    ans = pd.read_csv(HERE / "test_y.csv.gz")
    for p in paths:
        sub = pd.read_csv(p)
        assert len(sub) == len(ans) and (sub["id"].values == ans["id"].values).all(), "id 가 test_x 와 다름"
        assert sub["target"].notna().all(), "빈 예측값이 있음"
        print(f"{Path(p).name:<20} WAPE = {wape(ans['target'], sub['target']):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
