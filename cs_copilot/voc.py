"""VOC 분석: 주간 문의량 집계와 급증 감지.

패치 직후 버그 문의가 몰리는 것처럼, 개별 문의로는 안 보이는 대규모 이슈를
유형별 주간 문의 수가 평소보다 크게 늘었는지로 찾아낸다.
"""
import pandas as pd


def weekly_counts(df: pd.DataFrame, date_col: str = "date", cat_col: str = "category") -> pd.DataFrame:
    """행: 주 시작일(월요일), 열: 유형, 값: 문의 수."""
    week = pd.to_datetime(df[date_col]).dt.to_period("W").dt.start_time.rename("week")
    return pd.crosstab(week, df[cat_col])


def detect_spikes(df: pd.DataFrame, date_col: str = "date", cat_col: str = "category",
                  ratio: float = 2.0, min_count: int = 5) -> list[dict]:
    """유형별 주간 문의 수가 평소(주간 중앙값)의 ratio배 이상이고 min_count건 이상인 주를 찾는다.

    평균 대신 중앙값을 쓰는 이유: 급증한 주 자체가 기준값을 끌어올리지 않게 하기 위해서다.
    """
    counts = weekly_counts(df, date_col, cat_col)
    spikes = []
    for cat in counts.columns:
        baseline = max(float(counts[cat].median()), 1.0)
        for week, n in counts[cat].items():
            if n >= min_count and n >= ratio * baseline:
                spikes.append({"week": week, "category": cat, "count": int(n),
                               "baseline": baseline, "ratio": n / baseline})
    return sorted(spikes, key=lambda s: (s["week"], -s["ratio"]))
