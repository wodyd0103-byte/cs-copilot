import pandas as pd

from build_dataset import normalize, similarity_pairs, validate
from cs_copilot.config import CATEGORIES, STYLES, TRAIN_PATH, URGENCIES
from cs_copilot.voc import detect_spikes


def test_train_dataset_is_valid():
    df = pd.read_csv(TRAIN_PATH, dtype=str)
    assert len(df) >= 400
    assert set(df["category"]) == set(CATEGORIES)
    assert set(df["urgency"]) <= set(URGENCIES)
    assert set(df["style"]) <= set(STYLES)
    assert not df["text"].map(normalize).duplicated().any()
    # 유형별 건수가 고르게 들어 있어야 한다
    assert df["category"].value_counts().min() >= 60


def test_validate_catches_bad_rows():
    df = pd.DataFrame({
        "id": ["A1", "A2", "A3"],
        "date": ["2026-10-01", "2026-13-01", "2026-10-02"],
        "text": ["결제했는데 안 들어와요", "결제 했는데 안 들어와요!", "로그인이 안 돼요"],
        "category": ["결제·환불", "결제·환불", "없는유형"],
        "urgency": ["높음", "높음", "보통"],
        "style": ["정중", "정중", "정중"],
    })
    errors = " ".join(validate(df, ["id", "date", "text", "category", "urgency", "style"]))
    assert "날짜 형식 오류" in errors
    assert "없는유형" in errors
    assert "같은 문장 중복" in errors  # 띄어쓰기·문장부호만 다른 문장


def test_similarity_pairs_finds_near_duplicate():
    pairs = similarity_pairs(["결제했는데 젬이 안 들어왔어요", "결제했는데 젬이 안 들어왔어요 ㅠㅠ", "매칭이 오래 걸려요"])
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_detect_spikes():
    rows = []
    for week_start in ["2026-10-05", "2026-10-12", "2026-10-19", "2026-10-26"]:
        rows += [{"date": week_start, "category": "버그·오류"}] * 2
    rows += [{"date": "2026-10-20", "category": "버그·오류"}] * 6  # 10월 19일 주에 8건으로 급증
    spikes = detect_spikes(pd.DataFrame(rows))
    assert len(spikes) == 1
    assert spikes[0]["category"] == "버그·오류"
    assert spikes[0]["count"] == 8
    assert str(spikes[0]["week"].date()) == "2026-10-19"
