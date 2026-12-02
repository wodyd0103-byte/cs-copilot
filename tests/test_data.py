import re
from datetime import datetime

import pandas as pd

from build_dataset import normalize, similarity_pairs, validate
from cs_copilot import tickets
from cs_copilot.config import CATEGORIES, STYLES, URGENCIES
from cs_copilot.voc import detect_spikes

BRANDS = tickets.load_brands()
FORMS = tickets.load_forms()


def _row(source_id, day, text, category="결제·환불", urgency="높음"):
    return {"id": source_id, "date": day, "text": text, "category": category, "urgency": urgency,
            "style": "정중", "source": "test"}


def test_train_tickets_are_valid():
    data = tickets.load_tickets()
    assert len(data) >= 400

    ids = [t["ticket_id"] for t in data]
    assert all(isinstance(i, int) for i in ids)
    assert len(set(ids)) == len(ids), "티켓 번호는 겹치면 안 된다"

    for t in data:
        assert t["brand"] in BRANDS
        assert t["form"] in FORMS
        assert t["label"]["category"] in CATEGORIES
        assert t["label"]["urgency"] in URGENCIES
        assert t["dataset"]["style"] in STYLES
        assert all(re.fullmatch(r"[a-z0-9_]+", tag) for tag in t["tags"])
        assert set(t["metadata"]) == set(tickets.METADATA_KEYS)
        if t["metadata"]["channel"] == "이메일":
            assert t["form"] == "general"
        # 양식 입력값은 그 양식에 있는 항목과 선택지만 쓴다
        allowed = {f["key"]: f for f in FORMS[t["form"]]["fields"]}
        for key, value in t["fields"].items():
            assert key in allowed
            if allowed[key]["type"] == "choice":
                assert value in [o["value"] for o in allowed[key]["options"]]

    df = tickets.to_frame(data)
    assert not df["text"].map(normalize).duplicated().any()
    assert df["category"].value_counts().min() >= 60
    assert df["brand"].nunique() == len(BRANDS)


def test_ticket_ids_stay_the_same_when_data_is_added():
    rows = [_row("X1", "2026-10-01", "결제했는데 젬이 안 들어왔어요"),
            _row("X2", "2026-10-02", "로그인이 안 돼요", "계정·보안", "보통")]
    first = tickets.assign_ticket_ids([tickets.make_ticket(r, BRANDS, FORMS) for r in rows], previous={})
    previous = {t["dataset"]["source_id"]: t["ticket_id"] for t in first}
    assert sorted(previous.values()) == [tickets.FIRST_TICKET_ID, tickets.FIRST_TICKET_ID + 1]

    rows.append(_row("X3", "2026-09-01", "환불하고 싶어요", urgency="보통"))  # 날짜는 더 이르지만 나중에 추가됨
    second = tickets.assign_ticket_ids([tickets.make_ticket(r, BRANDS, FORMS) for r in rows], previous)
    by_source = {t["dataset"]["source_id"]: t["ticket_id"] for t in second}
    assert by_source["X1"] == previous["X1"] and by_source["X2"] == previous["X2"]
    assert by_source["X3"] == max(previous.values()) + 1


def test_make_ticket_is_repeatable_and_follows_text_cues():
    row = _row("X9", "2026-11-12", "앱스토어에서 결제했는데 젬이 안 들어왔어요")
    a = tickets.make_ticket(row, BRANDS, FORMS)
    b = tickets.make_ticket(row, BRANDS, FORMS)
    assert a == b, "같은 원본이면 항상 같은 티켓이 나와야 한다"
    assert a["brand"] == "starfall_mobile"
    assert a["metadata"]["os"] == "iOS"
    assert {"event_nov_sale", "ver_3_2", "os_ios"} <= set(a["tags"])


def test_new_ticket_gets_system_tags():
    t = tickets.new_ticket("결제했는데 안 들어왔어요", "starfall_pc", "payment", "웹 양식", "Windows",
                           {"payment_method": "신용카드"}, ticket_id=999999,
                           now=datetime(2026, 11, 12, 20, 0, tzinfo=tickets.KST))
    assert t["tags"][:3] == ["brand_starfall_pc", "ch_web", "form_payment"]
    assert "event_nov_sale" in t["tags"]
    assert "vip" not in t["tags"]  # 계정 정보를 모르는 새 문의
    assert t["metadata"]["vip_tier"] is None


def test_ai_tags_flag_form_mismatch():
    tags = tickets.ai_tags("버그·오류", "높음", True, "낮음", FORMS["payment"])
    assert tags == ["ai_cat_bug", "ai_urgent", "ai_needs_human", "ai_form_mismatch"]
    assert "ai_form_mismatch" not in tickets.ai_tags("버그·오류", "보통", False, "낮음", FORMS["general"])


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
