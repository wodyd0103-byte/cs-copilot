from cs_copilot import rules, tickets
from cs_copilot.pipeline import CSCopilot

copilot = CSCopilot()


def test_hacking_is_critical_and_needs_human():
    r = copilot.analyze("모르는 사람이 제 계정에 로그인했어요 해킹당한 것 같아요")
    assert r.category == "계정·보안"
    assert r.urgency == "높음"
    assert r.needs_human


def test_payment_missing():
    r = copilot.analyze("결제했는데 재화가 안 들어왔어요")
    assert r.category == "결제·환불"
    assert any(f.id == "FAQ-005" for f in r.faqs)


def test_offline_answer_has_greeting():
    r = copilot.analyze("매칭이 너무 오래 걸려요")
    assert r.answer_draft.startswith("안녕하세요, 고객님.")
    assert r.mode == "offline"


def test_llm_falls_back_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    r = copilot.analyze("게임이 계속 튕겨요", use_llm=True)
    assert r.mode == "offline"
    assert r.warnings


def test_password_inquiry_finds_password_faq_first():
    # 이전에는 "어떻게 ~나요" 말투가 겹친 '회원 탈퇴' FAQ가 1순위로 나왔다
    r = copilot.analyze("로그인하려는데 비밀번호가 기억이 안 나요 어떻게 찾나요")
    assert r.faqs[0].id == "FAQ-002"
    assert "비밀번호 찾기" in r.answer_draft


def test_category_probs_raise_faqs_of_likely_category():
    query = "로그인하려는데 비밀번호가 기억이 안 나요 어떻게 찾나요"
    plain = copilot.retriever.search(query, top_k=1)
    weighted = copilot.retriever.search(query, top_k=1, category_probs={"계정·보안": 0.9, "기타": 0.02})
    assert plain[0].id == "FAQ-020"  # 분류 정보가 없으면 말투가 겹친 FAQ가 이긴다
    assert weighted[0].id == "FAQ-002"


def test_brand_specific_faq_and_greeting():
    brands = tickets.load_brands()
    mobile = copilot.analyze("앱스토어에서 산 패키지 환불받고 싶어요", brand=brands["starfall_mobile"])
    assert mobile.faqs[0].id == "FAQ-021"
    assert mobile.answer_draft.startswith("안녕하세요, 고객님. 스타폴 아레나 모바일 고객지원팀입니다.")
    pc_hits = copilot.retriever.search("앱스토어에서 산 패키지 환불받고 싶어요", top_k=22, brand="starfall_pc")
    assert "FAQ-021" not in [h.id for h in pc_hits], "PC 브랜드에는 모바일 전용 FAQ가 나오면 안 된다"


def test_frustration_score():
    assert rules.frustration_score("안녕하세요 문의드립니다") == 0
    assert rules.frustration_score("억울하고 짜증나요 빨리 해결해주세요!!") >= 50
