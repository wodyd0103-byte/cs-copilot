from cs_copilot import rules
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


def test_frustration_score():
    assert rules.frustration_score("안녕하세요 문의드립니다") == 0
    assert rules.frustration_score("억울하고 짜증나요 빨리 해결해주세요!!") >= 50
