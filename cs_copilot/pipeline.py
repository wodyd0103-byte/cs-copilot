"""문의 1건을 분석하는 전체 파이프라인.

분류 → FAQ 검색 → 답변 초안 생성 → (LLM 실패 시) 오프라인 템플릿으로 자동 대체
"""
from dataclasses import dataclass, field

from . import llm, rules
from .classifier import TicketClassifier
from .config import GAME_NAME
from .retriever import FAQHit, FAQRetriever

EMPATHY = {
    "계정·보안": "계정 보안 문제로 많이 놀라고 걱정되셨을 것 같습니다.",
    "결제·환불": "결제 관련 문제로 불편을 드려 죄송합니다.",
    "버그·오류": "게임 이용 중 오류로 불편을 겪으셔서 죄송합니다.",
    "제재·신고": "제재·신고 관련 문의 주셔서 감사합니다.",
    "게임플레이·밸런스": "게임에 관심 갖고 의견 주셔서 감사합니다.",
    "기타": "문의 주셔서 감사합니다.",
}

# 상담사가 직접 확인해야 하는 유형 (개인정보·금전·제재 이의)
HUMAN_REVIEW_CATEGORIES = {"계정·보안", "결제·환불", "제재·신고"}


@dataclass
class AnalysisResult:
    text: str
    category: str
    category_confidence: float
    urgency: str
    urgency_source: str
    frustration: int
    frustration_level: str
    faqs: list[FAQHit]
    answer_draft: str
    needs_human: bool
    summary: str = ""
    reason: str = ""
    mode: str = "offline"  # "offline" 또는 "llm"
    warnings: list[str] = field(default_factory=list)


def offline_answer(category: str, urgency: str, faq: FAQHit, brand_name: str = GAME_NAME) -> str:
    lines = [f"안녕하세요, 고객님. {brand_name} 고객지원팀입니다.", EMPATHY.get(category, EMPATHY["기타"]), ""]
    if urgency == "높음":
        lines += ["말씀해 주신 내용은 담당자가 우선적으로 확인하겠습니다.", ""]
    lines += [faq.content, "", "추가로 궁금하신 점이 있으시면 언제든 문의해 주세요. 감사합니다."]
    return "\n".join(lines)


class CSCopilot:
    def __init__(self, classifier: TicketClassifier | None = None, retriever: FAQRetriever | None = None):
        self.classifier = classifier or TicketClassifier.from_default_data()
        self.retriever = retriever or FAQRetriever.from_default_data()

    def analyze(self, text: str, use_llm: bool = False, brand: dict | None = None) -> AnalysisResult:
        """brand(브랜드 정의)를 주면 그 브랜드의 FAQ만 찾고, 답변 인사말에 브랜드 이름을 쓴다."""
        text = text.strip()
        brand_name = brand["name"] if brand else GAME_NAME
        pred = self.classifier.predict(text)
        faqs = self.retriever.search(text, top_k=3, brand=brand["id"] if brand else None,
                                     category_probs=pred.category_probs)
        f_score = rules.frustration_score(text)

        result = AnalysisResult(
            text=text,
            category=pred.category,
            category_confidence=pred.category_confidence,
            urgency=pred.urgency,
            urgency_source=pred.urgency_source,
            frustration=f_score,
            frustration_level=rules.frustration_label(f_score),
            faqs=faqs,
            answer_draft=offline_answer(pred.category, pred.urgency, faqs[0], brand_name),
            needs_human=pred.category in HUMAN_REVIEW_CATEGORIES or pred.urgency == "높음",
        )

        if use_llm:
            try:
                out = llm.analyze_with_claude(text, faqs, brand_name)
                result.category = out["category"]
                # 규칙상 치명적 문의는 LLM 판단과 관계없이 '높음' 유지 (안전장치)
                result.urgency = "높음" if rules.is_critical(text) else out["urgency"]
                result.urgency_source = "llm"
                result.answer_draft = out["answer_draft"]
                result.needs_human = out["needs_human"] or result.urgency == "높음"
                result.summary = out["summary"]
                result.reason = out["reason"]
                result.mode = "llm"
            except llm.LLMUnavailable as e:
                result.warnings.append(f"LLM 모드 실패, 오프라인 모드로 대체: {e}")

        return result
