"""현업 상담 경험을 반영한 규칙 기반 보정 로직.

모델이 놓치면 피해가 큰 문의(계정 도용, 금전 피해, 영구 제재)는
키워드 규칙으로 '높음' 긴급도를 강제해 우선 처리 대상에서 빠지지 않게 한다.
"""
import re

CRITICAL_PATTERNS = [
    r"해킹", r"도용", r"모르는\s*(해외\s*)?(IP|아이피|사람|기기)", r"제가\s*(접속|로그인)한\s*게\s*아닌",
    r"바꾼\s*적이\s*없", r"두\s*번\s*결제", r"중복\s*결제", r"돈만\s*(빠져|나갔)",
    r"몰래\s*결제", r"영구\s*정지", r"결제.*(안\s*들어|반영이?\s*안|적용이?\s*안)",
]

FRUSTRATION_WORDS = [
    "미치겠", "억울", "너무하", "짜증", "최악", "빨리", "불안", "걱정", "화나", "어이없",
    "언제까지", "계속", "아직", "ㅡㅡ", ";;",
]


def is_critical(text: str) -> bool:
    return any(re.search(p, text) for p in CRITICAL_PATTERNS)


def frustration_score(text: str) -> int:
    """0~100 사이의 고객 불만도 점수 (간단한 휴리스틱)."""
    hits = sum(text.count(w) for w in FRUSTRATION_WORDS)
    exclaim = text.count("!") + text.count("?!")
    score = min(100, hits * 25 + exclaim * 10)
    return score


def frustration_label(score: int) -> str:
    if score >= 50:
        return "높음"
    if score >= 25:
        return "보통"
    return "낮음"
