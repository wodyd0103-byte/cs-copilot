"""Claude API를 이용한 LLM 모드 (RAG의 Generation 단계).

검색된 FAQ만 근거로 답변 초안을 만들고, 결과를 JSON 스키마로 강제해
화면·통계에 바로 쓸 수 있게 한다. API 키가 없으면 pipeline이 오프라인 모드로 동작한다.
"""
import json
import os

from .config import CATEGORIES, CLAUDE_MODEL, GAME_NAME, URGENCIES

def build_system_prompt(brand_name: str = GAME_NAME) -> str:
    """브랜드마다 고객지원팀 이름이 다르므로 브랜드 이름을 넣어 만든다."""
    return f"""당신은 온라인 게임 '{brand_name}' 고객지원팀의 상담 보조 AI입니다.
상담사가 고객 문의에 빠르고 정확하게 답할 수 있도록 다음을 수행합니다.

1. 문의 유형과 긴급도를 판단합니다. 계정 도용, 금전 피해, 영구 제재처럼 고객 피해가 크거나
   시간이 지나면 피해가 커지는 문의는 긴급도를 '높음'으로 둡니다.
2. 제공된 [참고 FAQ]에 있는 정책만 근거로 정중한 한국어 답변 초안을 작성합니다.
   FAQ에 없는 보상 약속, 처리 기한, 정책은 만들어 내지 않습니다.
3. FAQ로 해결할 수 없거나 개인정보 확인·수동 조치가 필요하면 needs_human을 true로 둡니다.

답변 초안은 '안녕하세요, 고객님. {brand_name} 고객지원팀입니다.'로 시작하고,
고객의 불편에 먼저 공감한 뒤 해결 방법을 단계별로 안내하세요."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": CATEGORIES},
        "urgency": {"type": "string", "enum": URGENCIES},
        "summary": {"type": "string", "description": "상담사용 한 줄 요약"},
        "answer_draft": {"type": "string"},
        "used_faq_ids": {"type": "array", "items": {"type": "string"}},
        "needs_human": {"type": "boolean"},
        "reason": {"type": "string", "description": "분류·긴급도 판단 근거"},
    },
    "required": ["category", "urgency", "summary", "answer_draft", "used_faq_ids", "needs_human", "reason"],
    "additionalProperties": False,
}


class LLMUnavailable(Exception):
    """LLM 모드를 사용할 수 없을 때 (키 없음, API 오류, 거절 등)."""


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def analyze_with_claude(ticket: str, faqs: list, brand_name: str = GAME_NAME) -> dict:
    try:
        import anthropic
    except ImportError as e:
        raise LLMUnavailable("anthropic 패키지가 설치되어 있지 않습니다.") from e

    if not has_credentials():
        raise LLMUnavailable("ANTHROPIC_API_KEY가 설정되어 있지 않습니다.")

    context = "\n\n".join(f"[{f.id}] ({f.category}) {f.title}\n{f.content}" for f in faqs)
    user_msg = f"[참고 FAQ]\n{context}\n\n[고객 문의]\n{ticket}"

    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4000,
            system=build_system_prompt(brand_name),
            messages=[{"role": "user", "content": user_msg}],
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
            },
            # 안전 분류기가 요청을 거절하면 서버에서 다른 모델로 자동 재시도
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise LLMUnavailable("API 키가 올바르지 않습니다.") from e
    except anthropic.RateLimitError as e:
        raise LLMUnavailable("요청 한도를 초과했습니다. 잠시 후 다시 시도하세요.") from e
    except anthropic.APIStatusError as e:
        raise LLMUnavailable(f"API 오류 ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMUnavailable("네트워크 연결에 실패했습니다.") from e

    if response.stop_reason == "refusal":
        raise LLMUnavailable("모델이 요청 처리를 거절했습니다.")
    if response.stop_reason == "max_tokens":
        raise LLMUnavailable("응답이 길이 제한으로 잘렸습니다.")

    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMUnavailable("모델 응답을 JSON으로 해석하지 못했습니다.") from e
