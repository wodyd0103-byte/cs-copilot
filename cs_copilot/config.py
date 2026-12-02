"""프로젝트 공통 설정."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FAQ_PATH = DATA_DIR / "faq.json"
BRANDS_PATH = DATA_DIR / "brands.json"  # 브랜드 정의
FORMS_PATH = DATA_DIR / "forms.json"    # 문의 양식과 양식별 입력 항목
RETRIEVAL_EVAL_PATH = DATA_DIR / "retrieval_eval.json"                  # FAQ 질문형 질의 (짧고 FAQ 제목과 비슷)
RETRIEVAL_TICKET_EVAL_PATH = DATA_DIR / "retrieval_eval_tickets.json"   # 고객 문의형 질의 (실제 문의 말투)
REPORTS_DIR = ROOT / "reports"

# 학습 데이터: build_dataset.py가 원본 파일들을 검증·병합하고 티켓 형식으로 만들어 TRAIN_PATH에 저장한다.
TRAIN_DIR = DATA_DIR / "train"
TRAIN_SOURCES = {
    "seed_v1": TRAIN_DIR / "seed_v1.csv",            # 초기 데이터 84건 (AI 생성)
    "synthetic_v2": TRAIN_DIR / "synthetic_v2.csv",  # 말투·시나리오를 지정해 만든 합성 데이터 (AI 생성)
}
TRAIN_PATH = TRAIN_DIR / "tickets.jsonl"  # 티켓 한 건이 한 줄 (JSON Lines)

# 평가 데이터: 학습 데이터와 출처가 다른 데이터만 둔다. local/ 아래는 공개하지 않는다.
EVAL_DIR = DATA_DIR / "eval"
EVAL_LOCAL_DIR = EVAL_DIR / "local"

GAME_NAME = "스타폴 아레나"  # 포트폴리오용 가상 게임 (실존 게임·회사 데이터 미사용)

CATEGORIES = ["계정·보안", "결제·환불", "버그·오류", "제재·신고", "게임플레이·밸런스", "기타"]
URGENCIES = ["높음", "보통", "낮음"]
STYLES = ["기본", "정중", "구어체", "불만", "짧음", "오타·붙여쓰기", "장문"]

# LLM 모드에서 사용할 Claude 모델
CLAUDE_MODEL = "claude-opus-5-5"
