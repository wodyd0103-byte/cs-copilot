"""티켓 데이터 모델: 고유 번호, 브랜드, 양식, 양식 입력값, 태그, 메타데이터.

실제 고객센터 티켓 시스템처럼 문의 한 건을 아래 구역으로 나눠 다룬다 (자세한 설명: data/SCHEMA.md).

- ticket_id    고유 번호. 한 번 부여하면 바뀌지 않는다.
- brand, form  어느 브랜드에서 어떤 양식으로 접수됐는지 (data/brands.json, data/forms.json)
- description  문의 내용
- fields       고객이 양식에 입력한 값
- metadata     시스템이 자동으로 수집한 정보
- tags         접수 시점에 규칙으로 자동으로 붙는 태그
- label        정답 라벨 (학습·평가용)
- dataset      데이터셋 관리용 정보 (출처, 원본 번호, 말투)

학습 데이터의 브랜드·양식·입력값·메타데이터는 합성이다. 문의 내용의 단서(예: "앱스토어")와
정답 유형을 참고해 현실적인 분포로 만들었기 때문에, 이것을 모델 입력으로 쓰면 정답이 새어 들어간다.
그래서 분류 모델은 문의 내용(description)만 사용한다.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import BRANDS_PATH, FORMS_PATH, TRAIN_PATH

KST = timezone(timedelta(hours=9))
FIRST_TICKET_ID = 100001

# 가상의 운영 일정: 클라이언트 버전 출시일과 기간 태그
RELEASES = [(date(2026, 8, 20), "3.1.4"), (date(2026, 10, 15), "3.2.0"), (date(2026, 10, 22), "3.2.1")]
PERIOD_TAGS = [
    ("patch_3_2_week", date(2026, 10, 15), date(2026, 10, 21)),  # 3.2 패치 첫 주
    ("event_nov_sale", date(2026, 11, 11), date(2026, 11, 13)),  # 11월 할인 이벤트
]

CHANNEL_TAGS = {"웹 양식": "ch_web", "인게임 문의": "ch_ingame", "앱 내 문의": "ch_app", "이메일": "ch_email"}
IN_PRODUCT_CHANNELS = {"인게임 문의", "앱 내 문의"}
CATEGORY_SLUGS = {"계정·보안": "account", "결제·환불": "payment", "버그·오류": "bug",
                  "제재·신고": "sanction", "게임플레이·밸런스": "gameplay", "기타": "etc"}
VIP_TIERS = {"일반": 0.70, "실버": 0.15, "골드": 0.10, "플래티넘": 0.05}
METADATA_KEYS = ("created_at", "channel", "os", "client_version", "locale", "account_id",
                 "account_age_days", "vip_tier", "paid_user", "prior_tickets_30d", "attachments")
METADATA_LABELS = {
    "created_at": "접수 시각", "channel": "접수 채널", "os": "OS", "client_version": "클라이언트 버전",
    "locale": "언어·지역", "account_id": "계정 ID (가명)", "account_age_days": "가입 후 일수",
    "vip_tier": "VIP 등급", "paid_user": "결제 이력", "prior_tickets_30d": "최근 30일 문의 수",
    "attachments": "첨부 파일 수",
}

# 고객의 양식 선택: 맞는 전용 양식 65%, 일반 문의 25%, 다른 전용 양식(잘못 고름) 10%
FORM_MATCH_RATE = 0.65
FORM_GENERAL_RATE = 0.25

# 문의 내용에서 찾는 단서
CANNOT_ENTER_GAME = ["로그인이 안", "로그인 안", "로그인이안", "로그인도 안", "로그인이 막", "로그인하려", "못 들어",
                     "접속이 안", "기억이 안", "기억 안", "휴면", "분실", "막혀", "실행하자마자", "설치가 안",
                     "아무 반응이 없", "잠김", "정지"]
REPEAT_CONTACT = ["또 ", "아직", "벌써", "일째", "주째", "번째", "다섯 번", "열 번", "답이 없", "지난번", "감감무소식"]
ATTACHMENT = ["첨부", "캡처", "영상", "리플레이", "스크린샷"]
NEW_USER = ["초보", "튜토리얼", "신규", "처음"]
PAID = ["결제", "결재", "샀", "충전", "구매", "환불", "패스", "패키지", "젬"]
# 시간대별 접수 비중 (0~23시): 저녁에 몰린다
HOUR_WEIGHTS = [2, 1, 1, 1, 1, 1, 2, 3, 4, 5, 5, 6, 7, 7, 6, 6, 6, 7, 8, 10, 11, 11, 9, 5]


# ---------------------------------------------------------------- 브랜드·양식 정의
@lru_cache
def load_brands() -> dict[str, dict]:
    with open(BRANDS_PATH, encoding="utf-8") as f:
        return {b["id"]: b for b in json.load(f)}


@lru_cache
def load_forms() -> dict[str, dict]:
    with open(FORMS_PATH, encoding="utf-8") as f:
        return {form["id"]: form for form in json.load(f)}


# ---------------------------------------------------------------- 공통 도구
def _has(text: str, cues) -> bool:
    lowered = text.lower()
    return any(c.lower() in lowered for c in cues)


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def client_version(day: date) -> str:
    version = RELEASES[0][1]
    for released, v in RELEASES:
        if day >= released:
            version = v
    return version


def pseudonymous_account_id(source_id: str) -> str:
    """실제 계정 정보 대신 쓰는 가명 ID (원본 번호의 해시)."""
    return "acc_" + hashlib.sha256(f"cs-copilot:{source_id}".encode()).hexdigest()[:10]


# ---------------------------------------------------------------- 합성 규칙
def pick_brand(text: str, rng: random.Random, brands: dict) -> dict:
    matched = [b for b in brands.values() if _has(text, b.get("cues", []))]
    pool = matched or list(brands.values())
    return rng.choices(pool, weights=[b["share"] for b in pool])[0]


def pick_os(text: str, rng: random.Random, brand: dict) -> str:
    for os_name, cues in brand.get("os_cues", {}).items():
        if _has(text, cues):
            return os_name
    return _weighted(rng, brand["os"])


def pick_channel(text: str, rng: random.Random, brand: dict) -> str:
    channel = _weighted(rng, brand["channels"])
    # 게임에 접속할 수 없는 문의는 게임·앱 안의 문의하기로 보낼 수 없다
    if channel in IN_PRODUCT_CHANNELS and _has(text, CANNOT_ENTER_GAME):
        channel = "웹 양식"
    return channel


def matching_form(category: str, text: str, forms: dict) -> str:
    """정답 유형에 맞는 전용 양식. 같은 유형에 양식이 여럿이면 문의 내용의 단서로 고른다."""
    candidates = [f for f in forms.values() if category in f.get("categories", [])]
    for f in candidates:
        if _has(text, f.get("cues", [])):
            return f["id"]
    return candidates[0]["id"] if candidates else "general"


def pick_form(category: str, text: str, channel: str, rng: random.Random, forms: dict) -> str:
    if channel == "이메일":
        return "general"  # 이메일은 양식 없이 접수된다
    target = matching_form(category, text, forms)
    r = rng.random()
    if r < FORM_MATCH_RATE:
        return target
    if r < FORM_MATCH_RATE + FORM_GENERAL_RATE:
        return "general"
    return rng.choice([f for f in forms if f not in ("general", target)])


def _pick_option(options: list[dict], text: str, rng: random.Random, os_name: str) -> str:
    for opt in options:
        if _has(text, opt.get("cues", [])):
            return opt["value"]
    allowed = [o for o in options if os_name in o.get("os", [os_name])] or options
    return rng.choices(allowed, weights=[o.get("weight", 1.0) for o in allowed])[0]["value"]


def fill_fields(form: dict, text: str, rng: random.Random, os_name: str, created: datetime) -> dict:
    """고객이 양식에 입력했을 값. 문의 내용에 단서가 있으면 따르고, 없으면 정해진 비율로 고른다."""
    values = {}
    for field in form.get("fields", []):
        if field["type"] == "choice":
            values[field["key"]] = _pick_option(field["options"], text, rng, os_name)
        elif field["type"] == "order_id" and rng.random() < field.get("fill_rate", 1.0):
            values[field["key"]] = f"ORD-{created:%y%m%d}-{rng.randrange(100000, 1000000)}"
    return values


def make_created_at(day: str, rng: random.Random) -> datetime:
    hour = rng.choices(range(24), weights=HOUR_WEIGHTS)[0]
    return datetime.fromisoformat(day).replace(hour=hour, minute=rng.randrange(60),
                                               second=rng.randrange(60), tzinfo=KST)


def make_metadata(source_id: str, text: str, created: datetime, channel: str, os_name: str,
                  rng: random.Random) -> dict:
    vip = _weighted(rng, VIP_TIERS)
    if _has(text, NEW_USER):
        age = rng.randint(1, 30)
    else:
        age = min(3000, max(1, int(rng.lognormvariate(5.5, 1.0))))  # 중앙값 약 8개월
    prior = rng.randint(1, 4) if _has(text, REPEAT_CONTACT) else int(rng.random() < 0.15)
    paid = vip != "일반" or _has(text, PAID) or rng.random() < 0.2
    attachments = rng.randint(1, 2) if _has(text, ATTACHMENT) else 0
    return {
        "created_at": created.isoformat(),
        "channel": channel,
        "os": os_name,
        "client_version": client_version(created.date()),
        "locale": "ko-KR",
        "account_id": pseudonymous_account_id(source_id),
        "account_age_days": age,
        "vip_tier": vip,
        "paid_user": paid,
        "prior_tickets_30d": prior,
        "attachments": attachments,
    }


# ---------------------------------------------------------------- 태그
def system_tags(brand_id: str, form_id: str, metadata: dict) -> list[str]:
    """접수 시점에 규칙(트리거)으로 자동으로 붙는 태그. 정답 라벨은 쓰지 않는다."""
    created = datetime.fromisoformat(metadata["created_at"]).date()
    major_minor = "_".join(metadata["client_version"].split(".")[:2])
    tags = [f"brand_{brand_id}", CHANNEL_TAGS.get(metadata["channel"], "ch_other"), f"form_{form_id}",
            f"os_{metadata['os'].lower()}", f"ver_{major_minor}"]
    tags += [tag for tag, start, end in PERIOD_TAGS if start <= created <= end]
    if metadata.get("vip_tier") in ("골드", "플래티넘"):
        tags.append("vip")
    if metadata.get("account_age_days") is not None and metadata["account_age_days"] <= 30:
        tags.append("new_user")
    if (metadata.get("prior_tickets_30d") or 0) >= 1:
        tags.append("repeat_contact")
    if (metadata.get("attachments") or 0) >= 1:
        tags.append("has_attachment")
    return tags


def ai_tags(category: str, urgency: str, needs_human: bool, frustration_level: str, form: dict) -> list[str]:
    """AI 분석 결과로 붙이는 태그. 앱에서만 만들고 학습 데이터에는 저장하지 않는다."""
    tags = [f"ai_cat_{CATEGORY_SLUGS.get(category, 'etc')}"]
    if urgency == "높음":
        tags.append("ai_urgent")
    if needs_human:
        tags.append("ai_needs_human")
    if frustration_level == "높음":
        tags.append("ai_frustrated")
    if form.get("categories") and category not in form["categories"]:
        tags.append("ai_form_mismatch")  # 고객이 고른 전용 양식과 AI 판단 유형이 다름 → 재배정 후보
    return tags


# ---------------------------------------------------------------- 티켓 만들기
def make_ticket(row: dict, brands: dict, forms: dict) -> dict:
    """원본 데이터 한 행(id, date, text, category, urgency, style, source)을 티켓으로 만든다.

    같은 행이면 항상 같은 티켓이 나온다 (원본 번호로 난수 시드를 고정). ticket_id는 assign_ticket_ids에서 붙인다.
    """
    rng = random.Random(f"cs-copilot:{row['id']}")
    text = row["text"]
    brand = pick_brand(text, rng, brands)
    os_name = pick_os(text, rng, brand)
    channel = pick_channel(text, rng, brand)
    created = make_created_at(row["date"], rng)
    form_id = pick_form(row["category"], text, channel, rng, forms)
    fields = fill_fields(forms[form_id], text, rng, os_name, created)
    metadata = make_metadata(row["id"], text, created, channel, os_name, rng)
    return {
        "ticket_id": None,
        "brand": brand["id"],
        "form": form_id,
        "description": text,
        "fields": fields,
        "tags": system_tags(brand["id"], form_id, metadata),
        "metadata": metadata,
        "label": {"category": row["category"], "urgency": row["urgency"]},
        "dataset": {"source": row["source"], "source_id": row["id"], "style": row["style"]},
    }


def assign_ticket_ids(tickets: list[dict], previous: dict[str, int]) -> list[dict]:
    """이미 번호가 있는 문의는 그 번호를 유지하고, 새 문의에는 접수 순서대로 다음 번호를 준다.

    지운 문의의 번호는 다시 쓰지 않는다 (실제 티켓 시스템과 같은 방식).
    """
    next_id = max([FIRST_TICKET_ID - 1, *previous.values()]) + 1
    for t in sorted(tickets, key=lambda t: (t["metadata"]["created_at"], t["dataset"]["source_id"])):
        source_id = t["dataset"]["source_id"]
        if source_id in previous:
            t["ticket_id"] = previous[source_id]
        else:
            t["ticket_id"] = next_id
            next_id += 1
    return sorted(tickets, key=lambda t: t["ticket_id"])


def new_ticket(text: str, brand_id: str, form_id: str, channel: str, os_name: str, fields: dict,
               ticket_id: int, now: datetime | None = None) -> dict:
    """앱에서 새로 접수하는 문의. 계정 정보는 알 수 없으므로 비워 둔다."""
    created = (now or datetime.now(KST)).replace(microsecond=0)
    metadata = {key: None for key in METADATA_KEYS}
    metadata.update({"created_at": created.isoformat(), "channel": channel, "os": os_name,
                     "client_version": client_version(created.date()), "locale": "ko-KR", "attachments": 0})
    return {"ticket_id": ticket_id, "brand": brand_id, "form": form_id, "description": text.strip(),
            "fields": fields, "tags": system_tags(brand_id, form_id, metadata), "metadata": metadata}


# ---------------------------------------------------------------- 저장·불러오기
def load_tickets(path: Path = TRAIN_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_tickets(tickets: list[dict], path: Path = TRAIN_PATH) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for t in tickets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")


def existing_ids(path: Path = TRAIN_PATH) -> dict[str, int]:
    """이전에 만든 티켓 파일에서 원본 번호 → 티켓 번호 대응표를 읽는다."""
    if not Path(path).exists():
        return {}
    return {t["dataset"]["source_id"]: t["ticket_id"] for t in load_tickets(path)}


def to_frame(tickets: list[dict]) -> pd.DataFrame:
    """분석용으로 평평하게 편 표. 메타데이터 항목은 그대로 열이 된다."""
    brands, forms = load_brands(), load_forms()
    rows = []
    for t in tickets:
        label, dataset = t.get("label", {}), t.get("dataset", {})
        rows.append({
            "ticket_id": t["ticket_id"],
            "brand": t["brand"],
            "brand_name": brands.get(t["brand"], {}).get("name", t["brand"]),
            "form": t["form"],
            "form_name": forms.get(t["form"], {}).get("name", t["form"]),
            "text": t["description"],
            "fields": t["fields"],
            "tags": t["tags"],
            "date": t["metadata"]["created_at"][:10],
            **t["metadata"],
            "category": label.get("category"),
            "urgency": label.get("urgency"),
            "style": dataset.get("style"),
            "source": dataset.get("source"),
            "source_id": dataset.get("source_id"),
        })
    return pd.DataFrame(rows)
