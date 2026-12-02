"""학습 데이터 빌드: 원본 병합 → 검증 → 중복 검사 → 평가셋 누수 검사 → 티켓 형식으로 변환 → data/train/tickets.jsonl.

티켓 형식: 고유 번호, 브랜드, 양식, 양식 입력값, 태그, 메타데이터, 정답 라벨 (data/SCHEMA.md 참고).
이미 번호가 있는 문의는 다시 빌드해도 같은 번호를 유지한다.

데이터를 고치거나 추가한 뒤에는 항상 이 스크립트를 다시 실행한다.
실행: python build_dataset.py
"""
import sys

import numpy as np
import pandas as pd

from cs_copilot.config import (CATEGORIES, DATA_DIR, EVAL_DIR, EVAL_LOCAL_DIR, STYLES, TRAIN_PATH,
                               TRAIN_SOURCES, URGENCIES)
from cs_copilot.textml import TfidfVectorizer
from cs_copilot.tickets import (assign_ticket_ids, existing_ids, load_brands, load_forms, make_ticket,
                                save_tickets, to_frame)

NEAR_DUP_THRESHOLD = 0.8  # 문자 n-gram 코사인 유사도가 이 이상이면 거의 같은 문장으로 본다
COLUMNS = ["id", "date", "text", "category", "urgency", "style", "source"]


def normalize(text: str) -> str:
    """띄어쓰기·문장부호를 지운 비교용 문자열."""
    return "".join(ch for ch in str(text) if ch.isalnum())


def load_train_sources() -> pd.DataFrame:
    frames = []
    for name, path in TRAIN_SOURCES.items():
        df = pd.read_csv(path, dtype=str)
        if "style" not in df.columns:
            df["style"] = "기본"
        df["source"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def load_eval_sets() -> dict[str, pd.DataFrame]:
    files = sorted(EVAL_DIR.glob("*.csv")) + sorted(EVAL_LOCAL_DIR.glob("*.csv"))
    sets = {}
    for f in files:
        df = pd.read_csv(f, dtype=str)
        if len(df):
            sets[str(f.relative_to(DATA_DIR))] = df
    return sets


def validate(df: pd.DataFrame, required: list[str]) -> list[str]:
    errors = []
    for col in required:
        if col not in df.columns:
            return [f"'{col}' 열이 없습니다."]
        empty = df[col].isna() | (df[col].astype(str).str.strip() == "")
        errors += [f"{df.at[i, 'id']}: '{col}' 값이 비어 있습니다." for i in df.index[empty]]
    checks = [("category", CATEGORIES), ("urgency", URGENCIES), ("style", STYLES)]
    for col, allowed in checks:
        if col in required:
            bad = ~df[col].isin(allowed)
            errors += [f"{df.at[i, 'id']}: 알 수 없는 {col} '{df.at[i, col]}'" for i in df.index[bad]]
    if "date" in required:
        dates = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
        errors += [f"{df.at[i, 'id']}: 날짜 형식 오류 '{df.at[i, 'date']}'" for i in df.index[dates.isna()]]
    dup_ids = df["id"][df["id"].duplicated()].unique()
    errors += [f"id 중복: {i}" for i in dup_ids]
    norm = df["text"].map(normalize)
    for _, group in df[norm.duplicated(keep=False)].groupby(norm):
        errors.append(f"같은 문장 중복: {', '.join(group['id'])}")
    return errors


def similarity_pairs(texts_a: list[str], texts_b: list[str] | None = None,
                     threshold: float = NEAR_DUP_THRESHOLD) -> list[tuple[int, int, float]]:
    """거의 같은 문장 쌍을 찾는다. texts_b가 없으면 texts_a 안에서 찾는다."""
    vec = TfidfVectorizer(ngram_range=(2, 4))
    X = vec.fit_transform(texts_a + (texts_b or []))
    A = X[:len(texts_a)]
    if texts_b is None:
        S = A @ A.T
        ii, jj = np.triu_indices(len(texts_a), k=1)
        keep = S[ii, jj] >= threshold
        return [(int(i), int(j), float(S[i, j])) for i, j in zip(ii[keep], jj[keep])]
    S = A @ X[len(texts_a):].T
    ii, jj = np.where(S >= threshold)
    return [(int(i), int(j), float(S[i, j])) for i, j in zip(ii, jj)]


def main() -> int:
    train = load_train_sources()
    errors = validate(train, ["id", "date", "text", "category", "urgency", "style"])

    eval_sets = load_eval_sets()
    for name, df in eval_sets.items():
        errors += [f"[{name}] {e}" for e in validate(df, ["id", "text", "category", "urgency"])]

    if errors:
        print("❌ 데이터 오류가 있어 빌드를 중단합니다.")
        for e in errors:
            print("  -", e)
        return 1

    texts = train["text"].tolist()
    warnings = 0
    for i, j, s in similarity_pairs(texts):
        warnings += 1
        print(f"⚠️ 비슷한 문장 ({s:.2f}): {train.at[i, 'id']} '{texts[i]}' / {train.at[j, 'id']} '{texts[j]}'")

    # 평가 문장이 학습 데이터와 거의 같으면 점수가 부풀려진다 (데이터 누수)
    for name, df in eval_sets.items():
        for i, j, s in similarity_pairs(texts, df["text"].tolist()):
            warnings += 1
            print(f"🚨 평가셋 누수 의심 [{name}] ({s:.2f}): {df.at[j, 'id']} '{df.at[j, 'text']}' ≈ 학습 {train.at[i, 'id']}")

    # 티켓 형식으로 변환: 이전 빌드의 번호는 그대로 두고, 새 문의에만 새 번호를 준다
    brands, forms = load_brands(), load_forms()
    previous = existing_ids(TRAIN_PATH)
    tickets = assign_ticket_ids([make_ticket(row, brands, forms) for row in train.to_dict("records")], previous)
    save_tickets(tickets, TRAIN_PATH)
    df = to_frame(tickets)

    new_count = sum(t["dataset"]["source_id"] not in previous for t in tickets)
    print(f"\n✅ {TRAIN_PATH.relative_to(DATA_DIR.parent)} 생성: {len(df)}건, "
          f"티켓 번호 #{df['ticket_id'].min()}~#{df['ticket_id'].max()} (새 번호 {new_count}건), 경고 {warnings}건\n")
    print("[출처별]")
    print(df["source"].value_counts().to_string(), "\n")
    print("[유형 × 긴급도]")
    print(pd.crosstab(df["category"], df["urgency"], margins=True, margins_name="합계")
          [URGENCIES + ["합계"]].to_string(), "\n")
    print("[말투]")
    print(df["style"].value_counts().reindex(STYLES).fillna(0).astype(int).to_string(), "\n")
    print("[브랜드]")
    print(df["brand_name"].value_counts().to_string(), "\n")
    print("[접수 채널]")
    print(df["channel"].value_counts().to_string(), "\n")
    print("[양식]")
    print(df["form_name"].value_counts().to_string(), "\n")
    specific = df[df["form"].map(lambda f: bool(forms[f]["categories"]))]
    matched = specific.apply(lambda r: r["category"] in forms[r["form"]]["categories"], axis=1).mean()
    print(f"[양식-유형 일치율] 전용 양식으로 접수된 {len(specific)}건 중 {matched:.0%}가 맞는 양식\n")
    print("[자주 붙은 태그]")
    print(pd.Series([tag for tags in df["tags"] for tag in tags]).value_counts().head(15).to_string(), "\n")
    print("[평가셋]")
    if eval_sets:
        for name, df in eval_sets.items():
            print(f"  {name}: {len(df)}건")
    else:
        print("  아직 없음 (data/eval/README.md 참고)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
