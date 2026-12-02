"""오프라인 모드 성능 평가.

1. 학습 데이터 교차검증: 학습에 쓴 문의로 평가하지 않도록 5-fold로 나눠 평가
2. 학습 데이터 양에 따른 정확도: 유형당 학습 건수를 늘려 가며 측정
3. 외부 평가셋: 학습 데이터와 출처가 다른 데이터(직접 작성, 공개 리뷰)로 평가
4. FAQ 검색: FAQ 질문형 질의(검색기만)와 고객 문의형 질의(분류 → 검색 전체 흐름), Hit@1, Hit@3, MRR

결과는 reports/eval_results.md 로 저장된다.
실행: python evaluate.py
"""
import json

import numpy as np
import pandas as pd

from cs_copilot import rules
from cs_copilot.classifier import TicketClassifier, build_text_model
from cs_copilot.config import (DATA_DIR, EVAL_DIR, EVAL_LOCAL_DIR, FAQ_PATH, REPORTS_DIR, RETRIEVAL_EVAL_PATH,
                               RETRIEVAL_TICKET_EVAL_PATH, STYLES)
from cs_copilot.retriever import FAQRetriever
from cs_copilot.textml import accuracy, cross_val_predict, macro_f1, per_class_scores, stratified_kfold
from cs_copilot.tickets import load_tickets, to_frame

LEARNING_CURVE_SIZES = (10, 20, 30, 40, 50)  # 유형당 학습 건수
LEARNING_CURVE_SEEDS = (0, 1, 2)


def format_report(y_true, y_pred) -> str:
    rows = ["| 유형 | Precision | Recall | F1 | 건수 |", "|---|---|---|---|---|"]
    for c, s in per_class_scores(y_true, y_pred).items():
        rows.append(f"| {c} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} | {s['support']} |")
    return "\n".join(rows)


def with_rule(texts, urgency_pred) -> np.ndarray:
    return np.array([("높음" if rules.is_critical(t) else p) for t, p in zip(texts, urgency_pred)])


def high_recall(y_true, y_pred) -> float:
    high = np.asarray(y_true) == "높음"
    return float(np.mean(np.asarray(y_pred)[high] == "높음")) if high.any() else float("nan")


def eval_cross_validation(df: pd.DataFrame) -> dict:
    out = {}
    cat_pred = cross_val_predict(build_text_model, df["text"], df["category"])
    out["category_acc"] = accuracy(df["category"], cat_pred)
    out["category_f1"] = macro_f1(df["category"], cat_pred)
    out["category_report"] = format_report(df["category"], cat_pred)

    correct = pd.Series(cat_pred == df["category"].to_numpy(), index=df.index)
    out["by_style"] = correct.groupby(df["style"]).agg(["mean", "size"]).reindex(STYLES).dropna()
    out["by_source"] = correct.groupby(df["source"]).agg(["mean", "size"])

    urg_pred = cross_val_predict(build_text_model, df["text"], df["urgency"])
    urg_rule = with_rule(df["text"], urg_pred)
    out["urgency_acc_model"] = accuracy(df["urgency"], urg_pred)
    out["urgency_acc_rule"] = accuracy(df["urgency"], urg_rule)
    out["high_recall_model"] = high_recall(df["urgency"], urg_pred)
    out["high_recall_rule"] = high_recall(df["urgency"], urg_rule)
    return out


def eval_learning_curve(df: pd.DataFrame) -> list[tuple[int, float, float]]:
    """같은 5-fold 테스트 데이터로, 학습에 쓰는 건수만 유형당 n건으로 줄여 가며 평가한다."""
    texts = df["text"].to_numpy(dtype=object)
    y = df["category"].to_numpy()
    rows = []
    for n in LEARNING_CURVE_SIZES:
        accs, f1s = [], []
        for seed in LEARNING_CURVE_SEEDS:
            rng = np.random.default_rng(seed)
            pred = np.empty(len(y), dtype=object)
            for train, test in stratified_kfold(y, k=5, seed=seed):
                sub = np.concatenate([
                    rng.choice(train[y[train] == c], size=min(n, int(np.sum(y[train] == c))), replace=False)
                    for c in sorted(set(y))
                ])
                pred[test] = build_text_model().fit(texts[sub], y[sub]).predict(texts[test])
            accs.append(accuracy(y, pred))
            f1s.append(macro_f1(y, pred))
        rows.append((n, float(np.mean(accs)), float(np.mean(f1s))))
    return rows


def eval_external(df: pd.DataFrame) -> list[dict]:
    files = sorted(EVAL_DIR.glob("*.csv")) + sorted(EVAL_LOCAL_DIR.glob("*.csv"))
    sets = [(f, pd.read_csv(f, dtype=str)) for f in files]
    sets = [(f, d) for f, d in sets if len(d)]
    if not sets:
        return []
    cat_model = build_text_model().fit(df["text"], df["category"])
    urg_model = build_text_model().fit(df["text"], df["urgency"])
    results = []
    for f, d in sets:
        cat_pred = cat_model.predict(d["text"])
        urg_pred = with_rule(d["text"], urg_model.predict(d["text"]))
        results.append({
            "name": str(f.relative_to(DATA_DIR)),
            "n": len(d),
            "acc": accuracy(d["category"], cat_pred),
            "f1": macro_f1(d["category"], cat_pred),
            "high_recall": high_recall(d["urgency"], urg_pred),
        })
    return results


def rank_metrics(ranks: list[int]) -> dict:
    n = len(ranks)
    return {"n": n, "hit1": sum(r == 1 for r in ranks) / n, "hit3": sum(r <= 3 for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks) / n}


def rank_of(retriever: FAQRetriever, case: dict, category_probs: dict | None = None) -> int:
    hits = retriever.search(case["query"], top_k=len(retriever.faqs), brand=case.get("brand"),
                            category_probs=category_probs)
    return [h.id for h in hits].index(case["expected"]) + 1


def eval_retrieval() -> dict:
    """FAQ 질문형 질의: 짧고 FAQ 제목과 비슷한 질문. 검색기만 평가한다."""
    retriever = FAQRetriever.from_default_data()
    with open(RETRIEVAL_EVAL_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    return rank_metrics([rank_of(retriever, c) for c in cases])


def eval_ticket_retrieval(df: pd.DataFrame) -> list[dict]:
    """고객 문의형 질의: 실제 문의 말투의 문장으로 분류 → 검색 전체 흐름을 평가하고 개선 방법별로 비교한다.

    질의는 학습 데이터에 없는 새 문장이다. 분류기는 학습 데이터 전체로 학습한다.
    """
    with open(RETRIEVAL_TICKET_EVAL_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    with open(FAQ_PATH, encoding="utf-8") as f:
        faqs = json.load(f)
    clf = TicketClassifier().fit(df)
    preds = [clf.predict(c["query"]) for c in cases]
    retrievers = {"FAQ만": FAQRetriever(faqs), "FAQ + 고객 문의": FAQRetriever(faqs, extra_corpus=df["text"].tolist())}
    settings = [  # (이름, IDF 계산 문서, 분류 결과 반영 방식)
        ("이전 방식", "FAQ만", "fixed"),
        ("IDF에 고객 문의 추가 (채택 안 함)", "FAQ + 고객 문의", "fixed"),
        ("분류 확률 반영 (채택)", "FAQ만", "probs"),
        ("둘 다 (채택 안 함)", "FAQ + 고객 문의", "probs"),
    ]
    rows = []
    for name, corpus, mode in settings:
        ranks = []
        for case, pred in zip(cases, preds):
            # 이전 방식: 1순위 유형 FAQ에만 1.15배 / 새 방식: 유형별 확률만큼 가중
            probs = {pred.category: 0.15} if mode == "fixed" else pred.category_probs
            ranks.append(rank_of(retrievers[corpus], case, probs))
        rows.append({"name": name, "idf": corpus,
                     "category": "1순위 유형에 1.15배" if mode == "fixed" else "유형 확률만큼 가중",
                     **rank_metrics(ranks)})
    return rows


def pct(x: float) -> str:
    return "-" if np.isnan(x) else f"{x:.1%}"


def main():
    df = to_frame(load_tickets())
    cv = eval_cross_validation(df)
    curve = eval_learning_curve(df)
    ext = eval_external(df)
    ret = eval_retrieval()
    ticket_ret = eval_ticket_retrieval(df)

    style_rows = "\n".join(f"| {s} | {r['mean']:.1%} | {int(r['size'])} |" for s, r in cv["by_style"].iterrows())
    source_rows = "\n".join(f"| {s} | {r['mean']:.1%} | {int(r['size'])} |" for s, r in cv["by_source"].iterrows())
    curve_rows = "\n".join(f"| {n}건 | {a:.1%} | {f:.3f} |" for n, a, f in curve)
    if ext:
        ext_rows = "\n".join(
            f"| {r['name']} | {r['n']} | {r['acc']:.1%} | {r['f1']:.3f} | {pct(r['high_recall'])} |" for r in ext)
        ext_md = ("| 평가셋 | 건수 | 유형 Accuracy | Macro F1 | 긴급 재현율 |\n|---|---|---|---|---|\n" + ext_rows +
                  f"\n\n교차검증 Accuracy({cv['category_acc']:.1%})와의 차이가 '합성 → 실제' 격차입니다.")
    else:
        ext_md = "아직 없습니다. `data/eval/README.md`를 보고 평가셋을 추가한 뒤 다시 실행하세요."
    ticket_ret_rows = "\n".join(
        f"| {r['name']} | {r['idf']} | {r['category']} | {r['hit1']:.1%} | {r['hit3']:.1%} | {r['mrr']:.3f} |"
        for r in ticket_ret)

    md = f"""# 오프라인 모드 평가 결과

학습 데이터: {len(df)}건 (6개 유형, 출처 {df['source'].nunique()}종),
FAQ 검색 평가 질의: FAQ 질문형 {ret['n']}건 + 고객 문의형 {ticket_ret[0]['n']}건

## 1. 문의 유형 분류 (학습 데이터 5-fold 교차검증)
| 지표 | 값 |
|---|---|
| Accuracy | {cv['category_acc']:.1%} |
| Macro F1 | {cv['category_f1']:.3f} |

{cv['category_report']}

**말투별 정확도**
| 말투 | Accuracy | 건수 |
|---|---|---|
{style_rows}

**출처별 정확도**
| 출처 | Accuracy | 건수 |
|---|---|---|
{source_rows}

## 2. 긴급도 분류 (5-fold 교차검증)
| 지표 | 모델만 | 모델 + 규칙 보정 |
|---|---|---|
| Accuracy | {cv['urgency_acc_model']:.1%} | {cv['urgency_acc_rule']:.1%} |
| '높음' 재현율 (긴급 문의를 놓치지 않은 비율) | {cv['high_recall_model']:.1%} | {cv['high_recall_rule']:.1%} |

## 3. 학습 데이터 양에 따른 유형 분류 정확도
같은 테스트 데이터로, 학습 건수만 바꿔 측정했습니다 (시드 {len(LEARNING_CURVE_SEEDS)}개 평균).

| 유형당 학습 건수 | Accuracy | Macro F1 |
|---|---|---|
{curve_rows}

## 4. 외부 평가셋 (학습 데이터와 출처가 다른 데이터)
{ext_md}

## 5. FAQ 검색

**FAQ 질문형 질의** (짧고 FAQ 제목과 비슷한 질문, 검색기만 평가)
| 지표 | 값 |
|---|---|
| Hit@1 | {ret['hit1']:.1%} |
| Hit@3 | {ret['hit3']:.1%} |
| MRR | {ret['mrr']:.3f} |

**고객 문의형 질의** (실제 문의 말투, 분류 → 검색 전체 흐름) — 개선 방법별 비교
| 방법 | IDF 계산 문서 | 분류 결과 반영 | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|---|
{ticket_ret_rows}
"""
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "eval_results.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
