"""문의 유형·긴급도 분류기 (오프라인 모드, API 키 불필요).

한국어는 띄어쓰기·조사 변형이 많아서 형태소 분석기 없이도 잘 동작하도록
문자 단위 n-gram TF-IDF + 로지스틱 회귀를 사용한다.
"""
from dataclasses import dataclass, field

import pandas as pd

from . import rules
from .textml import TextClassifier
from .tickets import load_tickets, to_frame


def build_text_model() -> TextClassifier:
    return TextClassifier(ngram_range=(1, 3), C=10.0)


@dataclass
class Prediction:
    category: str
    category_confidence: float
    urgency: str
    urgency_source: str  # "model" 또는 "rule"
    category_probs: dict[str, float] = field(default_factory=dict)  # 유형별 확률 (FAQ 검색에 사용)


class TicketClassifier:
    def __init__(self):
        self.category_model = build_text_model()
        self.urgency_model = build_text_model()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "TicketClassifier":
        self.category_model.fit(df["text"], df["category"])
        self.urgency_model.fit(df["text"], df["urgency"])
        self.fitted = True
        return self

    @classmethod
    def from_default_data(cls) -> "TicketClassifier":
        # 문의 내용(text)만 학습에 쓴다. 브랜드·양식·메타데이터는 합성이라 넣으면 정답이 새어 들어간다.
        return cls().fit(to_frame(load_tickets()))

    def predict(self, text: str) -> Prediction:
        proba = self.category_model.predict_proba([text])[0]
        idx = proba.argmax()
        category = self.category_model.classes_[idx]
        urgency = self.urgency_model.predict([text])[0]
        source = "model"
        if rules.is_critical(text) and urgency != "높음":
            urgency, source = "높음", "rule"
        probs = {c: float(p) for c, p in zip(self.category_model.classes_, proba)}
        return Prediction(category, float(proba[idx]), urgency, source, probs)

    def predict_many(self, texts) -> pd.DataFrame:
        rows = [self.predict(t) for t in texts]
        return pd.DataFrame([r.__dict__ for r in rows])
