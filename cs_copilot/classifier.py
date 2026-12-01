"""문의 유형·긴급도 분류기 (오프라인 모드, API 키 불필요).

한국어는 띄어쓰기·조사 변형이 많아서 형태소 분석기 없이도 잘 동작하도록
문자 단위 n-gram TF-IDF + 로지스틱 회귀를 사용한다.
"""
from dataclasses import dataclass

import pandas as pd

from . import rules
from .config import TRAIN_PATH
from .textml import TextClassifier


def build_text_model() -> TextClassifier:
    return TextClassifier(ngram_range=(1, 3), C=10.0)


@dataclass
class Prediction:
    category: str
    category_confidence: float
    urgency: str
    urgency_source: str  # "model" 또는 "rule"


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
        df = pd.read_csv(TRAIN_PATH)
        return cls().fit(df)

    def predict(self, text: str) -> Prediction:
        proba = self.category_model.predict_proba([text])[0]
        idx = proba.argmax()
        category = self.category_model.classes_[idx]
        urgency = self.urgency_model.predict([text])[0]
        source = "model"
        if rules.is_critical(text) and urgency != "높음":
            urgency, source = "높음", "rule"
        return Prediction(category, float(proba[idx]), urgency, source)

    def predict_many(self, texts) -> pd.DataFrame:
        rows = [self.predict(t) for t in texts]
        return pd.DataFrame([r.__dict__ for r in rows])
