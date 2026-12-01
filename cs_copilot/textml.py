"""numpy만으로 구현한 텍스트 분류 도구 (TF-IDF, 소프트맥스 로지스틱 회귀, 교차검증, 평가 지표).

scikit-learn 없이 핵심 알고리즘을 직접 구현해 동작 원리를 드러내고 의존성을 줄였다.
"""
from collections import Counter

import numpy as np


# ---------------------------------------------------------------- 특징 추출
def char_ngrams(text: str, n_min: int, n_max: int) -> list[str]:
    """단어 경계 안에서 문자 n-gram을 만든다. (예: ' 결제 ' → ' 결', '결제', '제 ' ...)
    한국어는 조사·띄어쓰기 변형이 많아서 단어 단위보다 문자 단위가 견고하다."""
    grams = []
    for word in text.lower().split():
        w = f" {word} "
        for n in range(n_min, n_max + 1):
            grams.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return grams


class TfidfVectorizer:
    def __init__(self, ngram_range=(1, 3)):
        self.ngram_range = ngram_range
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, docs):
        df = Counter()
        for d in docs:
            df.update(set(char_ngrams(d, *self.ngram_range)))
        self.vocab = {g: i for i, g in enumerate(sorted(df))}
        n = len(docs)
        dfs = np.array([df[g] for g in sorted(df)], dtype=float)
        self.idf = np.log((1 + n) / (1 + dfs)) + 1.0  # smooth idf
        return self

    def transform(self, docs) -> np.ndarray:
        X = np.zeros((len(docs), len(self.vocab)))
        for r, d in enumerate(docs):
            for g, tf in Counter(char_ngrams(d, *self.ngram_range)).items():
                c = self.vocab.get(g)
                if c is not None:
                    X[r, c] = 1.0 + np.log(tf)  # sublinear tf
        X *= self.idf
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norms == 0, 1, norms)

    def fit_transform(self, docs) -> np.ndarray:
        return self.fit(docs).transform(docs)


# ---------------------------------------------------------------- 분류 모델
class SoftmaxRegression:
    """다중 클래스 로지스틱 회귀 (L2 정규화, 클래스 불균형 보정, 경사하강법)."""

    def __init__(self, C=10.0, lr=2.0, epochs=1500):
        self.C, self.lr, self.epochs = C, lr, epochs

    def fit(self, X: np.ndarray, y):
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y)))
        idx = np.searchsorted(self.classes_, y)
        n, d = X.shape
        k = len(self.classes_)
        Y = np.eye(k)[idx]
        counts = np.bincount(idx, minlength=k)
        sample_w = (n / (k * counts))[idx][:, None]  # class_weight="balanced"
        self.W = np.zeros((d, k))
        self.b = np.zeros(k)
        lam = 1.0 / (self.C * n)
        for _ in range(self.epochs):
            P = self._softmax(X @ self.W + self.b)
            G = (P - Y) * sample_w / n
            self.W -= self.lr * (X.T @ G + lam * self.W)
            self.b -= self.lr * G.sum(axis=0)
        return self

    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self._softmax(X @ self.W + self.b)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class TextClassifier:
    """TF-IDF + SoftmaxRegression 파이프라인."""

    def __init__(self, ngram_range=(1, 3), C=10.0):
        self.vec = TfidfVectorizer(ngram_range)
        self.model = SoftmaxRegression(C=C)

    def fit(self, texts, y):
        self.model.fit(self.vec.fit_transform(list(texts)), y)
        return self

    @property
    def classes_(self):
        return self.model.classes_

    def predict_proba(self, texts):
        return self.model.predict_proba(self.vec.transform(list(texts)))

    def predict(self, texts):
        return self.model.predict(self.vec.transform(list(texts)))


def cosine_similarity(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """a(1×d)와 B(n×d)의 코사인 유사도. transform 결과가 L2 정규화되어 있으므로 내적과 같다."""
    return (B @ a.ravel())


# ---------------------------------------------------------------- 평가
def stratified_kfold(y, k=5, seed=42):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for label in sorted(set(y)):
        ids = np.where(y == label)[0]
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            folds[j % k].append(i)
    for f in folds:
        test = np.array(sorted(f))
        train = np.setdiff1d(np.arange(len(y)), test)
        yield train, test


def cross_val_predict(make_model, texts, y, k=5, seed=42):
    texts, y = np.asarray(list(texts), dtype=object), np.asarray(y)
    pred = np.empty(len(y), dtype=object)
    for train, test in stratified_kfold(y, k, seed):
        m = make_model().fit(texts[train], y[train])
        pred[test] = m.predict(texts[test])
    return pred


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class_scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for c in sorted(set(y_true)):
        tp = np.sum((y_pred == c) & (y_true == c))
        p = tp / max(np.sum(y_pred == c), 1)
        r = tp / max(np.sum(y_true == c), 1)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[c] = {"precision": p, "recall": r, "f1": f1, "support": int(np.sum(y_true == c))}
    return out


def macro_f1(y_true, y_pred) -> float:
    return float(np.mean([s["f1"] for s in per_class_scores(y_true, y_pred).values()]))
