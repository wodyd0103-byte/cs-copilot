"""FAQ(상담 가이드) 검색기: RAG의 Retrieval 단계."""
import json
from dataclasses import dataclass

from .config import FAQ_PATH
from .textml import TfidfVectorizer, cosine_similarity


@dataclass
class FAQHit:
    id: str
    category: str
    title: str
    content: str
    score: float
    brands: list[str] | None = None  # None이면 모든 브랜드에 해당


class FAQRetriever:
    def __init__(self, faqs: list[dict]):
        self.faqs = faqs
        # 제목에 가중치를 주기 위해 제목을 두 번 넣는다.
        docs = [f"{f['title']} {f['title']} {f['content']}" for f in faqs]
        self.vectorizer = TfidfVectorizer(ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform(docs)

    @classmethod
    def from_default_data(cls) -> "FAQRetriever":
        with open(FAQ_PATH, encoding="utf-8") as f:
            return cls(json.load(f))

    def search(self, query: str, top_k: int = 3, category: str | None = None,
               brand: str | None = None) -> list[FAQHit]:
        """brand를 주면 그 브랜드에 해당하는 FAQ만 찾는다 (브랜드별 상담 가이드)."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)
        if category:
            # 분류 결과와 같은 카테고리 문서를 약간 우대 (완전히 배제하지는 않음)
            scores = [s * 1.15 if f["category"] == category else s for s, f in zip(scores, self.faqs)]
        candidates = [i for i, f in enumerate(self.faqs) if brand is None or brand in f.get("brands", [brand])]
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]
        return [FAQHit(id=self.faqs[i]["id"], category=self.faqs[i]["category"], title=self.faqs[i]["title"],
                       content=self.faqs[i]["content"], score=float(scores[i]), brands=self.faqs[i].get("brands"))
                for i in ranked]
