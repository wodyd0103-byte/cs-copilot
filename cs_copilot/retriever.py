"""FAQ(상담 가이드) 검색기: RAG의 Retrieval 단계.

두 가지를 함께 쓴다.
1. 문자 n-gram TF-IDF 유사도.
2. 분류기가 판단한 유형 확률. FAQ의 유형일 확률이 높을수록 점수를 올린다.
   "어떻게", "~나요" 같은 흔한 말투가 겹쳐서 엉뚱한 FAQ가 올라오는 문제를 줄인다.

시도했다가 쓰지 않은 방법: 단어 중요도(IDF)를 고객 문의 문장까지 넣어 계산하기.
흔한 말투의 비중은 줄었지만 '결제', '정지' 같은 핵심 단어의 비중도 같이 줄어서
고객 문의형 평가에서 1순위 정답률이 떨어졌다 (reports/eval_results.md의 검색 비교표 참고).
비교 실험을 위해 extra_corpus 인자는 남겨 둔다.
"""
import json
from dataclasses import dataclass

from .config import FAQ_PATH
from .textml import TfidfVectorizer, cosine_similarity

CATEGORY_WEIGHT = 1.0  # 점수 × (1 + CATEGORY_WEIGHT × 해당 유형일 확률)


@dataclass
class FAQHit:
    id: str
    category: str
    title: str
    content: str
    score: float
    brands: list[str] | None = None  # None이면 모든 브랜드에 해당


class FAQRetriever:
    def __init__(self, faqs: list[dict], extra_corpus: list[str] | None = None,
                 category_weight: float = CATEGORY_WEIGHT):
        """extra_corpus: IDF 계산에만 더 넣을 문장들 (비교 실험용, 기본값은 사용 안 함). 검색 대상은 FAQ뿐이다."""
        self.faqs = faqs
        self.category_weight = category_weight
        # 제목에 가중치를 주기 위해 제목을 두 번 넣는다.
        docs = [f"{f['title']} {f['title']} {f['content']}" for f in faqs]
        self.vectorizer = TfidfVectorizer(ngram_range=(2, 4)).fit(docs + list(extra_corpus or []))
        self.matrix = self.vectorizer.transform(docs)

    @classmethod
    def from_default_data(cls) -> "FAQRetriever":
        with open(FAQ_PATH, encoding="utf-8") as f:
            return cls(json.load(f))

    def search(self, query: str, top_k: int = 3, brand: str | None = None,
               category_probs: dict[str, float] | None = None) -> list[FAQHit]:
        """brand를 주면 그 브랜드에 해당하는 FAQ만 찾는다 (브랜드별 상담 가이드).

        category_probs: 분류기가 판단한 유형별 확률. 주면 FAQ 유형의 확률만큼 점수를 올린다.
        """
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)
        if category_probs:
            scores = [s * (1 + self.category_weight * category_probs.get(f["category"], 0.0))
                      for s, f in zip(scores, self.faqs)]
        candidates = [i for i, f in enumerate(self.faqs) if brand is None or brand in f.get("brands", [brand])]
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]
        return [FAQHit(id=self.faqs[i]["id"], category=self.faqs[i]["category"], title=self.faqs[i]["title"],
                       content=self.faqs[i]["content"], score=float(scores[i]), brands=self.faqs[i].get("brands"))
                for i in ranked]
