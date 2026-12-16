from __future__ import annotations

from collections import OrderedDict, defaultdict

from hybrid_rag.models import Document, SearchHit
from hybrid_rag.scorers import BM25Scorer, TfidfVectorScorer


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]], *, rrf_k: int = 60
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranked in rankings:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridSearchEngine:
    def __init__(
        self,
        documents: list[Document],
        *,
        rrf_k: int = 60,
        cache_size: int = 128,
    ) -> None:
        self.docs_by_id = {d.doc_id: d for d in documents}
        self.bm25 = BM25Scorer(documents)
        self.tfidf = TfidfVectorScorer(documents)
        self.rrf_k = rrf_k
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple[str, int, str], list[SearchHit]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def search(
        self, query: str, *, top_k: int = 5, mode: str = 'hybrid'
    ) -> list[SearchHit]:
        key = (query.strip().lower(), top_k, mode)
        if key in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self.cache_misses += 1
        if mode == 'bm25':
            fused = self.bm25.score_all(query)
        elif mode == 'vector':
            fused = self.tfidf.score_all(query)
        elif mode == 'hybrid':
            fused = reciprocal_rank_fusion(
                [self.bm25.score_all(query), self.tfidf.score_all(query)],
                rrf_k=self.rrf_k,
            )
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        hits: list[SearchHit] = []
        for doc_id, score in fused[:top_k]:
            doc = self.docs_by_id[doc_id]
            snippet = doc.text[:140] + ('...' if len(doc.text) > 140 else '')
            hits.append(SearchHit(doc_id=doc_id, score=score, title=doc.title, snippet=snippet))

        if self.cache_size > 0:
            self._cache[key] = hits
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return hits
