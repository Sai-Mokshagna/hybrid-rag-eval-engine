from __future__ import annotations

import math
import re
from collections import Counter

from hybrid_rag.models import Document

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Scorer:
    def __init__(
        self, documents: list[Document], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.docs = documents
        self.doc_tokens = [tokenize(f'{d.title} {d.text}') for d in documents]
        self.doc_freqs: Counter[str] = Counter()
        self.term_counts: list[Counter[str]] = []
        for tokens in self.doc_tokens:
            counts = Counter(tokens)
            self.term_counts.append(counts)
            for term in counts:
                self.doc_freqs[term] += 1
        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_len = (total_len / len(documents)) if documents else 1.0

    def score_all(self, query: str) -> list[tuple[str, float]]:
        if not self.docs:
            return []
        q_terms = tokenize(query)
        n_docs = len(self.docs)
        scored: list[tuple[str, float]] = []
        for idx, doc in enumerate(self.docs):
            counts = self.term_counts[idx]
            doc_len = len(self.doc_tokens[idx]) or 1
            score = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_len))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((doc.doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored


class TfidfVectorScorer:
    def __init__(self, documents: list[Document]) -> None:
        self.docs = documents
        n_docs = len(documents)
        doc_terms = [tokenize(f'{d.title} {d.text}') for d in documents]
        df: Counter[str] = Counter()
        for terms in doc_terms:
            for term in set(terms):
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self.vectors: list[dict[str, float]] = []
        for terms in doc_terms:
            counts = Counter(terms)
            raw = {t: (1.0 + math.log(c)) * self.idf[t] for t, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in raw.items()})

    def score_all(self, query: str) -> list[tuple[str, float]]:
        q_counts = Counter(tokenize(query))
        raw_q = {
            t: (1.0 + math.log(c)) * self.idf[t]
            for t, c in q_counts.items()
            if t in self.idf
        }
        if not raw_q:
            return []
        norm_q = math.sqrt(sum(v * v for v in raw_q.values())) or 1.0
        q_vec = {t: v / norm_q for t, v in raw_q.items()}
        scored: list[tuple[str, float]] = []
        for doc, d_vec in zip(self.docs, self.vectors, strict=True):
            sim = sum(w * d_vec.get(t, 0.0) for t, w in q_vec.items())
            if sim > 0.0:
                scored.append((doc.doc_id, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored
