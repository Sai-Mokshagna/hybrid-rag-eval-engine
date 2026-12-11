from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    title: str
    snippet: str


@dataclass(frozen=True)
class EvalCase:
    query: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class EvalReport:
    num_queries: int
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
