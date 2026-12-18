from __future__ import annotations

import math

from hybrid_rag.engine import HybridSearchEngine
from hybrid_rag.models import EvalCase, EvalReport


def evaluate_engine(
    engine: HybridSearchEngine,
    cases: list[EvalCase],
    *,
    k: int = 5,
    mode: str = 'hybrid',
) -> EvalReport:
    if not cases:
        return EvalReport(num_queries=0, k=k, recall_at_k=0.0, mrr=0.0, ndcg_at_k=0.0)

    recall_sum = 0.0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    for case in cases:
        hits = engine.search(case.query, top_k=k, mode=mode)
        retrieved = [h.doc_id for h in hits]
        rel = case.relevant_ids
        if rel:
            found = sum(1 for d in retrieved if d in rel)
            recall_sum += found / len(rel)

        rr = 0.0
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in rel:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, doc_id in enumerate(retrieved, start=1)
            if doc_id in rel
        )
        ideal_hits = min(k, len(rel))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg_sum += (dcg / idcg) if idcg > 0.0 else 0.0

    n = len(cases)
    return EvalReport(
        num_queries=n,
        k=k,
        recall_at_k=recall_sum / n,
        mrr=mrr_sum / n,
        ndcg_at_k=ndcg_sum / n,
    )
