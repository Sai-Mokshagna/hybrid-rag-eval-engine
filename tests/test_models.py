from hybrid_rag.models import Document, EvalCase


def test_document_and_eval_case_creation():
    doc = Document(doc_id="d1", title="BM25", text="Probabilistic retrieval")
    case = EvalCase(query="bm25", relevant_ids=frozenset({"d1"}))
    assert doc.doc_id == "d1"
    assert "d1" in case.relevant_ids
