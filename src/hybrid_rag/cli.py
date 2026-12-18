from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_rag.engine import HybridSearchEngine
from hybrid_rag.models import Document


def load_corpus(path: Path) -> list[Document]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Document(
            doc_id=str(item["doc_id"]),
            title=str(item["title"]),
            text=str(item["text"]),
        )
        for item in raw
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid search CLI.")
    parser.add_argument("--corpus", required=True, type=Path, help="Path to JSON corpus")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    args = parser.parse_args(argv)

    engine = HybridSearchEngine(load_corpus(args.corpus))
    hits = engine.search(args.query, top_k=args.top_k, mode=args.mode)
    print(json.dumps([hit.__dict__ for hit in hits], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
