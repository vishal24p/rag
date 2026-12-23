"""Show retrieval results from the configured LangChain index."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.retrieval.dense_retriever import DenseRetriever  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from src.retrieval.sparse_retriever import SparseRetriever  # noqa: E402
QUERY = "How do LangChain chat models work?"


def show(name: str, hits: list[dict]) -> None:
    print(f"\n== {name} ({len(hits)} hits) ==")
    for i, h in enumerate(hits, 1):
        preview = h["content"].replace("\n", " ")[:140]
        print(f"  {i}. id={h['chunk_id']:<4}  score={h['score']:.5f}  | {preview}...")


def main() -> int:
    dense = DenseRetriever(settings.db_url, table=settings.chunks_table)
    sparse = SparseRetriever(settings.db_url, table=settings.chunks_table)
    hybrid = HybridRetriever(settings.db_url, dense_retriever=dense, sparse_retriever=sparse)

    show("DENSE ", dense.retrieve(QUERY, top_k=settings.dense_top_k))
    show("SPARSE", sparse.retrieve(QUERY, top_k=settings.sparse_top_k))
    show("RRF   ", hybrid.retrieve(QUERY, top_k=settings.rrf_top_n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
