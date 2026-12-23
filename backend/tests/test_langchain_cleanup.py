import importlib.util
from pathlib import Path
from types import SimpleNamespace


def test_retrieval_smoke_uses_configured_table_without_indexing(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
    spec = importlib.util.spec_from_file_location("retrieval_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    created = []

    class Retriever:
        def __init__(self, connection, table):
            created.append(table)

        def retrieve(self, query, top_k):
            return []

    class Hybrid:
        def __init__(self, connection, dense_retriever, sparse_retriever):
            assert dense_retriever is not sparse_retriever

        def retrieve(self, query, top_k):
            return []

    monkeypatch.setattr(module, "settings", SimpleNamespace(db_url="unused", chunks_table="custom_chunks", dense_top_k=1, sparse_top_k=1, rrf_top_n=1))
    monkeypatch.setattr(module, "DenseRetriever", Retriever)
    monkeypatch.setattr(module, "SparseRetriever", Retriever)
    monkeypatch.setattr(module, "HybridRetriever", Hybrid)
    assert module.main() == 0
    assert created == ["custom_chunks", "custom_chunks"]
