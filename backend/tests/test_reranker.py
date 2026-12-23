from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _hit(chunk_id: int, content: str, score: float = 0.01) -> dict:
    return {"chunk_id": chunk_id, "content": content, "score": score, "source": "test"}


@pytest.fixture
def encoder(monkeypatch):
    model = Mock()
    constructor = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=constructor))
    return constructor, model


def test_reranker_batches_query_content_pairs_and_preserves_candidates(encoder):
    from src.retrieval.reranker import BGEReranker, settings

    constructor, model = encoder
    model.predict.return_value = [0.2, 0.9, 0.6]
    candidates = [_hit(11, "pods"), _hit(12, "deployment details"), _hit(13, "routing")]
    originals = [dict(candidate) for candidate in candidates]
    reranker = BGEReranker()
    constructor.assert_not_called()

    out = reranker.rerank("deployment?", candidates, top_n=2)

    constructor.assert_called_once_with(settings.reranker_model)
    model.predict.assert_called_once_with(
        [("deployment?", "pods"), ("deployment?", "deployment details"), ("deployment?", "routing")],
        show_progress_bar=False,
    )
    assert out == [{**originals[1], "score": 0.9}, {**originals[2], "score": 0.6}]
    assert candidates == originals
    reranker.rerank("another query", candidates)
    constructor.assert_called_once()


def test_reranker_empty_input_does_not_load_model(encoder):
    from src.retrieval.reranker import BGEReranker

    constructor, model = encoder
    assert BGEReranker().rerank("q", []) == []
    constructor.assert_not_called()
    model.predict.assert_not_called()


def test_reranker_loads_configured_model(monkeypatch, encoder):
    import src.retrieval.reranker as module

    constructor, model = encoder
    model.predict.return_value = [0.2]
    monkeypatch.setattr(module, "settings", replace(module.settings, reranker_model="test/custom-reranker"))
    module.BGEReranker().rerank("q", [_hit(1, "passage")])
    constructor.assert_called_once_with("test/custom-reranker")


def test_reranker_default_limit_ranks_twenty_candidates(monkeypatch, encoder):
    import src.retrieval.reranker as module

    _, model = encoder
    model.predict.return_value = list(range(20))
    monkeypatch.setattr(module, "settings", replace(module.settings, rerank_top_n=5))
    out = module.BGEReranker().rerank("q", [_hit(i, f"chunk {i}") for i in range(20)])
    assert len(model.predict.call_args.args[0]) == 20
    assert [item["chunk_id"] for item in out] == [19, 18, 17, 16, 15]
    assert all(isinstance(item["score"], float) for item in out)


@pytest.mark.parametrize("top_n, expected", [(0, []), (1, ["first"]), (5, ["first", "second"])])
def test_reranker_keeps_tie_order_and_duplicate_ids(encoder, top_n, expected):
    from src.retrieval.reranker import BGEReranker

    _, model = encoder
    model.predict.return_value = [-1.5, -1.5]
    out = BGEReranker().rerank("q", [_hit(1, "first"), _hit(1, "second")], top_n=top_n)
    assert [item["content"] for item in out] == expected


@pytest.mark.parametrize("phase", ["load", "inference"])
def test_reranker_model_failures_are_sanitized(encoder, caplog, phase):
    from src.retrieval.reranker import BGEReranker

    constructor, model = encoder
    target = constructor if phase == "load" else model.predict
    target.side_effect = RuntimeError("private query private chunk secret")
    with pytest.raises(RuntimeError, match="^reranker-error$") as error:
        BGEReranker().rerank("private query", [_hit(1, "private chunk")])
    assert error.value.__suppress_context__
    assert "private" not in str(error.value) + caplog.text
    assert "secret" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize("scores", [[], [1, 2], [float("nan")], [float("inf")], [None], [[1, 2]]])
def test_reranker_invalid_scores_fail_safely(encoder, caplog, scores):
    from src.retrieval.reranker import BGEReranker

    _, model = encoder
    model.predict.return_value = scores
    with pytest.raises(RuntimeError, match="^reranker-error$") as error:
        BGEReranker().rerank("private query", [_hit(1, "private chunk")])
    assert error.value.__suppress_context__
    assert "private" not in str(error.value) + caplog.text


def test_reranked_retriever_defaults_to_bge_and_preserves_injection():
    from src.retrieval.reranker import BGEReranker
    from src.retrieval.reranked_retriever import RerankedRetriever

    class Hybrid:
        def retrieve(self, query, **kwargs):
            return [_hit(i, f"chunk {i}") for i in range(4)]

    class Reranker:
        def rerank(self, query, candidates, top_n):
            assert query == "q"
            assert [item["chunk_id"] for item in candidates] == [0, 1]
            assert top_n == 1
            return candidates[:top_n]

    hybrid = Hybrid()
    assert isinstance(RerankedRetriever("unused", hybrid=hybrid).reranker, BGEReranker)
    retriever = RerankedRetriever("unused", hybrid=hybrid, reranker=Reranker())
    pool, out = retriever.retrieve("q", rrf_top_n=2, top_n=1)
    assert len(pool) == 4
    assert out == pool[:1]


def test_reranked_retriever_uses_configured_retrieval_and_rerank_limits(monkeypatch):
    import src.retrieval.reranked_retriever as module

    monkeypatch.setattr(module, "settings", replace(
        module.settings, dense_top_k=7, sparse_top_k=9, rrf_top_n=4, rerank_top_n=2,
    ))

    class Hybrid:
        def retrieve(self, query, **kwargs):
            assert query == "q"
            assert kwargs == {"top_k_dense": 7, "top_k_sparse": 9, "top_k": 4}
            return [_hit(i, f"chunk {i}") for i in range(6)]

    class Reranker:
        def rerank(self, query, candidates, top_n):
            assert query == "q"
            assert len(candidates) == 4
            assert top_n == 2
            return candidates[:top_n]

    pool, out = module.RerankedRetriever("unused", hybrid=Hybrid(), reranker=Reranker()).retrieve("q")
    assert len(pool) == 6
    assert out == pool[:2]
