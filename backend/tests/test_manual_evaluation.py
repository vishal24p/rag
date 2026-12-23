from types import SimpleNamespace
import sys

from fastapi.testclient import TestClient
import pytest

from src.api import app, get_query_service
from src.query_service import QueryService


def forbidden(*args):
    pytest.fail("normal query component called during evaluation")


@pytest.fixture
def scorer(monkeypatch):
    calls = []
    scores = {"faithfulness": 0.8, "answer_relevancy": 0.9,
              "llm_context_precision_without_reference": 0.7}
    monkeypatch.setitem(sys.modules, "src.evaluation.judge", SimpleNamespace(
        build_judge_llm=lambda: "judge", build_judge_embeddings=lambda: "embeddings"))
    monkeypatch.setitem(sys.modules, "src.evaluation.ragas_runner", SimpleNamespace(
        score_with_ragas=lambda *args: calls.append(args) or {"mean": scores, "details": "PRIVATE"}))
    return calls, scores


def test_manual_evaluation_executes_only_evaluation_node(scorer, monkeypatch, caplog):
    import logging
    from langgraph.pregel import Pregel

    original_stream = Pregel.stream
    nodes = []

    def capture(self, *args, **kwargs):
        for update in original_stream(self, *args, **kwargs):
            if isinstance(update, tuple) and update[0] == "updates":
                nodes.extend(update[1])
            yield update

    monkeypatch.setattr(Pregel, "stream", capture)
    service = QueryService(SimpleNamespace(decide=forbidden), forbidden, forbidden, forbidden, forbidden)
    with caplog.at_level(logging.INFO, logger="src.query_service"):
        result = service.evaluate("private question", "private answer", ["second", "first"])
    assert result == {"faithfulness": 0.8, "answer_relevancy": 0.9, "context_precision": 0.7}
    assert nodes == ["evaluate"]
    assert scorer[0] == [("private question", ["second", "first"], "private answer", "judge", "embeddings")]
    assert "evaluation_result" in caplog.text and "faithfulness=0.8" in caplog.text
    assert "private question" not in caplog.text and "private answer" not in caplog.text


def test_evaluation_failure_returns_three_unavailable_values(scorer, caplog):
    def fail(*args):
        raise RuntimeError("PRIVATE answer")
    sys.modules["src.evaluation.judge"].build_judge_llm = fail
    assert QueryService().evaluate("q", "answer", []) == {
        "faithfulness": None, "answer_relevancy": None, "context_precision": None}
    assert scorer[0] == []
    assert "PRIVATE" not in caplog.text


def test_unavailable_metrics_are_json_safe(scorer):
    scorer[1].update(faithfulness=float("nan"), answer_relevancy=float("inf"))
    assert QueryService().evaluate("q", "answer", []) == {
        "faithfulness": None, "answer_relevancy": None, "context_precision": 0.7}


def test_normal_query_never_scores(scorer):
    service = QueryService(
        gateway=SimpleNamespace(decide=lambda query: SimpleNamespace(request_block=0, retrieval_route="RAG")),
        retriever_factory=lambda: SimpleNamespace(retrieve=lambda query: ([], [])),
        generator_factory=lambda: SimpleNamespace(generate=lambda *args: "answer"),
        rewriter=lambda query: query)
    assert service.run("q").answer == "answer"
    assert scorer[0] == []


@pytest.fixture
def evaluation_client(scorer):
    app.dependency_overrides[get_query_service] = lambda: QueryService()
    with TestClient(app) as client:
        yield client, scorer[0]
    app.dependency_overrides.clear()


def test_evaluation_endpoint_returns_only_three_metrics(evaluation_client):
    client, calls = evaluation_client
    response = client.post("/api/evaluate", json={"query": "q", "answer": "answer", "contexts": ["source"]})
    assert response.status_code == 200
    assert response.json() == {"faithfulness": 0.8, "answer_relevancy": 0.9, "context_precision": 0.7}
    assert calls == [("q", ["source"], "answer", "judge", "embeddings")]


def test_evaluation_accepts_large_valid_input(evaluation_client):
    client, calls = evaluation_client
    answer = "a" * 10_000
    contexts = ["c" * 10_000] * 5 + ["c" * 9_986] + ["c"] * 14
    response = client.post("/api/evaluate", json={"query": "q", "answer": answer, "contexts": contexts})
    assert response.status_code == 200
    assert calls == [("q", contexts, answer, "judge", "embeddings")]


@pytest.mark.parametrize("change", [
    {"query": ""}, {"query": " "}, {"query": "x" * 10001}, {"query": 123},
    {"answer": ""}, {"answer": " "}, {"answer": 1}, {"contexts": "source"},
    {"contexts": [1]}, {"contexts": [""]}, {"contexts": [" "]}, {"extra": True},
    {"answer": "a" * 10_001}, {"contexts": ["c"] * 21},
    {"contexts": ["c" * 10_001]}, {"contexts": ["c" * 10_000] * 6 + ["c"]},
])
def test_evaluation_request_rejects_invalid_input(evaluation_client, change):
    client, calls = evaluation_client
    payload = {"query": "q", "answer": "answer", "contexts": ["source"], **change}
    assert client.post("/api/evaluate", json=payload).status_code == 422
    assert calls == []
