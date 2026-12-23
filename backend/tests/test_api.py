from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace
import time

from fastapi.testclient import TestClient
import pytest

from src.api import app, get_query_service, _cached_component, _serialized_retriever
from src.query_service import QueryResult, QueryService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranked_retriever import RerankedRetriever


@pytest.fixture
def client():
    calls = []
    result = QueryResult("request-1", "private", route="RAG", answer="answer",
                         contexts=[{"chunk_id": 2, "content": "second", "score": 0.2},
                                   {"chunk_id": 1, "content": "first", "score": 0.1}],
                         jev_decision_ms=10, total_request_ms=20)
    service = SimpleNamespace(run=lambda query: calls.append(query) or result)
    app.dependency_overrides[get_query_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client, calls, result
    app.dependency_overrides.clear()


def test_rag_preserves_sources_and_public_fields(client):
    api, calls, _ = client
    response = api.post("/api/query", json={"query": " original "})
    assert response.status_code == 200
    data = response.json()
    assert calls == [" original "]
    assert [chunk["chunk_id"] for chunk in data["contexts"]] == [2, 1]
    assert data["jev_decision_ms"] == 10 and data["total_request_ms"] == 20
    assert set(data) == {"request_id", "status", "route", "block_score", "blocked",
                         "answer", "contexts", "jev_decision_ms", "total_request_ms", "error"}


def test_query_stream_reports_real_pipeline_steps(client, monkeypatch):
    from dataclasses import replace
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from src import query_service
    from src.generation.generator import Generator

    api, _, _ = client
    monkeypatch.setattr(query_service, "settings", replace(
        query_service.settings, jev_routing_enabled=False, query_rewrite_enabled=True
    ))
    hit = {"chunk_id": 1, "content": "passage", "score": 0.5}
    search = SimpleNamespace(retrieve=lambda *args, **kwargs: [hit])
    hybrid = HybridRetriever("", dense_retriever=search, sparse_retriever=search)
    ranker = SimpleNamespace(rerank=lambda query, rows, top_n: rows)
    generator = Generator.__new__(Generator)
    generator.llm = FakeListChatModel(responses=["answer"])
    rewrite_model = FakeListChatModel(responses=["internal"])
    service = QueryService(
        retriever_factory=lambda: RerankedRetriever("", hybrid=hybrid, reranker=ranker),
        generator_factory=lambda: generator,
        rewriter=lambda q: rewrite_model.invoke(q).text,
    )
    app.dependency_overrides[get_query_service] = lambda: service
    response = api.post("/api/query/stream", json={"query": "question"})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    *events, final = map(json.loads, response.text.splitlines())
    steps = [event for event in events if "step" in event]
    deltas = [event["delta"] for event in events if "delta" in event]
    assert len(deltas) > 1 and "".join(deltas) == "answer"
    assert all(events.index(event) > events.index(steps[-2]) for event in events if "delta" in event)
    names = ["Query rewrite", "Hybrid search · vector", "Hybrid search · BM25", "Rank fusion", "Reranking", "Answer generation"]
    assert [(step["step"], step["status"]) for step in steps] == [
        (name, status) for name in names for status in ("running", "done")
    ]
    assert all(step["elapsed_ms"] >= 0 for step in steps)
    assert final["result"]["answer"] == "answer"
    assert final["result"]["contexts"][0]["chunk_id"] == 1


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": " \n\t"},
                                    {"query": 123}, {"query": True},
                                    {"query": "x" * 10001}, {"query": "q", "history": []}])
def test_invalid_query_never_calls_pipeline(client, body):
    api, calls, _ = client
    assert api.post("/api/query", json=body).status_code == 422
    assert calls == []


@pytest.mark.parametrize("status,route,error,code", [
    ("ok", "DIRECT", None, 200),
    ("blocked", "RAG", None, 403),
    ("error", None, "gateway-timeout", 503),
    ("error", "RAG", "database-error", 503),
    ("error", "RAG", "retrieval-error", 500),
    ("error", "DIRECT", "generation-error", 500),
])
def test_status_and_sources(client, status, route, error, code):
    api, _, result = client
    result.status, result.route, result.error = status, route, error
    result.blocked = status == "blocked"
    response = api.post("/api/query", json={"query": "q"})
    assert response.status_code == code
    assert response.json()["contexts"] == []
    assert response.json()["status"] == status
    assert response.json()["error"] == error


def test_health_never_calls_pipeline(client):
    api, calls, _ = client
    assert api.get("/api/health").json() == {"status": "ok"}
    assert calls == []


def test_query_accepts_exact_length_limit(client):
    api, calls, _ = client
    query = "x" * 10000
    assert api.post("/api/query", json={"query": query}).status_code == 200
    assert calls == [query]


@pytest.mark.parametrize("body", [None, [], {"query": None}, {"query": []}, {"query": {}}])
def test_query_rejects_invalid_json_types(client, body):
    import json

    api, calls, _ = client
    assert api.post("/api/query", content=json.dumps(body),
                    headers={"Content-Type": "application/json"}).status_code == 422
    assert calls == []


def test_malformed_json_never_calls_pipeline(client):
    api, calls, _ = client
    assert api.post("/api/query", content='{"query":',
                    headers={"Content-Type": "application/json"}).status_code == 422
    assert calls == []


@pytest.mark.parametrize("error,code", [("PRIVATE_EXCEPTION", 500),
                                         ("gateway-PRIVATE_EXCEPTION", 503)])
def test_unknown_errors_are_masked_and_contexts_removed(client, error, code):
    api, _, result = client
    result.status, result.error = "error", error
    response = api.post("/api/query", json={"query": "q"})
    assert response.status_code == code
    assert response.json()["error"] == "request-error"
    assert response.json()["contexts"] == []
    assert "PRIVATE_EXCEPTION" not in response.text


@pytest.mark.parametrize("field,value", [("chunk_id", True), ("chunk_id", "1"),
                                         ("content", 1), ("score", True),
                                         ("score", "0.5"), ("score", float("nan")),
                                         ("score", float("inf"))])
def test_context_rejects_invalid_types_and_nonfinite_scores(field, value):
    from pydantic import ValidationError
    from src.api import Context

    chunk = {"chunk_id": 1, "content": "passage", "score": 0.5}
    chunk[field] = value
    with pytest.raises(ValidationError):
        Context(**chunk)


def test_component_cache_is_lazy_and_serializes_first_construction():
    calls = []
    def build():
        calls.append(1)
        time.sleep(0.02)
        return object()
    factory = _cached_component(build)
    assert calls == []
    with ThreadPoolExecutor(max_workers=6) as workers:
        instances = list(workers.map(lambda _: factory(), range(6)))
    assert calls == [1]
    assert all(instance is instances[0] for instance in instances)


def test_failed_construction_can_retry():
    calls = []
    def build():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("initial failure")
        return object()
    factory = _cached_component(build)
    with pytest.raises(RuntimeError):
        factory()
    assert factory() is factory()
    assert len(calls) == 2


def test_serialized_retriever_prevents_concurrent_lazy_model_loads():
    loads = []
    loaded = False
    def retrieve(query):
        nonlocal loaded
        if not loaded:
            time.sleep(0.02)
            loads.append(1)
            loaded = True
        return ([], [])
    retriever = _serialized_retriever(SimpleNamespace(retrieve=retrieve))
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(retriever.retrieve, ["q"] * 6))
    assert loads == [1]


def test_ready_returns_200_when_db_reachable_and_table_exists(client, monkeypatch):
    import psycopg
    import src.config as cfg_mod

    api, _, _ = client
    monkeypatch.setattr(
        cfg_mod,
        "settings",
        cfg_mod.Settings(
            db_host="db.internal",
            db_name="rag",
            db_user="rag",
            db_password="secret_pw",
            db_connect_timeout=7,
            chunks_table="chunks_v2",
        ),
    )

    executed = []
    connect_calls = []

    class FakeCursor:
        def execute(self, sql, params=None):
            executed.append((sql, params))

        def fetchone(self):
            return ("chunks_v2",)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_connect(dsn, **kwargs):
        connect_calls.append((dsn, kwargs))
        return FakeConnection()

    monkeypatch.setattr(psycopg, "connect", fake_connect)

    response = api.get("/api/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "database": "ok", "table": "chunks_v2"}
    assert len(connect_calls) == 1
    assert connect_calls[0][1].get("connect_timeout") == 7
    assert executed == [
        ("SELECT 1", None),
        ("SELECT to_regclass(%s)", ("chunks_v2",)),
    ]


def test_ready_returns_503_when_db_not_configured(client, monkeypatch):
    import psycopg
    import src.config as cfg_mod

    api, _, _ = client
    monkeypatch.setattr(
        cfg_mod,
        "settings",
        cfg_mod.Settings(
            db_host="",
            db_name="rag",
            db_user="rag",
            db_password="secret_pw",
            chunks_table="chunks",
        ),
    )
    monkeypatch.setattr(
        psycopg,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("connect should not be called")),
    )

    response = api.get("/api/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "error": "database-not-configured"}
    assert "secret_pw" not in response.text


def test_ready_returns_503_when_db_unavailable_and_hides_password(client, monkeypatch):
    import psycopg
    import src.config as cfg_mod

    api, _, _ = client
    monkeypatch.setattr(
        cfg_mod,
        "settings",
        cfg_mod.Settings(
            db_host="localhost",
            db_name="rag",
            db_user="rag",
            db_password="secret_pw",
            chunks_table="chunks",
        ),
    )

    def fail_connect(*args, **kwargs):
        raise psycopg.OperationalError("connection failed for secret_pw")

    monkeypatch.setattr(psycopg, "connect", fail_connect)

    response = api.get("/api/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "error": "database-unavailable"}
    assert "secret_pw" not in response.text


def test_ready_returns_503_when_table_missing(client, monkeypatch):
    import psycopg
    import src.config as cfg_mod

    api, _, _ = client
    monkeypatch.setattr(
        cfg_mod,
        "settings",
        cfg_mod.Settings(
            db_host="localhost",
            db_name="rag",
            db_user="rag",
            db_password="secret_pw",
            chunks_table="chunks",
        ),
    )

    class FakeCursor:
        def execute(self, sql, params=None):
            pass

        def fetchone(self):
            return (None,)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(psycopg, "connect", lambda *args, **kwargs: FakeConnection())

    response = api.get("/api/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "error": "database-not-migrated"}


def test_health_does_not_touch_database(client, monkeypatch):
    import psycopg

    api, calls, _ = client
    monkeypatch.setattr(
        psycopg,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("health must not call DB")),
    )
    response = api.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert calls == []
