from types import SimpleNamespace
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from src.gateway import GatewayDecision
from src.query_service import QueryService


@pytest.fixture(autouse=True)
def enable_jev_routing(monkeypatch):
    import src.query_service as module
    monkeypatch.setattr(module, "settings", replace(module.settings, jev_routing_enabled=True))


@pytest.mark.parametrize("route", ["RAG", "DIRECT"])
def test_block_stops_every_downstream_factory(route):
    def forbidden():
        raise AssertionError("downstream factory called")

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0.6, route))
    result = QueryService(gateway, forbidden, forbidden, forbidden, forbidden).run("query")
    assert result.status == "blocked"
    assert result.blocked
    assert result.jev_decision_ms >= 0
    assert result.total_request_ms >= result.jev_decision_ms


def test_direct_skips_retrieval_and_rewrite():
    calls = []
    def forbidden(*args):
        raise AssertionError("RAG component called")
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0.1, "DIRECT"))
    generator = SimpleNamespace(generate=lambda query: calls.append(query) or "hello")
    result = QueryService(gateway, forbidden, forbidden, lambda: generator, forbidden).run("hi")
    assert result.answer == "hello"
    assert result.route == "DIRECT"
    assert result.contexts == result.rrf == []
    assert calls == ["hi"]


def test_rag_preserves_retrieval_rewrite_and_original_generation_query():
    calls = []
    chunks = [{"content": "context", "chunk_id": 1, "score": 0.8}]
    retriever = SimpleNamespace(retrieve=lambda query: calls.append(("retrieve", query)) or (chunks, chunks))
    generator = SimpleNamespace(generate=lambda query, contexts: calls.append(("generate", query, contexts)) or "answer")
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0.1, "RAG"))
    result = QueryService(gateway, lambda: retriever, lambda: generator, rewriter=lambda query: "rewritten").run("original")
    assert calls == [("retrieve", "rewritten"), ("generate", "original", chunks)]
    assert result.answer == "answer"
    assert result.rewritten_query == "rewritten"
    assert result.query == "original"


@pytest.mark.parametrize("chunks", [[], [{"content": "context", "chunk_id": 1, "score": 0.8}]])
@pytest.mark.parametrize("retrieve_only", [True, False])
@pytest.mark.parametrize("routing_enabled,gateway_injected", [(True, True), (False, True), (False, False)])
def test_rag_steps_execute_as_langgraph_nodes(monkeypatch, chunks, retrieve_only, routing_enabled, gateway_injected):
    import src.query_service as module
    from langgraph.pregel import Pregel

    monkeypatch.setattr(module, "settings", replace(module.settings, jev_routing_enabled=routing_enabled))
    stream = Pregel.stream
    updates = []

    def capture(self, *args, **kwargs):
        for update in stream(self, *args, **kwargs):
            if isinstance(update, tuple):
                if update[0] == "updates":
                    updates.append(update[1])
            else:
                updates.append(update)
            yield update

    monkeypatch.setattr(Pregel, "stream", capture)
    calls = []
    gateway_calls = []
    gateway = SimpleNamespace(decide=lambda query: gateway_calls.append(query) or GatewayDecision(
        0 if routing_enabled else 1, "RAG" if routing_enabled else "DIRECT",
    ))
    retriever = SimpleNamespace(
        retrieve=lambda query: calls.append(("retrieve", query)) or (chunks, chunks),
    )

    def forbidden():
        raise AssertionError("generator constructed")

    monkeypatch.setattr(module, "OpenCodeJevProvider", forbidden)
    generator = SimpleNamespace(
        generate=lambda query, contexts: calls.append(("generate", query, contexts)) or "answer",
    )
    service = QueryService(
        gateway if gateway_injected else None,
        lambda: retriever, forbidden if retrieve_only else lambda: generator, forbidden,
        rewriter=lambda query: calls.append(("rewrite", query)) or "rewritten",
    )
    result = service.run("original", retrieve_only=retrieve_only)

    assert result.status == "ok"
    assert gateway_calls == (["original"] if routing_enabled else [])
    assert result.route == "RAG" and not result.blocked
    if routing_enabled:
        assert result.block_score == 0
        assert result.jev_decision_ms >= 0
    else:
        assert result.block_score is None
        assert result.jev_decision_ms is None
    assert result.query == "original" and result.rewritten_query == "rewritten"
    assert result.rrf == result.contexts == chunks
    assert result.answer == (None if retrieve_only else "answer")
    assert calls == [("rewrite", "original"), ("retrieve", "rewritten")] + (
        [] if retrieve_only else [("generate", "original", chunks)]
    )
    assert list(updates[0]) == ["gateway"]
    assert updates[0]["gateway"]["route"] == "RAG"
    assert updates[1:] == [
        {"rewrite": {"rewritten_query": "rewritten"}},
        {"retrieve": {"rrf": chunks, "contexts": chunks}},
    ] + ([] if retrieve_only else [{"generate": {"answer": "answer"}}])


@pytest.mark.parametrize("factory_failure", [False, True])
def test_generation_failure_preserves_completed_retrieval(caplog, factory_failure):
    failure = RuntimeError("SECRET generation failure")
    rrf, contexts = ["candidate"], ["final context"]
    calls = []

    def fail(*args):
        calls.append(args)
        raise failure

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))
    retriever = SimpleNamespace(retrieve=lambda query: (rrf, contexts))
    result = QueryService(
        gateway, lambda: retriever,
        fail if factory_failure else lambda: SimpleNamespace(generate=fail),
        rewriter=lambda query: "rewritten",
    ).run("original")

    assert calls == [() if factory_failure else ("original", contexts)]
    assert result.status == "error" and result.error == "generation-error"
    assert result.query == "original" and result.rewritten_query == "rewritten"
    assert result.rrf == rrf and result.contexts == contexts
    assert "SECRET" not in result.answer
    assert result.request_id in caplog.text and "stage=generation" in caplog.text
    assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)
    assert result.total_request_ms >= result.jev_decision_ms >= 0


def test_retrieval_failure_preserves_rewrite_and_stops_generation(caplog):
    failure = RuntimeError("SECRET retrieval failure")
    calls = []

    def fail(query):
        calls.append(query)
        raise failure

    def forbidden():
        raise AssertionError("generator constructed")

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))
    retriever = SimpleNamespace(retrieve=fail)
    result = QueryService(
        gateway, lambda: retriever, forbidden, rewriter=lambda query: "rewritten",
    ).run("original")

    assert calls == ["rewritten"]
    assert result.status == "error" and result.error == "retrieval-error"
    assert result.query == "original" and result.rewritten_query == "rewritten"
    assert result.rrf == result.contexts == []
    assert "SECRET" not in result.answer
    assert result.request_id in caplog.text and "stage=retrieval" in caplog.text
    assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)


def test_rewrite_graph_compiles_once_without_constructing_components(monkeypatch):
    from langgraph.graph import StateGraph

    compile_graph = StateGraph.compile
    compiled = []

    def compile_once(self, *args, **kwargs):
        graph = compile_graph(self, *args, **kwargs)
        compiled.append(graph)
        return graph

    def forbidden():
        raise AssertionError("component constructed")

    monkeypatch.setattr(StateGraph, "compile", compile_once)
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "DIRECT"))
    service = QueryService(gateway, forbidden, forbidden, forbidden, lambda query: query)
    assert len(compiled) == 1
    for query in ("first", "second"):
        assert service.run(query, retrieve_only=True).status == "ok"
    assert len(compiled) == 1


def test_rewrite_failure_stops_retrieval_and_is_safe(caplog):
    failure = RuntimeError("SECRET rewrite failure")

    def fail(query):
        raise failure

    def forbidden():
        raise AssertionError("retriever constructed")

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))
    result = QueryService(gateway, forbidden, rewriter=fail).run("original")

    assert result.error == "retrieval-error"
    assert result.status == "error"
    assert result.query == "original" and result.rewritten_query is None
    assert "SECRET" not in result.answer
    assert result.request_id in caplog.text and "stage=retrieval" in caplog.text
    assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)


def test_rewrite_state_is_fresh_for_repeated_and_concurrent_requests():
    barrier = Barrier(2)

    def rewrite(query):
        if query.startswith("concurrent"):
            barrier.wait(timeout=5)
        return f"rewritten:{query}"

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))
    retriever = SimpleNamespace(retrieve=lambda query: ([query], [query]))
    generator = SimpleNamespace(generate=lambda query, contexts: f"{query}|{contexts[0]}")
    service = QueryService(gateway, lambda: retriever, lambda: generator, rewriter=rewrite)
    queries = ["first", "second", "concurrent-one", "concurrent-two"]
    results = [service.run(query) for query in queries[:2]]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results.extend(executor.map(service.run, queries[2:]))

    assert len({result.request_id for result in results}) == 4
    for query, result in zip(queries, results):
        assert result.status == "ok"
        assert result.query == query
        assert result.rewritten_query == f"rewritten:{query}"
        assert result.contexts == result.rrf == [f"rewritten:{query}"]
        assert result.answer == f"{query}|rewritten:{query}"


@pytest.mark.parametrize("route", ["RAG", "DIRECT"])
def test_retrieve_only_never_constructs_generator(route):
    def forbidden():
        raise AssertionError("generator constructed")
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0.0, route))
    retriever = SimpleNamespace(retrieve=lambda query: ([], []))
    result = QueryService(gateway, lambda: retriever, forbidden, forbidden, lambda query: query).run("q", retrieve_only=True)
    assert result.status == "ok"
    assert result.answer is None


def test_gateway_failure_is_safe_and_timed(caplog):
    def fail(query):
        raise RuntimeError("SECRET raw query")
    result = QueryService(gateway=SimpleNamespace(decide=fail)).run("private query")
    assert result.status == "error" and not result.blocked
    assert result.error == "gateway-error"
    assert result.jev_decision_ms >= 0
    assert "SECRET raw query" in caplog.text
    assert result.request_id in caplog.text
    assert "stage=gateway" in caplog.text
    assert any(record.exc_info for record in caplog.records)


def test_untrusted_gateway_error_is_logged_but_result_stays_safe(caplog):
    from src.gateway import GatewayError
    def fail(query):
        raise GatewayError("SECRET")
    result = QueryService(gateway=SimpleNamespace(decide=fail)).run("private")
    assert result.error == "gateway-error"
    assert "SECRET" in caplog.text
    assert any(record.exc_info for record in caplog.records)


def test_request_metrics_are_logged_without_raw_query(caplog):
    import logging
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(1, "DIRECT"))
    with caplog.at_level(logging.INFO, logger="src.query_service"):
        result = QueryService(gateway).run("private text")
    assert result.request_id in caplog.text
    assert "jev_decision_ms=" in caplog.text
    assert "total_request_ms=" in caplog.text
    assert "private text" not in caplog.text


def test_invalid_replacement_provider_decision_fails_closed():
    gateway = SimpleNamespace(decide=lambda query: SimpleNamespace(request_block=0, retrieval_route="UNKNOWN"))
    result = QueryService(gateway=gateway).run("q", retrieve_only=True)
    assert result.status == "error" and not result.blocked


def test_threshold_equality_is_allowed():
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0.5, "DIRECT"))
    result = QueryService(gateway=gateway).run("q", retrieve_only=True)
    assert result.status == "ok" and not result.blocked


def test_downstream_error_has_safe_answer():
    def fail():
        raise RuntimeError("SECRET")
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "DIRECT"))
    result = QueryService(gateway=gateway, direct_generator_factory=fail).run("q")
    assert result.status == "error"
    assert result.error == "generation-error"
    assert result.answer and "SECRET" not in result.answer


@pytest.mark.parametrize("stage", ["retrieval", "generation"])
def test_downstream_failure_logs_original_exception_and_request_id(caplog, stage):
    failure = RuntimeError("embedding connection failed" if stage == "retrieval" else "generator connection failed")
    def fail(*args):
        raise failure
    retriever = SimpleNamespace(retrieve=fail if stage == "retrieval" else lambda query: ([], []))
    generator = SimpleNamespace(generate=fail)
    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))

    result = QueryService(
        gateway=gateway, retriever_factory=lambda: retriever,
        generator_factory=lambda: generator, rewriter=lambda query: query,
    ).run("q")

    assert result.status == "error"
    assert result.error == f"{stage}-error"
    assert str(failure) not in result.answer
    assert str(failure) in caplog.text
    assert result.request_id in caplog.text
    assert f"stage={stage}" in caplog.text
    assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)

@pytest.mark.parametrize("score,route,retrieve_only,nodes", [
    (0.6, "RAG", False, ["gateway", "blocked"]),
    (0.6, "DIRECT", False, ["gateway", "blocked"]),
    (0.5, "DIRECT", False, ["gateway", "direct"]),
    (0, "DIRECT", True, ["gateway"]),
    (0, "UNKNOWN", False, ["gateway"]),
])
def test_all_routes_execute_in_one_graph(monkeypatch, caplog, score, route, retrieve_only, nodes):
    import logging
    from langgraph.pregel import Pregel

    original_stream = Pregel.stream
    invocations, executed, calls = [], [], []

    def capture(self, *args, **kwargs):
        invocations.append(self)
        for update in original_stream(self, *args, **kwargs):
            executed.extend(update)
            yield update

    monkeypatch.setattr(Pregel, "stream", capture)

    def forbidden(*args):
        pytest.fail("downstream RAG component called")

    gateway = SimpleNamespace(decide=lambda query: calls.append(query) or SimpleNamespace(
        request_block=score, retrieval_route=route,
    ))
    direct = SimpleNamespace(generate=lambda query: "direct:" + query)
    with caplog.at_level(logging.INFO, logger="src.query_service"):
        result = QueryService(gateway, forbidden, forbidden, lambda: direct, forbidden).run(
            "original", retrieve_only=retrieve_only,
        )
    assert len(invocations) == 1
    assert executed == nodes
    assert calls == ["original"]
    assert result.status == ("error" if route == "UNKNOWN" else "blocked" if score > 0.5 else "ok")
    if nodes[-1] == "direct":
        assert result.answer == "direct:original"
    assert result.total_request_ms >= result.jev_decision_ms >= 0
    assert sum(record.message.startswith("request_result ") for record in caplog.records) == 1


@pytest.mark.parametrize("failure_kind", ["factory", "decision", "validation"])
def test_gateway_failures_are_terminal_graph_updates(monkeypatch, failure_kind):
    import src.query_service as module
    from langgraph.pregel import Pregel

    updates = []
    original_stream = Pregel.stream

    def capture(self, *args, **kwargs):
        for update in original_stream(self, *args, **kwargs):
            updates.extend(update)
            yield update

    def fail(*args):
        raise RuntimeError("SECRET")

    monkeypatch.setattr(Pregel, "stream", capture)
    monkeypatch.setattr(module, "OpenCodeJevProvider", fail)
    gateway = None if failure_kind == "factory" else SimpleNamespace(decide=(
        fail if failure_kind == "decision" else lambda query: SimpleNamespace(request_block=float("nan"), retrieval_route="DIRECT")
    ))
    result = QueryService(gateway, fail, fail, fail, fail).run("original")
    assert updates == ["gateway"]
    assert result.status == "error" and result.route is None
    assert result.error.startswith("gateway-")
    assert result.total_request_ms >= result.jev_decision_ms >= 0


@pytest.mark.parametrize("route", ["RAG", "DIRECT"])
def test_allowlisted_gateway_error_from_downstream_stays_safe(route):
    from src.gateway import GatewayError

    def fail(*args):
        raise GatewayError("gateway-timeout")

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, route))
    result = QueryService(gateway, fail, fail, fail, lambda query: query).run("q")
    assert result.status == "error" and result.error == "gateway-timeout"

@pytest.mark.parametrize("outcome", ["rag", "direct", "blocked", "gateway-error", "retrieval-error", "generation-error"])
def test_exactly_one_final_metrics_log_for_every_outcome(caplog, outcome):
    import logging

    def fail(*args):
        raise RuntimeError("SECRET")

    gateway = SimpleNamespace(decide=fail if outcome == "gateway-error" else lambda query: GatewayDecision(
        1 if outcome == "blocked" else 0, "DIRECT" if outcome == "direct" else "RAG",
    ))
    retriever = SimpleNamespace(retrieve=fail if outcome == "retrieval-error" else lambda query: ([], []))
    generator = SimpleNamespace(generate=fail if outcome == "generation-error" else lambda *args: "answer")
    with caplog.at_level(logging.INFO, logger="src.query_service"):
        result = QueryService(gateway, lambda: retriever, lambda: generator, lambda: generator, lambda query: query).run("q")
    records = [record for record in caplog.records if record.message.startswith("request_result ")]
    assert len(records) == 1
    assert result.request_id in records[0].message
    assert f"status={result.status}" in records[0].message
    assert result.total_request_ms >= result.jev_decision_ms >= 0


def test_database_error_returns_safe_database_error_and_logs_target_without_password(monkeypatch, caplog):
    import logging
    import psycopg
    import src.query_service as module

    monkeypatch.setattr(
        module,
        "settings",
        replace(
            module.settings,
            db_host="db.internal",
            db_port=5433,
            db_name="ragdb",
            chunks_table="chunks_v2",
            db_password="super-secret-db-password",
        ),
    )

    def fail_retrieve(query):
        raise psycopg.OperationalError("connection refused")

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))
    retriever = SimpleNamespace(retrieve=fail_retrieve)
    with caplog.at_level(logging.ERROR, logger="src.query_service"):
        result = QueryService(
            gateway, lambda: retriever, rewriter=lambda query: query,
        ).run("original")

    assert result.status == "error"
    assert result.error == "database-error"
    assert "connection refused" not in result.answer
    assert "super-secret-db-password" not in result.answer
    assert result.request_id in caplog.text
    assert "host=db.internal" in caplog.text
    assert "port=5433" in caplog.text
    assert "db=ragdb" in caplog.text
    assert "table=chunks_v2" in caplog.text
    assert "super-secret-db-password" not in caplog.text


def test_bge_reranker_error_becomes_retrieval_error_not_gateway():
    def fail_retrieve(query):
        raise RuntimeError("reranker-error")

    gateway = SimpleNamespace(decide=lambda query: GatewayDecision(0, "RAG"))
    retriever = SimpleNamespace(retrieve=fail_retrieve)
    result = QueryService(
        gateway, lambda: retriever, rewriter=lambda query: query,
    ).run("original")

    assert result.status == "error"
    assert result.error == "retrieval-error"
    assert not result.error.startswith("gateway-")
