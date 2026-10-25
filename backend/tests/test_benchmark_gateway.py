from scripts.benchmark_gateway import summarize


def test_summary_excludes_warmup_and_separates_failures_and_routes():
    records = [
        dict(phase="warmup", route="RAG", status="ok", jev_decision_ms=999, total_request_ms=9999),
        dict(phase="measured", route="RAG", status="ok", jev_decision_ms=10, total_request_ms=100),
        dict(phase="measured", route="RAG", status="ok", jev_decision_ms=20, total_request_ms=200),
        dict(phase="measured", route="DIRECT", status="ok", jev_decision_ms=5, total_request_ms=40),
        dict(phase="measured", route=None, status="error", jev_decision_ms=None, total_request_ms=1),
    ]
    summaries = {(row["route"], row["status"]): row for row in summarize(records)}
    assert summaries[("RAG", "ok")]["count"] == 2
    assert summaries[("RAG", "ok")]["total_request_ms"] == {"median": 150, "p95": 200}
    assert summaries[("DIRECT", "ok")]["count"] == 1
    assert "jev_decision_ms" not in summaries[(None, "error")]


def test_summary_separates_startup_from_warm_requests():
    records = [
        dict(phase="startup", route="RAG", status="ok", jev_decision_ms=30, total_request_ms=1000),
        dict(phase="measured", route="RAG", status="ok", jev_decision_ms=10, total_request_ms=100),
    ]
    summaries = {row["phase"]: row for row in summarize(records)}
    assert summaries["startup"]["total_request_ms"]["median"] == 1000
    assert summaries["measured"]["total_request_ms"]["median"] == 100


def test_benchmark_records_selected_provider(monkeypatch, tmp_path):
    from dataclasses import replace
    import json
    from types import SimpleNamespace
    import scripts.benchmark_gateway as module
    from src.query_service import QueryResult

    monkeypatch.setattr(module, "settings", replace(
        module.settings, jev_provider="2", getjevai_api_key="test-key",
    ))
    result = QueryResult("test-request", "q", route="DIRECT", answer="answer")
    monkeypatch.setattr(module, "QueryService", lambda **kwargs: SimpleNamespace(run=lambda query: result))
    monkeypatch.setattr(module, "setup_logging", lambda: None)
    output = tmp_path / "benchmark.jsonl"
    monkeypatch.setattr(module.sys, "argv", ["benchmark", "--repeat", "1", "--warmup", "0", "--output", str(output)])

    assert module.main() == 0

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3
    assert all(record["jev_provider"] == "Get Jev AI" for record in records)
    assert all(record["jev_model"] == "typesafe/jev-1.13" for record in records)
