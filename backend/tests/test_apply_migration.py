from __future__ import annotations

import logging
from dataclasses import replace

import psycopg
import pytest

from scripts import apply_migration
from src.config import Settings


def _valid_settings(**overrides) -> Settings:
    base = Settings(
        db_host="localhost",
        db_port=5432,
        db_name="rag",
        db_user="rag",
        db_password="secret_db_password",
        db_connect_timeout=7,
        chunks_table="chunks",
        embed_base_url="http://ollama.local:11434",
        embed_model="nomic-embed-text-v2-moe",
    )
    return replace(base, **overrides) if overrides else base


def _install_fake_postgres(monkeypatch):
    connect_calls: list[tuple[tuple, dict]] = []
    executed_sql: list[str] = []

    class FakeCursor:
        def execute(self, sql):
            executed_sql.append(sql)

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

    def fake_connect(*args, **kwargs):
        connect_calls.append((args, kwargs))
        return FakeConnection()

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    return connect_calls, executed_sql


@pytest.fixture(autouse=True)
def _stub_setup_logging(monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(apply_migration, "setup_logging", lambda: calls.append(True) or logging.getLogger())
    return calls


def test_main_exits_1_when_db_config_invalid(monkeypatch, caplog, _stub_setup_logging):
    monkeypatch.setattr(apply_migration, "settings", _valid_settings(db_host=""))
    monkeypatch.setattr(
        apply_migration,
        "probe_embedding_dim",
        lambda: (_ for _ in ()).throw(AssertionError("Ollama probe must not run")),
    )
    monkeypatch.setattr(
        psycopg,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Postgres must not be called")),
    )

    with caplog.at_level(logging.INFO):
        rc = apply_migration.main([])

    assert rc == 1
    assert _stub_setup_logging == [True]
    assert "invalid database config" in caplog.text.lower()


def test_main_exits_1_when_ollama_probe_fails_without_flag(monkeypatch, caplog):
    cfg = _valid_settings()
    monkeypatch.setattr(apply_migration, "settings", cfg)
    monkeypatch.setattr(apply_migration, "probe_embedding_dim", lambda: None)
    monkeypatch.setattr(
        psycopg,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Postgres must not be called")),
    )

    with caplog.at_level(logging.INFO):
        rc = apply_migration.main([])

    assert rc == 1
    assert cfg.embed_base_url in caplog.text
    assert cfg.embed_model in caplog.text
    assert "--allow-no-hnsw" in caplog.text


def test_main_allow_no_hnsw_proceeds_without_hnsw_index(monkeypatch, caplog):
    cfg = _valid_settings()
    monkeypatch.setattr(apply_migration, "settings", cfg)
    monkeypatch.setattr(apply_migration, "probe_embedding_dim", lambda: None)
    connect_calls, executed_sql = _install_fake_postgres(monkeypatch)

    with caplog.at_level(logging.INFO):
        rc = apply_migration.main(["--allow-no-hnsw"])

    assert rc == 0
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)
    assert len(connect_calls) == 2
    assert all(call_kwargs.get("connect_timeout") == 7 for _, call_kwargs in connect_calls)
    assert executed_sql[0] == "DROP INDEX IF EXISTS chunks_bm25;"
    assert "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw" not in executed_sql[1]
    assert "HNSW index skipped" in executed_sql[1]


def test_main_exits_1_and_logs_db_context_on_operational_error(monkeypatch, caplog):
    cfg = _valid_settings()
    monkeypatch.setattr(apply_migration, "settings", cfg)
    monkeypatch.setattr(apply_migration, "probe_embedding_dim", lambda: 768)

    def fail_connect(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", fail_connect)

    with caplog.at_level(logging.INFO):
        rc = apply_migration.main([])

    assert rc == 1
    assert "host=localhost" in caplog.text
    assert "port=5432" in caplog.text
    assert "db=rag" in caplog.text


def test_main_exits_0_with_probed_dim_and_executes_vector_migration(monkeypatch):
    cfg = _valid_settings()
    monkeypatch.setattr(apply_migration, "settings", cfg)
    monkeypatch.setattr(apply_migration, "probe_embedding_dim", lambda: 768)
    connect_calls, executed_sql = _install_fake_postgres(monkeypatch)

    rc = apply_migration.main([])

    assert rc == 0
    assert len(connect_calls) == 2
    assert all(call_kwargs.get("connect_timeout") == 7 for _, call_kwargs in connect_calls)
    assert executed_sql[0] == "DROP INDEX IF EXISTS chunks_bm25;"
    assert "vector(768)" in executed_sql[1]
    assert "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw" in executed_sql[1]


def test_probe_embedding_dim_logs_warning_on_failure(monkeypatch, caplog, capsys):
    import src.embeddings.embedder as embedder_mod

    monkeypatch.setattr(apply_migration, "settings", _valid_settings())
    monkeypatch.setattr(
        embedder_mod,
        "Embedder",
        lambda: (_ for _ in ()).throw(RuntimeError("ollama offline")),
    )

    with caplog.at_level(logging.WARNING):
        dim = apply_migration.probe_embedding_dim()

    assert dim is None
    assert "http://ollama.local:11434" in caplog.text
    assert capsys.readouterr().out == ""
