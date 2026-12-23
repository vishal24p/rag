"""Smoke test: config builds a DB URL from a synthetic env."""
from __future__ import annotations

import os

import pytest


def test_settings_db_url(monkeypatch):
    monkeypatch.setenv("DB_HOST", "localhost")
    monkeypatch.setenv("DB_PORT", "56432")
    monkeypatch.setenv("DB_NAME", "rag")
    monkeypatch.setenv("DB_USER", "rag")
    monkeypatch.setenv("DB_PASSWORD", "secret")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text-v2-moe")

    # Drop the lazy-loaded singleton
    import importlib
    import src.config as cfg_mod
    importlib.reload(cfg_mod)
    s = cfg_mod.Settings()
    assert s.db_url == "postgresql://rag:secret@localhost:56432/rag"


def test_settings_jev_rerank_prompt_path_is_configurable(monkeypatch):
    import importlib
    import src.config as cfg_mod

    monkeypatch.setenv("JEV_RERANK_PROMPT_PATH", "custom/relevance.md")
    importlib.reload(cfg_mod)
    assert cfg_mod.Settings().jev_rerank_prompt_path == "custom/relevance.md"


def test_settings_jev_rerank_prompt_path_default(monkeypatch):
    import importlib
    import src.config as cfg_mod
    from pathlib import Path

    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: False if path.name == ".env" else original_exists(path))

    monkeypatch.delenv("JEV_RERANK_PROMPT_PATH", raising=False)
    importlib.reload(cfg_mod)
    assert cfg_mod.Settings().jev_rerank_prompt_path == "prompts/jev_reranker.md"
    assert not hasattr(cfg_mod.Settings(), "rerank_use_softmax")
    assert not hasattr(cfg_mod.Settings(), "rerank_model")


def test_settings_retrieval_limits_are_configurable(monkeypatch):
    import importlib
    import src.config as cfg_mod

    monkeypatch.setenv("DENSE_TOP_K", "7")
    monkeypatch.setenv("SPARSE_TOP_K", "9")
    monkeypatch.setenv("RRF_TOP_N", "4")
    monkeypatch.setenv("RERANK_TOP_N", "2")
    monkeypatch.setenv("RERANKER_MODEL", "test/custom-reranker")
    importlib.reload(cfg_mod)

    configured = cfg_mod.Settings()
    assert configured.dense_top_k == 7
    assert configured.sparse_top_k == 9
    assert configured.rrf_top_n == 4
    assert configured.rerank_top_n == 2
    assert configured.reranker_model == "test/custom-reranker"
    assert not hasattr(configured, "rerank_candidates")


def test_jev_settings_validate_numeric_ranges():
    import pytest
    from src.config import Settings
    for threshold in (-1, 2, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Settings(jev_block_threshold=threshold)
    for timeout in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Settings(jev_timeout_seconds=timeout)
    assert not hasattr(Settings(), "guard_model")
    assert not hasattr(Settings(), "guard_enabled")

@pytest.mark.parametrize("selected,name,url,key,model,limit", [
    ("1", "OpenCode", "https://open.test", "open-key", "jev-test", 32),
    ("2", "Get Jev AI", "https://jev.test", "jev-key", None, 20),
])
def test_shared_provider_selection(selected, name, url, key, model, limit):
    from src.config import Settings
    configured = Settings(jev_provider=selected, jev_api_key="open-key", jev_api_url="https://open.test", jev_model="jev-test", getjevai_api_key="jev-key", getjevai_api_url="https://jev.test")
    assert configured.jev_api == {"name": name, "api_url": url, "api_key": key, "model": model, "max_questions": limit}
    assert not hasattr(configured, "laya_model_path")


def test_provider_default_and_invalid_selector():
    from src.config import Settings
    import pytest
    for selected in ("0", "3", "", "anything"):
        with pytest.raises(ValueError):
            Settings(jev_provider=selected)


@pytest.mark.parametrize("raw,expected", [
    (None, True), ("true", True), ("TRUE", True), ("TrUe", True),
    ("false", False), ("FALSE", False), ("FaLsE", False),
])
def test_jev_routing_environment_setting(monkeypatch, raw, expected):
    import importlib
    from pathlib import Path
    import src.config as cfg_mod

    original_exists = Path.exists
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "exists", lambda path: False if path.name == ".env" else original_exists(path))
            if raw is None:
                patch.delenv("JEV_ROUTING_ENABLED", raising=False)
            else:
                patch.setenv("JEV_ROUTING_ENABLED", raw)
            importlib.reload(cfg_mod)
            assert cfg_mod.Settings().jev_routing_enabled is expected
    finally:
        importlib.reload(cfg_mod)


@pytest.mark.parametrize("raw", ["", "0", "1", "yes", "no", "off", "on", "invalid"])
def test_jev_routing_rejects_invalid_environment_setting(monkeypatch, raw):
    import importlib
    import src.config as cfg_mod

    try:
        with monkeypatch.context() as patch:
            patch.setenv("JEV_ROUTING_ENABLED", raw)
            with pytest.raises(ValueError, match="JEV_ROUTING_ENABLED must be true or false"):
                importlib.reload(cfg_mod)
    finally:
        importlib.reload(cfg_mod)


def test_db_connect_timeout_configurable_and_rejects_nonpositive(monkeypatch):
    import importlib
    from pathlib import Path
    import src.config as cfg_mod

    original_exists = Path.exists
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "exists", lambda path: False if path.name == ".env" else original_exists(path))
            patch.delenv("DB_CONNECT_TIMEOUT", raising=False)
            importlib.reload(cfg_mod)
            assert cfg_mod.Settings().db_connect_timeout == 5

            patch.setenv("DB_CONNECT_TIMEOUT", "12")
            importlib.reload(cfg_mod)
            assert cfg_mod.Settings().db_connect_timeout == 12

            for invalid in ("0", "-1"):
                patch.setenv("DB_CONNECT_TIMEOUT", invalid)
                with pytest.raises(ValueError, match="DB_CONNECT_TIMEOUT must be positive"):
                    importlib.reload(cfg_mod)
    finally:
        importlib.reload(cfg_mod)

    for invalid_int in (0, -1):
        with pytest.raises(ValueError, match="DB_CONNECT_TIMEOUT must be positive"):
            cfg_mod.Settings(db_connect_timeout=invalid_int)


@pytest.mark.parametrize("field_name,env_name", [
    ("db_host", "DB_HOST"),
    ("db_name", "DB_NAME"),
    ("db_user", "DB_USER"),
    ("chunks_table", "CHUNKS_TABLE"),
])
@pytest.mark.parametrize("blank_value", ["", "   "])
def test_validate_db_config_rejects_empty_required_settings(field_name, env_name, blank_value):
    from src.config import Settings, validate_db_config

    kwargs = {
        "db_host": "localhost",
        "db_name": "rag",
        "db_user": "rag",
        "db_password": "super-secret-password",
        "chunks_table": "chunks",
    }
    kwargs[field_name] = blank_value
    cfg = Settings(**kwargs)

    with pytest.raises(ValueError, match=env_name) as exc_info:
        validate_db_config(cfg)
    assert "super-secret-password" not in str(exc_info.value)


@pytest.mark.parametrize("bad_table", [
    "chunks; DROP TABLE chunks",
    "1chunks",
    "public.chunks",
    "chunks-v2",
    " chunks",
    "chunks ",
])
def test_validate_db_config_rejects_unsafe_chunks_table(bad_table):
    from src.config import Settings, validate_db_config

    cfg = Settings(
        db_host="localhost",
        db_name="rag",
        db_user="rag",
        db_password="super-secret-password",
        chunks_table=bad_table,
    )
    with pytest.raises(ValueError, match="Invalid CHUNKS_TABLE"):
        validate_db_config(cfg)


def test_validate_db_config_accepts_valid_settings():
    from src.config import Settings, validate_db_config

    cfg = Settings(
        db_host="postgres",
        db_name="rag_db",
        db_user="rag_user",
        db_password="",
        chunks_table="chunks_v2",
    )
    assert validate_db_config(cfg) is cfg
