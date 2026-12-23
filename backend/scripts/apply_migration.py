r"""Apply migrations/001_init.sql using psycopg (no psql needed).

The HNSW index needs the embedding column dim to be known. We probe the dim
once by calling the configured Ollama embed model on a short string before
running the migration.

Usage (Windows PowerShell, venv active):
    $env:PYTHONPATH = "C:\Users\visha\rag"
    python scripts\apply_migration.py
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings, validate_db_config  # noqa: E402  # diff-guard-ok: direct script execution adds backend to sys.path before local imports
from src.logging_setup import setup_logging  # noqa: E402  # diff-guard-ok: direct script execution adds backend to sys.path before local imports

log = logging.getLogger("apply_migration")


def probe_embedding_dim() -> int | None:
    """Return the embedding dim of the configured model, or None on failure."""
    try:
        from src.embeddings.embedder import Embedder

        emb = Embedder()
        vec = emb.embed_chunk("dimension probe")
        return len(vec)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not reach Ollama at %s: %s", settings.embed_base_url, exc)
        return None


def render_migration(dim: int | None) -> str:
    sql_path = Path(__file__).parent.parent / "src" / "db" / "migrations" / "001_init.sql"
    sql = sql_path.read_text(encoding="utf-8")

    if dim is not None:
        sql = sql.replace("embedding    vector,", f"embedding    vector({dim}),   -- dim probed from Ollama")
    else:
        sql = re.sub(
            r"CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw.*?;\n",
            "-- HNSW index skipped (no dim available; dense search still works brute-force)\n",
            sql,
            flags=re.DOTALL,
        )
    return sql


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply database schema migration 001_init.sql.")
    parser.add_argument(
        "--allow-no-hnsw",
        action="store_true",
        help="Proceed without probing Ollama embedding dimension (skips HNSW index creation).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = _parse_args(argv)

    try:
        cfg = validate_db_config(settings)
    except ValueError as exc:
        log.error("invalid database config: %s", exc)
        return 1

    log.info("probing embedding dimension from Ollama url=%s model=%s", cfg.embed_base_url, cfg.embed_model)
    dim = probe_embedding_dim()
    if dim is None:
        if not args.allow_no_hnsw:
            log.error(
                "could not probe embedding dimension from Ollama at %s for model=%s; "
                "re-run with --allow-no-hnsw to skip HNSW index creation",
                cfg.embed_base_url,
                cfg.embed_model,
            )
            return 1
        log.warning("proceeding without embedding dimension; HNSW index will be skipped")
    else:
        log.info("probed embedding dim=%d", dim)

    sql = render_migration(dim)
    log.info("applying migration host=%s port=%s db=%s", cfg.db_host, cfg.db_port, cfg.db_name)

    try:
        # Drop any stale BM25 index from earlier (pre-fix) migrations.
        # CREATE INDEX IF NOT EXISTS would silently skip the recreation.
        with psycopg.connect(cfg.db_url, autocommit=True, connect_timeout=cfg.db_connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute("DROP INDEX IF EXISTS chunks_bm25;")

        with psycopg.connect(cfg.db_url, autocommit=True, connect_timeout=cfg.db_connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
    except psycopg.Error:
        log.exception("migration failed host=%s port=%s db=%s", cfg.db_host, cfg.db_port, cfg.db_name)
        return 1

    log.info("migration complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
