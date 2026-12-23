"""Import prepared LangChain chunks without splitting their text again."""

import argparse
import json
import math
import sys
from pathlib import Path

import httpx
import psycopg
from ollama import Client, ResponseError
from psycopg import connect

from src.config import validate_db_config
from src.storage.postgres_store import PostgresStore

DATABASE = "langchain_rag"
TABLE = "chunks"
MODEL = "bge-m3"
DIMENSIONS = 1024
EMBED_BATCH_SIZE = 32
EXPECTED_CHUNKS = 743
EXPECTED_SOURCES = 45


def read_chunks(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{index + 1}: invalid JSON") from exc
            if (
                not isinstance(row, dict)
                or type(row.get("chunk_index")) is not int
                or row["chunk_index"] != index
                or any(not isinstance(row.get(key), str) or not row[key].strip()
                       for key in ("source", "text"))
            ):
                raise ValueError(
                    f"{path}:{index + 1}: expected chunk_index={index} and nonblank source and text"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no chunks")
    return rows


def embed_rows(rows: list[dict], *, base_url: str) -> list[dict]:
    client = Client(host=base_url, timeout=120.0)
    items = []
    for start in range(0, len(rows), EMBED_BATCH_SIZE):
        batch = rows[start:start + EMBED_BATCH_SIZE]
        try:
            vectors = client.embed(
                model=MODEL, input=[row["text"] for row in batch], truncate=False
            ).embeddings
        except (ResponseError, httpx.HTTPError, ConnectionError) as exc:
            status = exc.status_code if isinstance(exc, ResponseError) else type(exc).__name__
            raise ValueError(
                f"Ollama rejected chunks {batch[0]['chunk_index']} through "
                f"{batch[-1]['chunk_index']} ({status})"
            ) from exc
        if len(vectors) != len(batch):
            raise ValueError(f"Ollama returned {len(vectors)} vectors for {len(batch)} chunks")
        for row, vector in zip(batch, vectors, strict=True):
            if len(vector) != DIMENSIONS or not all(math.isfinite(value) for value in vector):
                raise ValueError(f"Chunk {row['chunk_index']} needs a finite {DIMENSIONS}-dimensional vector")
            items.append({
                "document_id": row["source"],
                "chunk_index": row["chunk_index"],
                "content": row["text"],
                "embedding": vector,
            })
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="Prepared LangChain chunk JSONL")
    args = parser.parse_args(argv)

    try:
        rows = read_chunks(args.file)
        sources = len({row["source"] for row in rows})
        if (len(rows), sources) != (EXPECTED_CHUNKS, EXPECTED_SOURCES):
            raise ValueError(
                f"Expected {EXPECTED_CHUNKS} chunks from {EXPECTED_SOURCES} files, "
                f"got {len(rows)} chunks from {sources} files"
            )
        cfg = validate_db_config()
        if (cfg.db_name, cfg.chunks_table, cfg.embed_model) != (DATABASE, TABLE, MODEL):
            raise ValueError(f"Set DB_NAME={DATABASE}, CHUNKS_TABLE={TABLE}, and EMBED_MODEL={MODEL}")

        with connect(cfg.db_url, connect_timeout=cfg.db_connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT current_database(), (
                        SELECT format_type(atttypid, atttypmod)
                        FROM pg_attribute
                        WHERE attrelid = to_regclass(%s)
                          AND attname = 'embedding' AND NOT attisdropped
                    )
                    """,
                    (TABLE,),
                )
                if cur.fetchone() != (DATABASE, f"vector({DIMENSIONS})"):
                    raise ValueError(f"Expected {DATABASE}.{TABLE} with embedding vector({DIMENSIONS})")

        items = embed_rows(rows, base_url=cfg.embed_base_url)
        ids = PostgresStore(cfg.db_url, table=TABLE).insert_chunks_many(items, require_empty=True)
    except psycopg.Error as exc:
        print(f"Database failure during ingestion ({type(exc).__name__}).", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print(f"Indexed {len(ids)} chunks into {DATABASE}.{TABLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
