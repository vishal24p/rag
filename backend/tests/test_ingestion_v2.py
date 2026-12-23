import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.ingestion_v2 import index_chunks


def write_records(tmp_path, *records):
    path = tmp_path / "chunks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return path


def test_read_chunks_preserves_saved_text_and_indexes(tmp_path):
    rows = [
        {"source": "a.md", "chunk_index": 0, "text": " section\r\nbody "},
        {"source": "b.md", "chunk_index": 1, "text": "other", "file_chunk_index": 0},
    ]
    assert index_chunks.read_chunks(write_records(tmp_path, *rows)) == rows


@pytest.mark.parametrize("content", [
    "",
    "{bad json}\n",
    '{"chunk_index":0,"text":"x"}\n',
    '{"source":"x","chunk_index":0,"text":" "}\n',
    '{"source":"x","chunk_index":true,"text":"x"}\n',
    '{"source":"x","chunk_index":1,"text":"x"}\n',
    '{"source":"x","chunk_index":0,"text":"x"}\n{"source":"y","chunk_index":0,"text":"y"}\n',
])
def test_read_chunks_rejects_invalid_jsonl(tmp_path, content):
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        index_chunks.read_chunks(path)


def test_embed_rows_batches_exact_text_without_truncation(monkeypatch):
    rows = [{"source": "a.md", "chunk_index": i, "text": f" text {i} "}
            for i in range(33)]
    vector = [0.125] * 1024
    client = Mock()
    client.embed.side_effect = [
        SimpleNamespace(embeddings=[vector] * 32),
        SimpleNamespace(embeddings=[vector]),
    ]
    monkeypatch.setattr(index_chunks, "Client", Mock(return_value=client))

    stored = index_chunks.embed_rows(rows, base_url="http://localhost:11434")

    assert [call.kwargs["input"] for call in client.embed.call_args_list] == [
        [row["text"] for row in rows[:32]], [rows[-1]["text"]],
    ]
    assert all(call.kwargs["truncate"] is False and call.kwargs["model"] == "bge-m3"
               for call in client.embed.call_args_list)
    assert stored[-1] == {
        "document_id": "a.md", "chunk_index": 32,
        "content": rows[-1]["text"], "embedding": vector,
    }


@pytest.mark.parametrize("vectors", [[], [[0.1]], [[float("nan")] * 1024]])
def test_embed_rows_rejects_bad_vectors(monkeypatch, vectors):
    client = Mock()
    client.embed.return_value = SimpleNamespace(embeddings=vectors)
    monkeypatch.setattr(index_chunks, "Client", Mock(return_value=client))
    with pytest.raises(ValueError):
        index_chunks.embed_rows([{"source": "a.md", "chunk_index": 0, "text": "a"}],
                                base_url="http://localhost:11434")


@pytest.fixture
def fake_target(monkeypatch):
    cfg = SimpleNamespace(db_name="langchain_rag", chunks_table="chunks",
                          embed_model="bge-m3", db_url="unused",
                          embed_base_url="unused", db_connect_timeout=1)
    monkeypatch.setattr(index_chunks, "validate_db_config", lambda: cfg)
    monkeypatch.setattr(index_chunks, "EXPECTED_CHUNKS", 1)
    monkeypatch.setattr(index_chunks, "EXPECTED_SOURCES", 1)
    conn = Mock()
    conn.__enter__ = Mock(return_value=conn)
    conn.__exit__ = Mock(return_value=False)
    cursor = Mock()
    conn.cursor.return_value = cursor
    cursor.__enter__ = Mock(return_value=cursor)
    cursor.__exit__ = Mock(return_value=False)
    cursor.fetchone.return_value = ("langchain_rag", "vector(1024)")
    monkeypatch.setattr(index_chunks, "connect", Mock(return_value=conn))
    return cfg, cursor


def test_main_rejects_a_valid_but_incomplete_corpus(tmp_path, monkeypatch):
    rows = [{"source": "a.md", "chunk_index": i, "text": "body"} for i in range(742)]
    path = write_records(tmp_path, *rows)
    config = Mock()
    monkeypatch.setattr(index_chunks, "validate_db_config", config)
    assert index_chunks.main(["--file", str(path)]) == 1
    config.assert_not_called()


def test_main_writes_only_after_embedding(tmp_path, monkeypatch, fake_target):
    row = {"source": "a.md", "chunk_index": 0, "text": "body"}
    path = write_records(tmp_path, row)
    store = Mock()
    store.insert_chunks_many.return_value = [34]
    monkeypatch.setattr(index_chunks, "PostgresStore", Mock(return_value=store))
    embedded = [{"document_id": "a.md", "chunk_index": 0, "content": "body",
                 "embedding": [0.1] * 1024}]
    embed = Mock(side_effect=[ValueError("embedding rejected"), embedded])
    monkeypatch.setattr(index_chunks, "embed_rows", embed)
    assert index_chunks.main(["--file", str(path)]) == 1
    store.insert_chunks_many.assert_not_called()
    assert index_chunks.main(["--file", str(path)]) == 0
    store.insert_chunks_many.assert_called_once_with(embedded, require_empty=True)
    embed.assert_called_with([row], base_url="unused")


@pytest.mark.parametrize(("db_name", "actual"), [
    ("other", ("langchain_rag", "vector(1024)")),
    ("langchain_rag", ("other", "vector(1024)")),
    ("langchain_rag", ("langchain_rag", None)),
    ("langchain_rag", ("langchain_rag", "vector(768)")),
])
def test_main_rejects_wrong_target_before_embedding(tmp_path, monkeypatch, fake_target, db_name, actual):
    cfg, cursor = fake_target
    cfg.db_name = db_name
    cursor.fetchone.return_value = actual
    embed = Mock()
    monkeypatch.setattr(index_chunks, "embed_rows", embed)
    path = write_records(tmp_path, {"source": "a.md", "chunk_index": 0, "text": "body"})
    assert index_chunks.main(["--file", str(path)]) == 1
    embed.assert_not_called()
