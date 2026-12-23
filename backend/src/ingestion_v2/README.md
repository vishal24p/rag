# LangChain ingestion v2

Ingestion v2 takes the prepared LangChain documentation chunks, sends their text to `bge-m3` in Ollama, and stores the text and vectors in ParadeDB. The existing chunk boundaries and global IDs become the input to indexing.

## Database

| Item | Value |
| --- | --- |
| Docker container | `rag-db` |
| Database engine | ParadeDB, based on PostgreSQL |
| Database name | `langchain_rag` |
| Host port | `56432` |
| Table | `chunks` |
| Embedding model | `bge-m3` |
| Verified vector dimension | 1,024 |

These settings describe the development index. Use a dedicated empty `langchain_rag.chunks` table for a new import.

## How the chunks were prepared

1. We started with 45 LangChain Core Markdown pages and stripped the repeated Documentation Index banner.
2. We split on Markdown section boundaries, kept fenced code and diagrams intact, and split long prose within sections. We removed repeated display markup and terminal website footers. Ten title-only chunks were excluded once their following chunks had been verified to preserve the relevant heading.
3. We assigned one global `chunk_index` sequence from `0` through `742`. The separate `file_chunk_index` records the position within each source file. Headings and text remain in the prepared JSONL.
4. We counted all 743 inputs using the downloaded BGE-M3 tokenizer. The longest chunk was 1,545 tokens. Ollama accepted that exact chunk with `truncate=false` and returned one 1,024-dimensional vector.

A fresh clone needs the prepared `langchain-core-chunks-index-ready.jsonl` from the project maintainer. The import expects the complete export of 743 chunks from 45 source files. Save it at `docs/langchain-core-chunks-index-ready.jsonl` or pass its location with `--file`. Raw Markdown and partial exports cannot be used as input.

## Ingestion steps

1. Validate the prepared JSONL before making any embedding or database writes. Check for 743 chunks from 45 source files, nonblank source and text fields, and the global ID sequence.
2. Create the `langchain_rag` database, probe `bge-m3` for 1,024 dimensions, and use the existing migration to create its empty `chunks` table.
3. Embed only each record's `text` field with `truncate=false`. Match one finite vector to each input and verify its dimension before writing rows.
4. Store `source` as `document_id`, retain the global `chunk_index`, and store `text` as `content` alongside its vector. The JSONL remains the reference for `heading_path` and `file_chunk_index`.
5. Verify 743 rows, 45 document IDs, distinct global indexes `0–742`, and vectors with 1,024 dimensions. Verify that a repeated run refuses to append a duplicate batch.

## Run after database setup

Create `langchain_rag` and apply the migration with `bge-m3` selected before running the ingestion command. From `backend/` in PowerShell:

```powershell
$env:DB_NAME = "langchain_rag"
$env:CHUNKS_TABLE = "chunks"
$env:EMBED_MODEL = "bge-m3"
..\.venv\Scripts\python.exe -m src.ingestion_v2.index_chunks --file ..\docs\langchain-core-chunks-index-ready.jsonl
```

The CLI checks for `langchain_rag.chunks` with an `embedding vector(1024)` column before requesting embeddings. It uses the Ollama client to send the saved text with `truncate=false`. The write transaction locks the table, checks that it is empty, and inserts the complete corpus.

## Verified index

The ingestion run stored **743 chunks from 45 source files** with global IDs **0–742**. A read-only comparison matched every stored source path, chunk ID, and text field to the prepared JSONL. Every stored vector had **1,024 dimensions**, and the BM25 and HNSW indexes were ready. Duplicate-load prevention was tested offline.
