# RAG over LangChain Core Docs

Hybrid (BM25 + pgvector) RAG with a Jev request gateway through OpenCode Zen or Get Jev AI. React chat calls a thin FastAPI adapter; the configured OpenAI-compatible chat model generates grounded RAG answers and DIRECT answers. The gateway requires the selected provider API key.

![RAG chat demo](assets/current-demo.gif)

## Stack

| Layer | Tool |
|---|---|
| Database + Index | ParadeDB (pgvector + BM25) |
| Embeddings | `bge-m3` via Ollama |
| Ingestion | Prepared LangChain Core chunks |
| Hybrid Fusion | RRF (Reciprocal Rank Fusion, k=60) |
| Reranker | Local BGE cross-encoder (default `BAAI/bge-reranker-v2-m3`) |
| Generator | LangChain `ChatOpenAI` with the configured generation endpoint |
| Request Gateway | Jev through OpenCode Zen or Get Jev AI: `request_block` + `retrieval_route` in one request |
| Eval | RAGAS (faithfulness, answer relevancy, context precision) |
| API | FastAPI |
| UI | React + TypeScript + Vite |

## Architecture

### Current -- Jev gateway

![Current architecture: Jev routing and hybrid retrieval](assets/current-architecture.png)

Jev evaluates the original query before downstream processing. A block stops the request; RAG retains the existing rewrite/retrieval/generation path; DIRECT uses the same cached generation client with its own prompt. QueryService compiles one stateless LangGraph per service: gateway selects blocked refusal, DIRECT generation, or RAG rewrite/retrieval/generation. Gateway failures terminate safely. Retrieve-only requests stop after RAG retrieval or immediately after a DIRECT decision. Each request streams fresh state into its existing QueryResult, preserving partial results, safe errors, request IDs and timings; there is no checkpointing or conversation memory.

```text
React -> FastAPI -> QueryService -> Jev (request_block + retrieval_route)
        |-- blocked -> safe refusal
        |-- RAG -> rewrite -> Dense + BM25 -> RRF -> BGE rerank -> RAG generator
        `-- DIRECT -> same generation client + direct prompt
```

Timeouts, invalid responses and provider failures stop the request with a service error. The gateway sends Jev the original query and a short KB scope description. On the RAG route, the local BGE model scores the rewritten query against each retrieved chunk. The generator then receives the highest-scoring chunks.

## Getting started

### Prerequisites

- **Python 3.11+** in a virtualenv (`python -m venv .venv`).
  - Install Python packages with `pip install -r backend/requirements.txt` from the repository root. See
    [`requirements.md`](backend/requirements.md) for the package inventory and
    non-Python prerequisites.
- **Ollama embeddings** use `EMBED_PROVIDER=ollama`, `EMBED_BASE_URL` and `EMBED_MODEL` for ingestion, retrieval and evaluation. Pull the configured model with `ollama pull bge-m3` when using the default. Keeping the existing embedding model preserves indexed vectors.
- **Chat models** use three independent groups in `backend/.env`. Set `GEN_*` for RAG and direct answers, `QUERY_REWRITE_*` for retrieval query rewriting, and `JUDGE_*` for RAGAS evaluation. Each group has `PROVIDER=openai_compatible`, `BASE_URL` (defaults to `https://openrouter.ai/api/v1`), `API_KEY` and `MODEL`. Supply the key and model ID accepted by each endpoint. For OpenRouter, use the OpenRouter model ID. Set `QUERY_REWRITE_ENABLED=false` to skip rewriting.
- **ParadeDB** (Postgres with the `vector` and `pg_search` extensions), listening
  on the port set in `.env` (default `56432`). Stand up ParadeDB yourself
  (Docker image `paradedb/paradedb`) and ensure the extensions are available.
- **Corpus**: obtain the prepared LangChain Core JSONL from the project maintainer. Follow the [ingestion v2 guide](backend/src/ingestion_v2/README.md) to create and populate the index.
- **`.env`**: copy `backend/.env.example` to `backend/.env` and set `DB_PASSWORD` and the selected Jev provider API key (and adjust
  `DB_*` / model names as needed). `.env` is gitignored.

### Install and start

```powershell
# From the repository root. An existing virtualenv and populated database can be reused.
uv pip install --python .venv\Scripts\python.exe -r backend\requirements.txt

# Create the langchain_rag database first. Run the migration for a new database.
.\.venv\Scripts\python.exe backend\scripts\apply_migration.py

# From backend/, import the prepared JSONL into the empty table.
cd backend
..\.venv\Scripts\python.exe -m src.ingestion_v2.index_chunks --file ..\docs\langchain-core-chunks-index-ready.jsonl
cd ..

# Terminal 1: FastAPI
.\.venv\Scripts\python.exe -m uvicorn src.api:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2: React
cd frontend
npm install
npm run dev
```

The install command uses `uv`, which works with a virtualenv that has no `pip` module. A conventional pip-enabled virtualenv can instead use `.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt`.

Open http://127.0.0.1:5173. Node 22.18+ is required for frontend tests. Vite proxies `/api` to port 8000; the browser never receives the Zen key. API liveness is at http://127.0.0.1:8000/api/health and interactive API docs are at http://127.0.0.1:8000/docs. This setup serves the UI locally; production hosting is outside this version.

The [frontend guide](frontend/README.md) covers the chat controls and frontend checks.

Chat sends the current query only. Displayed conversations reset on refresh; they do not supply model memory. Chat streams pipeline progress, elapsed times, and answer text through `POST /api/query/stream`. Stop cancels waiting in the browser; inference already running on the backend may continue. Sources show actual retrieved chunks for successful RAG answers. DIRECT answers and refused/failed requests have no sources. Document uploads are not included.

`POST /api/query` accepts `{"query":"According to the LangChain documentation, how do chat models work?"}`. It returns the answer, route, request ID, block decision, ordered contexts and both latency metrics. Successful answers use HTTP 200, refusals 403, gateway failures 503, downstream failures 500 and invalid inputs 422. Queries must be nonblank strings of at most 10,000 characters.

The **Evaluate Answer** action calls `POST /api/evaluate` with the question, answer, and retrieved passages. The question, answer, and each passage are capped at 10,000 characters. Evaluation accepts up to 20 passages totaling at most 60,000 characters. Requests that exceed the limits receive HTTP 422 before scoring.

By default `.env.example` points at `DB_NAME=langchain_rag` and `CHUNKS_TABLE=chunks`. To use the prepared LangChain Core corpus, follow the [ingestion v2 guide](backend/src/ingestion_v2/README.md). Use `EMBED_MODEL=bge-m3` for indexing and retrieval. If Jev routing is enabled for that index, describe the LangChain Core documentation in `JEV_KB_DESCRIPTION`.

CLI smoke tests (no UI) live under `scripts/`: `run_pipeline.py`,
`run_pipeline_with_rerank.py`, `run_rag.py`. Evaluation: `run_ragas.py --corpus PATH` requires a Markdown corpus root containing `docs/`.

## Configuration

### Jev settings

Set these in `backend/.env`. Existing environment variables take precedence.

| Name | Default / meaning |
|---|---|
| `JEV_ROUTING_ENABLED` | `true`; accepts case-insensitive `true` or `false`, rejects other values |
| `JEV_API_KEY` | Your OpenCode Zen key; empty stops requests safely |
| `JEV_API_URL` | `https://opencode.ai/zen/v1/systemone` |
| `JEV_MODEL` | `jev-1.13` |
| `JEV_TIMEOUT_SECONDS` | `10`, positive HTTP timeout; no automatic retries |
| `JEV_BLOCK_THRESHOLD` | `0.5`; block when the Noul probability is strictly greater |
| `JEV_KB_DESCRIPTION` | Short trusted description of the indexed corpus; default LangChain Core docs |

`request_block` covers prompt injection, bypass/override attempts, hidden information or secrets, and clearly harmful/disallowed assistance. `retrieval_route` selects RAG or DIRECT using the KB scope. The gateway adapter lives in `backend/src/gateway.py`; the reranker lives in `backend/src/retrieval/reranker.py`.

Set `JEV_ROUTING_ENABLED=false` to skip Jev block and route decisions and send every query through RAG, including requests Jev would block. Rewriting, retrieval, generation and retrieve-only behavior stay the same; block score and Jev decision time remain unset. Local BGE reranking still runs. Restart the backend after changes.

Configure retrieval depth with `DENSE_TOP_K`, `SPARSE_TOP_K`, and `RRF_TOP_N`. The local cross-encoder loads on the first request with candidates, scores them using `RERANKER_MODEL`, and returns up to `RERANK_TOP_N` chunks. Application prompts live in [backend/prompts/prompts.yaml](backend/prompts/prompts.yaml).

### Gateway provider selection and backend logs

Set `JEV_PROVIDER=1` for OpenCode (default), using `JEV_API_KEY`, `JEV_API_URL` and `JEV_MODEL`. Set `JEV_PROVIDER=2` for Get Jev AI, using `GETJEVAI_API_KEY` and `GETJEVAI_API_URL` (default `https://api.getjevai.com/v1/decisions`). Routing uses that selection without automatic fallback or retry. Get Jev AI uses its own model and receives no model selector. `JEV_TIMEOUT_SECONDS` controls the gateway timeout. Restart the backend after changes.

Backend diagnostics appear in the Uvicorn terminal and append to the gitignored `backend/backend.log` by default. Set `LOG_TO_FILE=false` for terminal-only logging. Environment values ending in `_API_KEY`, `_TOKEN`, `_SECRET` or `_PASSWORD` are masked.

## Testing and benchmarks

From `backend/`:

```bash
python scripts/run_rag.py "According to the LangChain documentation, how do chat models work?"
python scripts/benchmark_gateway.py --repeat 10 --warmup 1 --output jev-benchmark.jsonl
python scripts/benchmark_gateway.py --queries queries.txt --repeat 10 --warmup 0 --output cold-start.jsonl
python -m pytest tests -q
```

Reranker tests use a test double for the local model.

Query files contain one query per line. The runner reuses loaded components and groups median/p95 by phase, actual route and outcome. Warmup rounds are excluded. With `--warmup 0`, the first round is labeled `startup` and summarized separately from subsequent `measured` rounds. Process startup does not guarantee a cold Ollama model; it may already be loaded by another client.

Each request logs its ID, block score/decision, route, failures, `jev_decision_ms` and `total_request_ms`. Total timing spans request service entry through answer/refusal/failure completion, including Jev and model initialization; it excludes HTTP queueing, serialization, browser/network time and UI rendering. Benchmark JSONL omits query text, answers and credentials.

Compare equivalent RAG queries against a saved existing-pipeline baseline; report DIRECT separately because it intentionally skips retrieval. A live baseline could not be captured during implementation: local Ollama and ParadeDB were unavailable. No live performance improvement is claimed. Run benchmarks with the Zen key and backend services configured.

## Previous versions

- [V1: Hybrid retrieval](docs/history/v1.md)
- [V1.1: Re-chunking and positive filter](docs/history/v1-1.md)
- [V2: Historical safety gate](docs/history/v2.md)
