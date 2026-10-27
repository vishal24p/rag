# Python requirements

This document lists every Python package the RAG pipeline needs. Inventory is
derived directly from the `import` statements in `src/` and `scripts/` (no
guessing). The same set is pinned in `requirements.txt` for `pip install`.

## Prerequisites you must already have on the box

These are **not** Python packages and **not** installed by `requirements.txt`:

- **Ollama** running locally on `http://localhost:11434`, with these models
  pulled (`ollama pull <name>`). You said you already have these:
  - `nomic-embed-text-v2-moe` (embeddings)
  - the generator model declared in `GEN_MODEL`
- **ParadeDB** (a Postgres container) reachable on `localhost:56432` with
  the `rag` (and optionally `rag_v2`) database. The portable setup is to run
  the `paradedb/paradedb` Docker image yourself and set the matching `DB_*`
  values in `.env`.

Everything below this line is pip-installable into a virtualenv.

---

## How `requirements.md` organizes packages

Each section groups packages by **why the pipeline needs them**, not by
alphabetical order. Version pins reflect the floor used when the code was
written; loosen them if your env already has working newer releases.

### 1. LLM + embedding clients (Ollama talking)

- `ollama` -- the official Ollama Python SDK, used by the existing
  LlamaIndex Ollama generation, rewriting and embedding integrations.
- `httpx` -- the Jev gateway and reranker call the selected OpenCode Zen or Get Jev AI endpoint.
  Configure `JEV_API_KEY`, `JEV_API_URL`, `JEV_MODEL`, `JEV_TIMEOUT_SECONDS`,
  `JEV_BLOCK_THRESHOLD` and `JEV_KB_DESCRIPTION` in `.env`.
- `llama-index-core` -- Document / PromptTemplate / ChatMessage /
  MessageRole / SemanticSplitterNodeParser. Used by `src/chunking/`,
  `src/generation/generator.py`, `src/generation/prompts.py`.
- `llama-index-llms-ollama` -- `from llama_index.llms.ollama import Ollama`
  in `src/llm/factory.py`. Required for the generator chat path.
- `llama-index-embeddings-ollama` -- `OllamaEmbedding` in
  `src/llm/factory.py`. Required for the embed path.
- `llama-index` -- aggregate meta-package; installing it pulls in
  `llama-index-core` + community integrations.
- `langgraph==1.2.12` -- QueryService compiles a graph once per service.
  Its private TypedDict state carries request-local query, route, timings and results.
  `START -> gateway` selects blocked refusal, DIRECT generation, or
  `rewrite -> retrieve -> generate`; each path ends at `END`. Gateway failures
  terminate with a timed, sanitized error. Retrieve-only skips both generators.
  Nodes call existing injected components lazily. Every request streams fresh
  updates into QueryResult, preserving completed work if a later node fails.
  Retrieval uses the rewritten query; gateway and generation use the original.
  The request boundary retains IDs, safe errors, exception stage logs and one
  final metrics log. There is no checkpointer or request memory.

### 2. Postgres / vector store driver

- `psycopg[binary]` -- `from psycopg import connect` shows up in
  `src/storage/postgres_store.py`, `src/retrieval/dense_retriever.py`,
  `src/retrieval/sparse_retriever.py`, and most of the `scripts/*.py`
  migration tools. (psycopg 3.x, with the `binary` extra so you don't
  need a local libpq build.)
- `pgvector` -- ParadedDB side, not strictly needed on the client; the
  `CREATE EXTENSION` lives server-side.

### 3. Jev reranker

- No local model package is needed. The reranker uses `httpx` to send one
  System One request with one Noul relevance question per candidate chunk.
- `JEV_RERANK_PROMPT_PATH` selects the editable Markdown instructions file
  (default `prompts/jev_reranker.md`, relative to `backend/` unless absolute).
  The rewritten query is shared state; each question includes the prompt and
  its retrieved candidate chunk text, which is sent to the selected Jev provider for reranking.
  One request supports at most 32 candidates for OpenCode or 20 for Get Jev AI. Noul probabilities replace scores;
  descending score order and `RERANK_TOP_N` select the final context.

### 4. RAGAS evaluation stack

- `ragas` -- `from ragas.dataset_schema import EvaluationDataset,
  SingleTurnSample`, `from ragas.evaluation import evaluate`,
  `from ragas.llms import LangchainLLMWrapper`,
  `from ragas.metrics import answer_relevancy, context_precision,
  faithfulness`. Targets `ragas==0.2.x`.
- `langchain-ollama` -- `from langchain_ollama import ChatOllama,
  OllamaEmbeddings` in `src/evaluation/judge.py`.
- `langchain-community` -- ragas 0.2.x still imports
  `langchain_community.chat_models.vertexai`; we register a
  `sys.modules` stub, but the package itself must be importable so the
  `from langchain_community.chat_models.vertexai` lookup inside the ragas
  import chain succeeds.

### 5. HTTP API

- `fastapi` -- the thin HTTP adapter in `src/api.py` uses the existing QueryService.
- `uvicorn` -- runs the API locally. From the repository root:
  `.\.venv\Scripts\python.exe -m uvicorn src.api:app --app-dir backend --host 127.0.0.1 --port 8000`.
- React is in `frontend/`; its dependencies are installed with `npm install` there.

### 6. Tests (dev-only)

Pulled in for running `pytest tests/`:
- `pytest`

---

## Optional / infra

- `mermaid-cli` (`mmdc`) -- only if you run `python scripts/render_diagrams.py --render`.
  Not Python; install with `npm i -g @mermaid-js/mermaid-cli` if you want
  PNGs. The `.mmd` sources render natively on GitHub anyway.
- `python-dotenv` -- **NOT required.** `src/config.py` reads the `.env`
  file manually with `pathlib.Path.read_text()`, so no dotenv dep is
  shipped. `from dotenv import ...` would be dead weight.

---

## Minimum versions observed during development

These are lower bounds, not exact pins:

```
python>=3.11
ollama>=0.3
llama-index-core>=0.12
llama-index-llms-ollama>=0.3
llama-index-embeddings-ollama>=0.5
llama-index>=0.12
langgraph==1.2.12
psycopg[binary]>=3.1
ragas==0.2.7
langchain-ollama>=0.2
langchain-community>=0.3
fastapi>=0.115
uvicorn>=0.30
httpx>=0.27
pytest>=8.0
```

If a `pip install -r requirements.txt` fails on one of these, loosen the
pin to `>=` only and try again -- new Ollama-side API changes are the most
common source of breakage (`thinking=`, `temperature` kwarg migration,
`tools=` rejection on the small models, etc.). spot-fixes are documented
inline in `src/llm/factory.py` and `src/evaluation/judge.py`.

---

## Sanity-check after install

```bash
python -c "
import ollama, psycopg, fastapi, uvicorn, httpx
from langgraph.graph import StateGraph
import llama_index.core, llama_index.llms.ollama, llama_index.embeddings.ollama
from ragas.evaluation import evaluate
from langchain_ollama import ChatOllama
print('ok')
"
```

That should print `ok` with no exceptions. If any import errors, the most
likely culprits, in order:

1. `ragas==0.2.x` <-> `langchain-community>=0.4` mismatch (the codebase
   patches it via `src/evaluation/judge.py:_install_vertexai_stub`, but
   if you upgrade either package, check the stub still installs).
2. `ollama>=0.6` + `thinking=` kwarg pass-through handled in
   `src/llm/factory.py:build_llm()`.
3. `pytest-asyncio` not needed -- tests are synchronous.

Set `JEV_PROVIDER=1` (default) for OpenCode or `2` for Get Jev AI. Option2 uses `GETJEVAI_API_KEY` and `GETJEVAI_API_URL` for both routing and reranking, with no fallback. No local Laya package or model is required.
