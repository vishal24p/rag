"""Thin HTTP adapter for the existing stateless query service."""
from functools import wraps
import asyncio
import json
import logging
from threading import Lock
from types import SimpleNamespace
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Response
from fastapi.responses import StreamingResponse
import psycopg
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from src.config import validate_db_config
from src.logging_setup import setup_logging
from src.query_progress import answer_delta, progress
from src.query_service import QueryService, SAFE_GATEWAY_ERRORS

setup_logging()
log = logging.getLogger(__name__)
app = FastAPI(title="Jev RAG API")


def _cached_component(build):
    """Cache successful construction; concurrent first callers share one instance."""
    lock = Lock()
    instance = None

    @wraps(build)
    def get():
        nonlocal instance
        with lock:
            if instance is None:
                instance = build()
            return instance
    return get


def _serialized_retriever(component):
    lock = Lock()

    def retrieve(query):
        # ponytail: serial retrieval protects lazy model loading; use a dedicated
        # initialization lock in the reranker if local request throughput matters.
        with lock:
            return component.retrieve(query)
    return SimpleNamespace(retrieve=retrieve)


@_cached_component
def _retriever():
    from src.config import settings
    from src.retrieval.reranked_retriever import RerankedRetriever
    return _serialized_retriever(RerankedRetriever(settings.db_url))


@_cached_component
def _generator():
    from src.generation.generator import Generator
    return Generator()


@_cached_component
def _direct_generator():
    from src.generation.direct import DirectGenerator
    return DirectGenerator()


@_cached_component
def get_query_service() -> QueryService:
    return QueryService(
        retriever_factory=_retriever, generator_factory=_generator,
        direct_generator_factory=_direct_generator,
    )


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: StrictStr = Field(min_length=1, max_length=10000)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class Context(BaseModel):
    chunk_id: int = Field(strict=True)
    content: StrictStr
    score: float = Field(strict=True, allow_inf_nan=False)


class QueryResponse(BaseModel):
    request_id: str
    status: Literal["ok", "blocked", "error"]
    route: Literal["RAG", "DIRECT"] | None
    block_score: float | None
    blocked: bool
    answer: str | None
    contexts: list[Context]
    jev_decision_ms: float | None
    total_request_ms: float
    error: str | None


class EvaluationRequest(QueryRequest):
    answer: StrictStr = Field(min_length=1, max_length=10_000)
    contexts: list[Annotated[StrictStr, Field(min_length=1, max_length=10_000)]] = Field(max_length=20)

    @field_validator("answer")
    @classmethod
    def nonblank_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("answer must not be blank")
        return value

    @field_validator("contexts")
    @classmethod
    def validate_contexts(cls, value: list[str]) -> list[str]:
        if sum(map(len, value)) > 60_000:
            raise ValueError("contexts must total at most 60,000 characters")
        if any(not context.strip() for context in value):
            raise ValueError("contexts must not be blank")
        return value


class EvaluationResponse(BaseModel):
    faithfulness: float | None = Field(allow_inf_nan=False)
    answer_relevancy: float | None = Field(allow_inf_nan=False)
    context_precision: float | None = Field(allow_inf_nan=False)


@app.post("/api/evaluate", response_model=EvaluationResponse)
def evaluate(
    request: EvaluationRequest,
    service: QueryService = Depends(get_query_service),
) -> EvaluationResponse:
    return EvaluationResponse(**service.evaluate(request.query, request.answer, request.contexts))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/ready")
def ready(response: Response) -> dict[str, str]:
    try:
        cfg = validate_db_config()
    except ValueError as exc:
        log.warning("readiness failed: %s", exc)
        response.status_code = 503
        return {"status": "unavailable", "error": "database-not-configured"}

    try:
        with psycopg.connect(cfg.db_url, connect_timeout=cfg.db_connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.execute("SELECT to_regclass(%s)", (cfg.chunks_table,))
                row = cur.fetchone()
    except psycopg.Error as exc:
        log.warning(
            "readiness failed: database error host=%s port=%s db=%s table=%s error=%s",
            cfg.db_host,
            cfg.db_port,
            cfg.db_name,
            cfg.chunks_table,
            type(exc).__name__,
        )
        response.status_code = 503
        return {"status": "unavailable", "error": "database-unavailable"}

    if not row or row[0] is None:
        log.warning("readiness failed: missing table=%s", cfg.chunks_table)
        response.status_code = 503
        return {"status": "unavailable", "error": "database-not-migrated"}

    return {"status": "ready", "database": "ok", "table": cfg.chunks_table}


@app.post("/api/query", response_model=QueryResponse)
def query(
    request: QueryRequest, response: Response,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    result = service.run(request.query)
    if result.status == "blocked":
        response.status_code = 403
    elif result.status == "error":
        response.status_code = 503 if ((result.error or "").startswith("gateway-") or result.error == "database-error") else 500
    safe_errors = SAFE_GATEWAY_ERRORS | {"gateway-error", "database-error", "retrieval-error", "generation-error"}
    error = (
        result.error if result.error in safe_errors
        else "request-error" if result.error else None
    )
    return QueryResponse(
        request_id=result.request_id, status=result.status, route=result.route,
        block_score=result.block_score, blocked=result.blocked, answer=result.answer,
        contexts=result.contexts if result.status == "ok" and result.route == "RAG" else [],
        jev_decision_ms=result.jev_decision_ms, total_request_ms=result.total_request_ms,
        error=error,
    )


@app.post("/api/query/stream")
async def query_stream(request: QueryRequest, service: QueryService = Depends(get_query_service)):
    async def events():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def run():
            def emit(event: dict):
                loop.call_soon_threadsafe(queue.put_nowait, json.dumps(event) + "\n")

            def notify(step: str, status: str, elapsed_ms: float):
                emit({"step": step, "status": status, "elapsed_ms": elapsed_ms})

            token = progress.set(notify)
            delta_token = answer_delta.set(lambda text: emit({"delta": text}))
            try:
                result = query(request, Response(), service)
                return '{"result":' + result.model_dump_json() + "}\n"
            finally:
                answer_delta.reset(delta_token)
                progress.reset(token)

        async def produce():
            try:
                queue.put_nowait(await asyncio.to_thread(run))
            except Exception:
                log.exception("Query stream failed")
            finally:
                queue.put_nowait(None)

        producer = asyncio.create_task(produce())
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            producer.cancel()

    return StreamingResponse(events(), media_type="application/x-ndjson")
