"""Single request boundary: gateway, route selection, and request timings."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import time
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
import psycopg

from src.config import settings
from src.gateway import GatewayDecision, GatewayError, GatewayProvider, OpenCodeJevProvider
from src.query_progress import answer_delta, timed_step

log = logging.getLogger(__name__)
BLOCK_REFUSAL = "I can't help with that request."
SAFE_GATEWAY_ERRORS = {
    "gateway-missing-key", "gateway-invalid-timeout", "gateway-timeout",
    "gateway-http-error", "gateway-invalid-response", "gateway-invalid-score",
    "gateway-invalid-route",
}


@dataclass
class QueryResult:
    request_id: str
    query: str
    rewritten_query: str | None = None
    route: str | None = None
    block_score: float | None = None
    blocked: bool = False
    status: str = "ok"
    answer: str | None = None
    rrf: list = field(default_factory=list)
    contexts: list = field(default_factory=list)
    jev_decision_ms: float | None = None
    total_request_ms: float = 0.0
    error: str | None = None


def _retriever():
    from src.retrieval.reranked_retriever import RerankedRetriever
    return RerankedRetriever(settings.db_url)


def _generator():
    from src.generation.generator import Generator
    return Generator()


def _direct_generator():
    from src.generation.direct import DirectGenerator
    return DirectGenerator()


def _rewrite(query):
    from src.query_rewrite import rewrite_query
    return rewrite_query(query)


class _QueryState(TypedDict, total=False):
    request_id: str
    route: str
    block_score: float
    status: str
    blocked: bool
    error: str
    jev_decision_ms: float
    query: str
    retrieve_only: bool
    rewritten_query: str
    rrf: list
    contexts: list
    answer: str
    evaluation_only: bool
    evaluation: dict[str, float | None]


class QueryService:
    def __init__(
        self, gateway: GatewayProvider | None = None, retriever_factory=None,
        generator_factory=None, direct_generator_factory=None, rewriter=None,
    ):
        self.gateway = gateway
        self.retriever_factory = retriever_factory or _retriever
        self.generator_factory = generator_factory or _generator
        self.direct_generator_factory = direct_generator_factory or _direct_generator
        self.rewriter = rewriter or _rewrite
        graph = StateGraph(_QueryState)
        graph.add_node("gateway", self._gateway_node)
        graph.add_node("blocked", self._blocked_node)
        graph.add_node("direct", self._direct_node)
        graph.add_node("rewrite", self._rewrite_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("generate", self._generate_node)
        graph.add_node("evaluate", self._evaluation_node)
        graph.add_conditional_edges(
            START, lambda state: "evaluate" if state.get("evaluation_only") else "gateway",
            ["evaluate", "gateway"],
        )
        graph.add_conditional_edges(
            "gateway", self._route, [END, "blocked", "direct", "rewrite"],
        )
        graph.add_edge("blocked", END)
        graph.add_edge("direct", END)
        graph.add_edge("rewrite", "retrieve")
        graph.add_conditional_edges(
            "retrieve", lambda state: END if state["retrieve_only"] else "generate",
            [END, "generate"],
        )
        graph.add_edge("generate", END)
        graph.add_edge("evaluate", END)
        self._graph = graph.compile()

    def _gateway_node(self, state: _QueryState):
        if not settings.jev_routing_enabled:
            return {"route": "RAG"}
        started = time.perf_counter()
        try:
            with timed_step("Jev routing"):
                decision = (self.gateway or OpenCodeJevProvider()).decide(state["query"])
                decision = GatewayDecision(decision.request_block, decision.retrieval_route)
            update = {"route": decision.retrieval_route, "block_score": decision.request_block}
        except Exception as exc:
            log.exception("request failed request_id=%s stage=gateway", state["request_id"])
            update = {
                "status": "error",
                "error": str(exc) if isinstance(exc, GatewayError) and str(exc) in SAFE_GATEWAY_ERRORS else "gateway-error",
                "answer": "The request could not be processed. Please try again later.",
            }
        finally:
            elapsed = (time.perf_counter() - started) * 1000
        return {**update, "jev_decision_ms": elapsed}

    def _route(self, state: _QueryState):
        if state.get("status") == "error":
            return END
        if state.get("block_score") is not None and state["block_score"] > settings.jev_block_threshold:
            return "blocked"
        if state["route"] == "RAG":
            return "rewrite"
        return END if state["retrieve_only"] else "direct"

    def _blocked_node(self, state: _QueryState):
        return {"blocked": True, "status": "blocked", "answer": BLOCK_REFUSAL}

    def _direct_node(self, state: _QueryState):
        with timed_step("Answer generation"):
            return {"answer": self.direct_generator_factory().generate(state["query"])}

    def _rewrite_node(self, state: _QueryState):
        if not settings.query_rewrite_enabled:
            return {"rewritten_query": self.rewriter(state["query"])}
        with timed_step("Query rewrite"):
            return {"rewritten_query": self.rewriter(state["query"])}

    def _retrieve_node(self, state: _QueryState):
        rrf, contexts = self.retriever_factory().retrieve(state["rewritten_query"])
        return {"rrf": rrf, "contexts": contexts}

    def _generate_node(self, state: _QueryState):
        with timed_step("Answer generation"):
            return {"answer": self.generator_factory().generate(state["query"], state["contexts"])}

    def _evaluation_node(self, state: _QueryState):
        scores: dict[str, float | None] = {"faithfulness": None, "answer_relevancy": None, "context_precision": None}
        try:
            from src.evaluation.judge import build_judge_llm, build_judge_embeddings
            from src.evaluation.ragas_runner import score_with_ragas

            result = score_with_ragas(
                state["query"], state["contexts"], state["answer"],
                build_judge_llm(), build_judge_embeddings(),
            )["mean"]
            for name in scores:
                metric_name = "llm_context_precision_without_reference" if name == "context_precision" else name
                value = result.get(metric_name)
                scores[name] = float(value) if value is not None and math.isfinite(value) else None
        except Exception as exc:
            log.warning("evaluation failed request_id=%s error=%s", state["request_id"], type(exc).__name__)
        log.info(
            "evaluation_result request_id=%s faithfulness=%s answer_relevancy=%s context_precision=%s",
            state["request_id"], scores["faithfulness"], scores["answer_relevancy"], scores["context_precision"],
        )
        return {"evaluation": scores}

    def evaluate(self, query: str, answer: str, contexts: list[str]) -> dict[str, float | None]:
        result = self._graph.invoke({
            "request_id": uuid4().hex, "evaluation_only": True,
            "query": query, "answer": answer, "contexts": contexts,
        })
        return result["evaluation"]

    def run(self, query: str, *, retrieve_only: bool = False) -> QueryResult:
        started = time.perf_counter()
        result = QueryResult(request_id=uuid4().hex, query=query)
        stage = "gateway"
        try:
            # Apply completed nodes before advancing to a node that might fail.
            emit_delta = answer_delta.get()
            modes = ["updates", "messages"] if emit_delta else "updates"
            for event in self._graph.stream(
                {"request_id": result.request_id, "query": query, "retrieve_only": retrieve_only},
                stream_mode=modes,
            ):
                mode, update = event if emit_delta else ("updates", event)
                if mode == "messages":
                    message, metadata = update
                    if emit_delta and metadata.get("langgraph_node") in ("generate", "direct"):
                        if text := message.text:
                            emit_delta(text)
                    continue
                for node, values in update.items():
                    for name, value in values.items():
                        setattr(result, name, value)
                    if node == "gateway":
                        stage = "retrieval" if result.route == "RAG" else "generation"
                    elif node == "retrieve" and not retrieve_only:
                        stage = "generation"
        except Exception as exc:
            log.exception("request failed request_id=%s stage=%s", result.request_id, stage)
            result.status = "error"
            if isinstance(exc, GatewayError) and str(exc) in SAFE_GATEWAY_ERRORS:
                result.error = str(exc)
            elif isinstance(exc, psycopg.Error):
                result.error = "database-error"
                log.error(
                    "database request failed request_id=%s stage=%s host=%s port=%s db=%s table=%s",
                    result.request_id, stage, settings.db_host, settings.db_port,
                    settings.db_name, settings.chunks_table,
                )
            else:
                result.error = f"{stage}-error"
            result.answer = "The request could not be processed. Please try again later."
        finally:
            result.total_request_ms = (time.perf_counter() - started) * 1000
            log.info(
                "request_result request_id=%s block_score=%s blocked=%s route=%s "
                "status=%s jev_decision_ms=%s total_request_ms=%.3f error=%s",
                result.request_id, result.block_score, result.blocked, result.route,
                result.status, result.jev_decision_ms, result.total_request_ms,
                result.error,
            )
        return result
