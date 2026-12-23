"""Wrap the configured judge and Ollama embeddings for RAGAS."""
from __future__ import annotations

import sys
import types


def _install_vertexai_stub() -> None:
    """Register a ``langchain_community.chat_models.vertexai`` stub module.

    If the real module exists (older langchain-community), this is a no-op.
    Otherwise, drop a placeholder ``ChatVertexAI`` class into sys.modules
    so the ragas import chain succeeds. The placeholder raises a clear
    error if anyone tries to instantiate one.
    """
    if "langchain_community.chat_models.vertexai" in sys.modules:
        return
    try:
        import langchain_community.chat_models.vertexai  # noqa: F401
        return
    except Exception:
        pass

    stub = types.ModuleType("langchain_community.chat_models.vertexai")

    class _ChatVertexAI:
        """Stub for ragas 0.2.x compatibility.

        ragas references this class by name only. On our evaluation code
        path it is never constructed.
        """

        def __init__(self, *args, **kwargs):  # pragma: no cover
            raise RuntimeError(
                "ChatVertexAI stub hit. The RAGAS judge does not "
                "need it; investigate which ragas code path is reaching "
                "this construct."
            )

    stub.ChatVertexAI = _ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = stub


_install_vertexai_stub()

from langchain_ollama import OllamaEmbeddings  # noqa: E402  # diff-guard-ok: RAGAS compatibility setup runs before importing its dependencies
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402  # diff-guard-ok: RAGAS compatibility setup runs before importing its dependencies
from ragas.llms import LangchainLLMWrapper  # noqa: E402  # diff-guard-ok: RAGAS compatibility setup runs before importing its dependencies

from src.config import settings  # noqa: E402  # diff-guard-ok: RAGAS compatibility setup runs before importing its dependencies
from src.llm.factory import build_judge_chat  # noqa: E402  # diff-guard-ok: RAGAS compatibility setup runs before importing its dependencies


class _JudgeWrapper(LangchainLLMWrapper):
    def get_temperature(self, n: int) -> float:
        # RAGAS passes its own temperature to each call, overriding the client default.
        return self.langchain_llm.temperature


def build_judge_llm() -> LangchainLLMWrapper:
    return _JudgeWrapper(build_judge_chat())


def build_judge_embeddings():
    """Reuse the existing Ollama embedding model (e.g. nomic-embed-text-v2-moe).

    No new downloads; sends a /api/embed HTTP call per query.
    """
    emb = OllamaEmbeddings(
        base_url=settings.embed_base_url,
        model=settings.embed_model,
    )
    return LangchainEmbeddingsWrapper(emb)
