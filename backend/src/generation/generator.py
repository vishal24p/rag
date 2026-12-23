"""Generate grounded answers from retrieved passages."""
from __future__ import annotations

import logging
import time

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.generation.prompts import QA_TEMPLATE, SYSTEM_PROMPT, format_context
from src.llm.factory import build_llm

log = logging.getLogger(__name__)


class Generator:
    def __init__(self) -> None:
        self.llm = build_llm()

    def generate(self, query: str, contexts: list[str] | list[dict]) -> str:
        """Build the labelled passages and call the chat LLM.

        `contexts` may be a list of strings or a list of dicts with a "content"
        key (as returned by the retrievers).
        """
        chunks: list[dict] = (
            [{"content": c} if isinstance(c, str) else c for c in contexts]
            if contexts
            else []
        )
        context_block = format_context(chunks)
        user_msg = QA_TEMPLATE.format(context=context_block, query=query)
        log.info("generation start model=%s contexts=%d", settings.gen_model, len(chunks))

        t = time.perf_counter()
        answer = self.llm.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(user_msg)]).text
        log.info("llm chat OK words=%d (%.1f ms)",
                 len(answer.split()), (time.perf_counter() - t) * 1000.0)
        return answer
