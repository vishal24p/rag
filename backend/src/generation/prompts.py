"""Prompt templates for the Generator.

Two templates:
- SYSTEM_PROMPT: system-role instructions (always present).
- QA_TEMPLATE:   user-role message that interleaves labelled passages and asks
                 for a cited answer. The placeholder for the passages block
                 and the question are written here once; Generator fills them
                 in at call time.
"""
from __future__ import annotations

from llama_index.core import PromptTemplate

from src.prompt_config import prompt_text

SYSTEM_PROMPT = prompt_text("rag", "system")
QA_TEMPLATE = PromptTemplate(prompt_text("rag", "user"))


def format_context(chunks: list[dict]) -> str:
    """Render passages as labelled blocks: [1] <content>, [2] <content>, ..."""
    lines: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        text = ch["content"].replace("\n", " ").strip()
        lines.append(f"[{i}] {text}")
    return "\n\n".join(lines)
