"""Terminal and append-only file logging for the RAG pipeline.

Goals:
- Pure stdlib (no extra deps).
- Original messages and exception tracebacks. No JSON. No colors.
- Configurable level from env LOG_LEVEL (default INFO).
- Safe across CLI + API (re-configuring won't double-log).
- Third-party libraries retain WARNING and ERROR diagnostics.

Format example:
    2026-06-25 14:11:09 [INFO] src.retrieval.hybrid_retriever: rrf pool=17 top_k=20 took=2.81s
"""
from __future__ import annotations

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

DEFAULT_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"
LOG_FILE = Path(__file__).resolve().parents[1] / "backend.log"

# Keep third-party warnings visible without enabling HTTP header debug dumps.
_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "requests",
    "filelock",
    "huggingface_hub",
    "huggingface_hub.utils",
    "sentence_transformers",
    "transformers",
    "asyncio",
)


class _CredentialFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        # Provider errors may echo credentials; preserve everything else verbatim.
        for name, value in os.environ.items():
            if value and name.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")):
                text = text.replace(value, "[REDACTED]")
        return text


def _level_from_env() -> int:
    raw = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()
    return logging.getLevelNamesMapping().get(raw, logging.INFO)


def _file_logging_enabled() -> bool:
    raw = os.getenv("LOG_TO_FILE", "true").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    raise ValueError("LOG_TO_FILE must be true or false")


@lru_cache(maxsize=1)
def setup_logging() -> logging.Logger:
    """Configure the root logger once. Returns the root logger."""
    root = logging.getLogger()
    if getattr(root, "_rag_configured", False):
        return root

    file_logging = _file_logging_enabled()
    root.setLevel(_level_from_env())

    for h in list(root.handlers):
        root.removeHandler(h)

    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = _CredentialFormatter(DEFAULT_FMT, datefmt=DEFAULT_DATEFMT)
    handler.setFormatter(formatter)
    handler.setLevel(root.level)
    root.addHandler(handler)

    if file_logging:
        try:
            file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        except OSError:
            root.warning("file logging disabled; could not open %s", LOG_FILE)
        else:
            file_handler.setFormatter(formatter)
            file_handler.setLevel(root.level)
            root.addHandler(file_handler)
            # Uvicorn's own console handlers stop propagation to the root logger.
            for name in ("uvicorn", "uvicorn.access"):
                logger = logging.getLogger(name)
                if not logger.propagate:
                    logger.addHandler(file_handler)
    logging.captureWarnings(True)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    root._rag_configured = True  # type: ignore[attr-defined]
    return root


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
