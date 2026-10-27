"""Rank retrieved chunks locally with the English BGE cross-encoder."""
from __future__ import annotations

import logging
import math

from src.config import settings
from src.gateway import GatewayError

log = logging.getLogger(__name__)


class BGEReranker:
    def __init__(self) -> None:
        self._model = None

    def rerank(self, query: str, candidates: list[dict], top_n: int | None = None) -> list[dict]:
        if not candidates:
            return []

        try:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder("BAAI/bge-reranker-base")
            pairs = [(query, candidate["content"]) for candidate in candidates]
            scores = self._model.predict(pairs, show_progress_bar=False)
            if len(scores) != len(candidates):
                raise ValueError
            scored = []
            for candidate, score in zip(candidates, scores):
                score = float(score)
                if not math.isfinite(score):
                    raise ValueError
                scored.append({**candidate, "score": score})
        except Exception:
            # Model exceptions may contain private query or chunk text.
            log.error("BGE reranking failed")
            raise GatewayError("gateway-invalid-response") from None

        scored.sort(key=lambda candidate: candidate["score"], reverse=True)
        keep = settings.rerank_top_n if top_n is None else top_n
        out = scored[:keep]
        log.info("BGE rerank in=%d out=%d", len(candidates), len(out))
        return out
