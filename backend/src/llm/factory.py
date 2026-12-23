"""Model clients for embeddings, generation, rewriting and evaluation."""
from functools import lru_cache

from llama_index.embeddings.ollama import OllamaEmbedding
from langchain_openai import ChatOpenAI

from src.config import settings


@lru_cache(maxsize=1)
def build_embed_model() -> OllamaEmbedding:
    """Build the Ollama embedding client.

    ``keep_alive`` keeps the model warm between requests -- without it,
    Ollama unloads the model after 5 min of idleness, then the next
    batch takes ~10s to reload.

    ``parallel`` enables concurrent HTTP requests at the library level
    when LlamaIndex fans out (e.g. batch embed calls).
    """
    import os

    keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
    parallel = int(os.getenv("OLLAMA_EMBED_PARALLEL", "4")) or 0
    return OllamaEmbedding(
        model_name=settings.embed_model,
        base_url=settings.embed_base_url,
        keep_alive=keep_alive,
        parallel=parallel,
    )


def _chat_client(prefix: str, provider: str, base_url: str, api_key: str, model: str, **options) -> ChatOpenAI:
    if provider != "openai_compatible":
        raise ValueError(f"{prefix}_PROVIDER must be openai_compatible")
    for name, value in (("BASE_URL", base_url), ("API_KEY", api_key), ("MODEL", model)):
        if not value.strip():
            raise ValueError(f"{prefix}_{name} is required")
    return ChatOpenAI(base_url=base_url, api_key=api_key, model=model, **options)


@lru_cache(maxsize=1)
def build_llm() -> ChatOpenAI:
    options = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if settings.gen_disable_thinking else {}
    return _chat_client(
        "GEN", settings.gen_provider, settings.gen_base_url, settings.gen_api_key,
        settings.gen_model, temperature=settings.gen_temperature, max_tokens=settings.gen_max_tokens,
        **options,
    )


@lru_cache(maxsize=1)
def build_rewrite_llm() -> ChatOpenAI:
    return _chat_client(
        "QUERY_REWRITE", settings.query_rewrite_provider, settings.query_rewrite_base_url,
        settings.query_rewrite_api_key, settings.query_rewrite_model,
    )


def build_judge_chat() -> ChatOpenAI:
    options = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if settings.judge_disable_thinking else {}
    return _chat_client(
        "JUDGE", settings.judge_provider, settings.judge_base_url, settings.judge_api_key,
        settings.judge_model, temperature=settings.judge_temperature,
        **options,
    )


def reset_cache() -> None:
    """Useful in tests."""
    build_embed_model.cache_clear()
    build_llm.cache_clear()
    build_rewrite_llm.cache_clear()
