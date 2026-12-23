"""Centralized environment-driven config."""
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, str(default)).lower()
    if raw not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return raw == "true"


@dataclass(frozen=True)
class Settings:
    db_host: str = os.getenv("DB_HOST", "localhost")
    db_port: int = _int_env("DB_PORT", 5432)
    db_name: str = os.getenv("DB_NAME", "langchain_rag")
    db_user: str = os.getenv("DB_USER", "rag")
    db_password: str = os.getenv("DB_PASSWORD", "")
    db_connect_timeout: int = _int_env("DB_CONNECT_TIMEOUT", 5)
    chunks_table: str = os.getenv("CHUNKS_TABLE", "chunks")

    embed_provider: str = os.getenv("EMBED_PROVIDER", "ollama")
    embed_base_url: str = os.getenv("EMBED_BASE_URL", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    embed_model: str = os.getenv("EMBED_MODEL", "bge-m3")
    gen_provider: str = os.getenv("GEN_PROVIDER", "openai_compatible")
    gen_base_url: str = os.getenv("GEN_BASE_URL", "https://openrouter.ai/api/v1")
    gen_api_key: str = field(default=os.getenv("GEN_API_KEY", ""), repr=False)
    gen_model: str = os.getenv("GEN_MODEL", "")

    jev_routing_enabled: bool = _bool_env("JEV_ROUTING_ENABLED", True)
    jev_api_key: str = os.getenv("JEV_API_KEY", "")
    jev_provider: str = os.getenv("JEV_PROVIDER", "1")
    getjevai_api_key: str = os.getenv("GETJEVAI_API_KEY", "")
    getjevai_api_url: str = os.getenv("GETJEVAI_API_URL", "https://api.getjevai.com/v1/decisions")
    jev_api_url: str = os.getenv("JEV_API_URL", "https://opencode.ai/zen/v1/systemone")
    jev_model: str = os.getenv("JEV_MODEL", "jev-1.13")
    jev_timeout_seconds: float = float(os.getenv("JEV_TIMEOUT_SECONDS", "10"))
    jev_block_threshold: float = float(os.getenv("JEV_BLOCK_THRESHOLD", "0.5"))
    jev_kb_description: str = os.getenv("JEV_KB_DESCRIPTION", "LangChain Core documentation")

    dense_top_k: int = _int_env("DENSE_TOP_K", 10)
    sparse_top_k: int = _int_env("SPARSE_TOP_K", 10)
    rrf_top_n: int = _int_env("RRF_TOP_N", 20)
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    rerank_top_n: int = _int_env("RERANK_TOP_N", 5)

    # Query rewriting: runs after the gateway selects RAG, before retrieval.
    # Rewrites the user's single query into a clearer search query.
    # When disabled, the original query is passed to retrieval unchanged.
    query_rewrite_enabled: bool = os.getenv("QUERY_REWRITE_ENABLED", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }
    query_rewrite_provider: str = os.getenv("QUERY_REWRITE_PROVIDER", "openai_compatible")
    query_rewrite_base_url: str = os.getenv("QUERY_REWRITE_BASE_URL", "https://openrouter.ai/api/v1")
    query_rewrite_api_key: str = field(default=os.getenv("QUERY_REWRITE_API_KEY", ""), repr=False)
    query_rewrite_model: str = os.getenv("QUERY_REWRITE_MODEL", "")

    gen_temperature: float = float(os.getenv("GEN_TEMPERATURE", "0.2"))
    gen_max_tokens: int = _int_env("GEN_MAX_TOKENS", 400)
    gen_disable_thinking: bool = _bool_env("GEN_DISABLE_THINKING", False)

    judge_provider: str = os.getenv("JUDGE_PROVIDER", "openai_compatible")
    judge_base_url: str = os.getenv("JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
    judge_api_key: str = field(default=os.getenv("JUDGE_API_KEY", ""), repr=False)
    judge_model: str = os.getenv("JUDGE_MODEL", "")
    judge_temperature: float = float(os.getenv("JUDGE_TEMPERATURE", "0.0"))
    judge_disable_thinking: bool = _bool_env("JUDGE_DISABLE_THINKING", False)

    def __post_init__(self) -> None:
        if self.db_connect_timeout <= 0:
            raise ValueError("DB_CONNECT_TIMEOUT must be positive")
        if self.embed_provider != "ollama":
            raise ValueError("EMBED_PROVIDER must be ollama")
        if self.jev_provider not in ("1", "2"):
            raise ValueError("JEV_PROVIDER must be 1 (OpenCode) or 2 (Get Jev AI)")
        if not math.isfinite(self.jev_timeout_seconds) or self.jev_timeout_seconds <= 0:
            raise ValueError("JEV_TIMEOUT_SECONDS must be finite and positive")
        if not math.isfinite(self.jev_block_threshold) or not 0 <= self.jev_block_threshold <= 1:
            raise ValueError("JEV_BLOCK_THRESHOLD must be finite and between 0 and 1")

    @property
    def jev_api(self) -> dict:
        if self.jev_provider == "2":
            return dict(name="Get Jev AI", api_key=self.getjevai_api_key,
                        api_url=self.getjevai_api_url, model=None, max_questions=20)
        return dict(name="OpenCode", api_key=self.jev_api_key,
                    api_url=self.jev_api_url, model=self.jev_model, max_questions=32)

    @property
    def db_url(self) -> str:
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


_SAFE_TABLE_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def validate_db_config(cfg: Settings | None = None) -> Settings:
    """Validate required database settings and safe table identifier."""
    target = cfg if cfg is not None else settings
    for env_name, value in (
        ("DB_HOST", target.db_host),
        ("DB_NAME", target.db_name),
        ("DB_USER", target.db_user),
        ("CHUNKS_TABLE", target.chunks_table),
    ):
        if not value.strip():
            raise ValueError(f"Missing required database setting: {env_name}")
    if not _SAFE_TABLE_RE.match(target.chunks_table):
        raise ValueError(f"Invalid CHUNKS_TABLE: {target.chunks_table!r}")
    return target


settings = Settings()
