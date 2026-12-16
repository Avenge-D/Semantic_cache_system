"""Centralized configuration for the semantic cache service."""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

DEFAULT_SKIP_PATTERNS: tuple[str, ...] = (
    r"\btoday\b",
    r"\byesterday\b",
    r"\btomorrow\b",
    r"\bright now\b",
    r"\bcurrently\b",
    r"\blatest\b",
    r"\bmy account\b",
    r"\bmy balance\b",
    r"\bmy profile\b",
)


def _parse_skip_patterns() -> list[str]:
    """Read comma-separated skip regexes from env or fall back to defaults."""
    raw = os.getenv("CACHE_SKIP_PATTERNS", "").strip()
    if not raw:
        return list(DEFAULT_SKIP_PATTERNS)
    return [pattern.strip() for pattern in raw.split(",") if pattern.strip()]


def _parse_bool(env_var: str, default: bool) -> bool:
    raw = os.getenv(env_var)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """All tunable cache, model, reranker, and persistence settings."""

    similarity_threshold: float = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.82"))
    ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    max_cache_size: int = int(os.getenv("CACHE_MAX_SIZE", "10000"))
    search_top_k: int = int(os.getenv("CACHE_SEARCH_TOP_K", "5"))

    # Tier-1 exact normalized-string cache
    exact_cache_enabled: bool = _parse_bool("CACHE_EXACT_ENABLED", True)

    # Borderline cross-encoder reranker (runs when threshold <= sim < upper_threshold)
    reranker_enabled: bool = _parse_bool("CACHE_RERANKER_ENABLED", True)
    reranker_model_name: str = os.getenv(
        "RERANKER_MODEL_NAME", "cross-encoder/nli-deberta-v3-xsmall"
    )
    reranker_upper_threshold: float = float(
        os.getenv("CACHE_RERANKER_UPPER_THRESHOLD", "0.92")
    )
    reranker_min_entailment: float = float(
        os.getenv("CACHE_RERANKER_MIN_ENTAILMENT", "0.45")
    )
    reranker_max_contradiction: float = float(
        os.getenv("CACHE_RERANKER_MAX_CONTRADICTION", "0.35")
    )

    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))

    llm_provider: str = os.getenv("LLM_PROVIDER", "openai")
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")
    llm_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))

    persist_dir: str = os.getenv("CACHE_PERSIST_DIR", "./data/cache")
    skip_patterns: list[str] = field(default_factory=_parse_skip_patterns)
