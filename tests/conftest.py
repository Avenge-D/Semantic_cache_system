"""Pytest fixtures providing shared embedder, reranker, fake clock, and mock LLM."""

from pathlib import Path
import pytest

from app.cache import SemanticCache
from app.config import Settings
from app.embeddings import SentenceTransformerEmbedder
from app.llm import LLMClient
from app.metrics import CacheMetrics
from app.reranker import CrossEncoderReranker, Reranker
from app.vector_store import FaissVectorStore


class FakeClock:
    """Controllable wall clock for deterministic TTL and LRU tests."""

    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RecordingLLMClient(LLMClient):
    """Mock LLM client that counts invocations and returns deterministic answers."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate(self, prompt: str, namespace: str) -> str:
        self.calls.append((namespace, prompt))
        return f"llm-answer[{namespace}]: {prompt}"


@pytest.fixture(scope="session")
def embedder() -> SentenceTransformerEmbedder:
    """Load the local sentence-transformers model once per test session."""
    return SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2", dimension=384)


@pytest.fixture(scope="session")
def cross_encoder_reranker() -> CrossEncoderReranker:
    """Load the local cross-encoder NLI reranker once per test session."""
    return CrossEncoderReranker(
        model_name="cross-encoder/nli-deberta-v3-xsmall",
        min_entailment=0.45,
        max_contradiction=0.35,
    )


@pytest.fixture
def fake_clock() -> FakeClock:
    """Provide an isolated controllable clock per test."""
    return FakeClock()


@pytest.fixture
def mock_llm() -> RecordingLLMClient:
    """Provide a mock LLM that records calls."""
    return RecordingLLMClient()


@pytest.fixture
def make_cache(
    tmp_path: Path,
    embedder: SentenceTransformerEmbedder,
    cross_encoder_reranker: CrossEncoderReranker,
    fake_clock: FakeClock,
    mock_llm: RecordingLLMClient,
):
    """Factory fixture to build SemanticCache instances with custom settings."""

    def _build(
        similarity_threshold: float = 0.82,
        ttl_seconds: int = 3600,
        max_cache_size: int = 100,
        persist_subdir: str = "cache",
        exact_cache_enabled: bool = True,
        reranker_enabled: bool = True,
        reranker_upper_threshold: float = 0.92,
        reranker_override: Reranker | None = None,
        embedder_override=None,
    ) -> SemanticCache:
        settings = Settings(
            similarity_threshold=similarity_threshold,
            ttl_seconds=ttl_seconds,
            max_cache_size=max_cache_size,
            persist_dir=str(tmp_path / persist_subdir),
            exact_cache_enabled=exact_cache_enabled,
            reranker_enabled=reranker_enabled,
            reranker_upper_threshold=reranker_upper_threshold,
        )
        active_embedder = embedder_override or embedder
        store = FaissVectorStore(dimension=active_embedder.dimension)
        active_reranker = (
            reranker_override
            if reranker_override is not None
            else (cross_encoder_reranker if reranker_enabled else None)
        )
        return SemanticCache(
            settings=settings,
            embedder=active_embedder,
            vector_store=store,
            llm_client=mock_llm,
            reranker=active_reranker,
            metrics=CacheMetrics(),
            clock=fake_clock,
        )

    return _build
