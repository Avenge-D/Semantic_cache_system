"""Fast deterministic unit tests (no ML model downloads or native FAISS required)."""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np

from app.cache import SemanticCache
from app.config import Settings
from app.embeddings import Embedder, normalize_vector
from app.guards import has_negation_mismatch, normalize_prompt
from app.llm import LLMClient
from app.main import create_app
from app.metrics import CacheMetrics
from app.models import VectorMatch
from app.reranker import Reranker
from app.vector_store import VectorStore


class DeterministicEmbedder(Embedder):
    """Maps test phrases onto explicit unit vectors to control cosine similarity."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def dimension(self) -> int:
        return 4

    def embed(self, text: str) -> np.ndarray:
        self.calls += 1
        lower = text.lower()
        if "password" in lower and "borderline" in lower:
            # Cosine similarity with [1, 0, 0, 0] is 0.86 (inside [0.82, 0.92) band)
            return normalize_vector(np.array([0.86, 0.5103, 0.0, 0.0], dtype=np.float32))
        if "password" in lower:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if "hours" in lower or "open" in lower:
            return normalize_vector(np.array([0.0, 0.96, 0.28, 0.0], dtype=np.float32))
        if "order" in lower:
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        if "refund" in lower:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return normalize_vector(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32))


class InMemoryVectorStore(VectorStore):
    """Pure-Python per-namespace vector store for fast unit tests."""

    def __init__(self) -> None:
        self._data: dict[str, dict[int, np.ndarray]] = {}

    def add(self, namespace: str, entry_id: int, vector: np.ndarray) -> None:
        self._data.setdefault(namespace, {})[entry_id] = normalize_vector(vector)

    def search(self, namespace: str, vector: np.ndarray, top_k: int = 5) -> list[VectorMatch]:
        q = normalize_vector(vector)
        scored = [
            (eid, max(0.0, min(1.0, float(np.dot(q, vec)))))
            for eid, vec in self._data.get(namespace, {}).items()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [VectorMatch(entry_id=eid, score=score) for eid, score in scored[:top_k]]

    def delete(self, namespace: str, entry_id: int) -> None:
        ns_map = self._data.get(namespace)
        if ns_map is not None:
            ns_map.pop(entry_id, None)

    def count(self, namespace: str | None = None) -> int:
        if namespace is not None:
            return len(self._data.get(namespace, {}))
        return sum(len(ns_map) for ns_map in self._data.values())

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        serializable = {
            ns: {str(eid): vec.tolist() for eid, vec in ns_map.items()}
            for ns, ns_map in self._data.items()
        }
        (directory / "inmem_vectors.json").write_text(json.dumps(serializable), encoding="utf-8")

    def load(self, directory: Path) -> None:
        path = directory / "inmem_vectors.json"
        if not path.exists():
            return
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._data = {
            ns: {int(eid): np.array(vec, dtype=np.float32) for eid, vec in ns_map.items()}
            for ns, ns_map in raw.items()
        }


class UnitLLM(LLMClient):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate(self, prompt: str, namespace: str) -> str:
        self.calls.append((namespace, prompt))
        return f"answer[{namespace}]: {prompt}"


class UnitReranker(Reranker):
    def __init__(self, accept: bool = True) -> None:
        self.accept = accept
        self.calls: list[tuple[str, str]] = []

    def is_equivalent(self, query: str, candidate: str) -> tuple[bool, float]:
        self.calls.append((query, candidate))
        return self.accept, (0.95 if self.accept else 0.1)


def _build_unit_cache(
    tmp_path: Path,
    *,
    ttl_seconds: int = 60,
    max_cache_size: int = 10,
    reranker: Reranker | None = None,
    clock_ref: list[float] | None = None,
) -> tuple[SemanticCache, DeterministicEmbedder, UnitLLM, list[float]]:
    now = clock_ref if clock_ref is not None else [1_700_000_000.0]
    embedder = DeterministicEmbedder()
    llm = UnitLLM()
    settings = Settings(
        similarity_threshold=0.82,
        ttl_seconds=ttl_seconds,
        max_cache_size=max_cache_size,
        reranker_upper_threshold=0.92,
        persist_dir=str(tmp_path / "cache"),
    )
    cache = SemanticCache(
        settings=settings,
        embedder=embedder,
        vector_store=InMemoryVectorStore(),
        llm_client=llm,
        reranker=reranker,
        metrics=CacheMetrics(),
        clock=lambda: now[0],
    )
    return cache, embedder, llm, now


def test_normalize_and_negation_helpers() -> None:
    assert normalize_prompt("  How   DO I reset? ") == "how do i reset?"
    assert has_negation_mismatch("cancel my order", "don't cancel my order") is True
    assert has_negation_mismatch("do not cancel my order", "don't cancel my order") is False


def test_two_tier_exact_then_semantic_hit(tmp_path: Path) -> None:
    cache, embedder, llm, _ = _build_unit_cache(tmp_path)

    miss = cache.ask("How do I reset my password?", namespace="faq")
    assert miss.cached is False and miss.cache_tier == "miss"
    assert embedder.calls == 1

    exact = cache.ask("  how   do i RESET my password? ", namespace="faq")
    assert exact.cached is True and exact.cache_tier == "exact"
    assert exact.similarity == 1.0
    assert embedder.calls == 1  # Exact tier skipped embedding inference

    semantic = cache.ask("Forgot my password reset steps", namespace="faq")
    assert semantic.cached is True and semantic.cache_tier == "semantic"
    assert embedder.calls == 2
    assert len(llm.calls) == 1


def test_negation_and_borderline_reranker_rejections(tmp_path: Path) -> None:
    reranker = UnitReranker(accept=False)
    cache, _, llm, _ = _build_unit_cache(tmp_path, reranker=reranker)

    cache.ask("cancel my order", namespace="orders")
    neg_miss = cache.ask("don't cancel my order", namespace="orders")
    assert neg_miss.cached is False

    cache.ask("How do I reset my password?", namespace="faq")
    rerank_miss = cache.ask("Reset password borderline query", namespace="faq")
    assert rerank_miss.cached is False
    assert len(reranker.calls) == 1
    assert len(llm.calls) == 4


def test_ttl_lru_namespace_and_skip_rules(tmp_path: Path) -> None:
    cache, _, llm, now = _build_unit_cache(tmp_path, ttl_seconds=60, max_cache_size=2)

    # Skip rule bypasses both tiers
    s1 = cache.ask("What is the weather today?", namespace="a")
    s2 = cache.ask("What is the weather today?", namespace="a")
    assert s1.cache_tier == "skipped" and s2.cache_tier == "skipped"

    # Namespace isolation
    r_a = cache.ask("How do I get a refund?", namespace="tenant-a")
    r_b = cache.ask("How do I get a refund?", namespace="tenant-b")
    assert r_a.cached is False and r_b.cached is False
    assert r_a.answer != r_b.answer

    # LRU eviction when max_cache_size=2
    cache.ask("How do I get a refund?", namespace="tenant-a")  # promotes tenant-a
    cache.ask("What are support hours?", namespace="tenant-a")  # evicts tenant-b
    evicted = cache.ask("How do I get a refund?", namespace="tenant-b")
    assert evicted.cached is False

    # TTL expiry on read
    now[0] += 61.0
    expired = cache.ask("What are support hours?", namespace="tenant-a")
    assert expired.cached is False
    assert len(llm.calls) >= 6


def test_persistence_and_http_endpoints(tmp_path: Path) -> None:
    cache, _, _, now = _build_unit_cache(tmp_path)
    app = create_app(cache_override=cache)

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        first = client.post("/ask", json={"prompt": "How do I get a refund?", "namespace": "billing"}).json()
        second = client.post("/ask", json={"prompt": "how do i get a refund?", "namespace": "billing"}).json()
        assert first["cached"] is False
        assert second["cached"] is True and second["cache_tier"] == "exact"

        stats = client.get("/stats").json()
        assert stats["exact_hits"] == 1 and stats["misses"] == 1

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "semantic_cache_requests_total" in metrics.text
        assert "semantic_cache_estimated_llm_calls_saved_total 1.0" in metrics.text

    # Simulate restart with fresh SemanticCache pointing to same directory
    restarted, _, _, _ = _build_unit_cache(tmp_path, clock_ref=now)
    assert restarted.stats().exact_hits == 1
    hit_after_restart = restarted.ask("How do I get a refund?", namespace="billing")
    assert hit_after_restart.cached is True
