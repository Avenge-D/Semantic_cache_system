"""Comprehensive tests for two-tier caching, reranking, pitfalls, eviction, persistence, and metrics."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.embeddings import Embedder
from app.main import create_app
from app.reranker import Reranker
from tests.test_pairs import NEAR_MISS_PAIRS, PARAPHRASE_PAIRS


class SpyEmbedder(Embedder):
    """Wraps an Embedder to count how many times embed() was called."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def embed(self, text: str) -> np.ndarray:
        self.calls += 1
        return self._inner.embed(text)


class StubReranker(Reranker):
    """Deterministic reranker stub to verify borderline band behavior."""

    def __init__(self, accept: bool) -> None:
        self.accept = accept
        self.calls: list[tuple[str, str]] = []

    def is_equivalent(self, query: str, candidate: str) -> tuple[bool, float]:
        self.calls.append((query, candidate))
        return self.accept, 0.99 if self.accept else 0.05


@pytest.mark.parametrize("cached_prompt,query_prompt", PARAPHRASE_PAIRS)
def test_paraphrase_pairs_hit_cache(make_cache, mock_llm, cached_prompt: str, query_prompt: str) -> None:
    """Paraphrased queries with identical intent must hit the semantic cache."""
    cache = make_cache()

    first = cache.ask(cached_prompt, namespace="faq")
    second = cache.ask(query_prompt, namespace="faq")

    assert first.cached is False
    assert first.cache_tier == "miss"
    assert second.cached is True
    assert second.cache_tier == "semantic"
    assert second.answer == first.answer
    assert second.similarity >= 0.82
    assert len(mock_llm.calls) == 1


@pytest.mark.parametrize("cached_prompt,query_prompt", NEAR_MISS_PAIRS)
def test_near_miss_pairs_miss_cache(make_cache, mock_llm, cached_prompt: str, query_prompt: str) -> None:
    """Near-miss and negated queries must NOT falsely hit the semantic cache."""
    cache = make_cache()

    first = cache.ask(cached_prompt, namespace="faq")
    second = cache.ask(query_prompt, namespace="faq")

    assert first.cached is False
    assert second.cached is False
    assert second.cache_tier == "miss"
    assert second.answer != first.answer
    assert len(mock_llm.calls) == 2


def test_exact_tier_hits_without_embedding(make_cache, embedder, mock_llm) -> None:
    """Normalized identical queries hit tier-1 exact cache and skip embedding inference."""
    spy_embedder = SpyEmbedder(embedder)
    cache = make_cache(embedder_override=spy_embedder)

    first = cache.ask("How do I reset my password?", namespace="faq")
    assert first.cached is False
    assert spy_embedder.calls == 1

    exact = cache.ask("   how   do i RESET my password? ", namespace="faq")
    assert exact.cached is True
    assert exact.cache_tier == "exact"
    assert exact.similarity == 1.0
    assert exact.answer == first.answer
    assert spy_embedder.calls == 1
    assert len(mock_llm.calls) == 1

    stats = cache.stats()
    assert stats.exact_hits == 1
    assert stats.semantic_hits == 0
    assert stats.hits == 1


def test_exact_tier_enforces_ttl_and_lru_cleanup(make_cache, fake_clock, mock_llm) -> None:
    """Expired exact entries must miss and refresh instead of serving stale answers."""
    cache = make_cache(ttl_seconds=30)

    first = cache.ask("How do I reset my password?", namespace="faq")
    assert first.cached is False

    fake_clock.advance(31)
    expired = cache.ask("how do i reset my password?", namespace="faq")
    assert expired.cached is False
    assert expired.cache_tier == "miss"
    assert len(mock_llm.calls) == 2


def test_borderline_reranker_invoked_only_in_band(make_cache, mock_llm) -> None:
    """Reranker verifies matches in [threshold, upper_threshold) and skips >= upper_threshold."""
    rejecting_reranker = StubReranker(accept=False)
    cache = make_cache(
        similarity_threshold=0.80,
        reranker_upper_threshold=0.95,
        reranker_override=rejecting_reranker,
    )

    cache.ask("How do I reset my password?", namespace="faq")
    # Paraphrase similarity is typically ~0.84-0.91 (inside [0.80, 0.95) band)
    rejected = cache.ask("I forgot my password, how do I reset it?", namespace="faq")

    assert len(rejecting_reranker.calls) == 1
    assert rejected.cached is False
    assert len(mock_llm.calls) == 2

    metrics_text, _ = cache.metrics.render_prometheus()
    assert b'semantic_cache_guard_rejections_total{reason="reranker"} 1.0' in metrics_text


def test_ttl_expiry_enforced_on_read(make_cache, fake_clock, mock_llm) -> None:
    """Expired entries must never be served on read and must trigger a fresh LLM call."""
    cache = make_cache(ttl_seconds=60)

    first = cache.ask("What are your customer support hours?", namespace="faq")
    assert first.cached is False

    # Still valid at +30s
    fake_clock.advance(30)
    valid_hit = cache.ask("What hours is customer support open?", namespace="faq")
    assert valid_hit.cached is True

    # Expired at +61s total
    fake_clock.advance(31)
    expired_miss = cache.ask("What hours is customer support open?", namespace="faq")
    assert expired_miss.cached is False
    assert len(mock_llm.calls) == 2


def test_namespace_isolation(make_cache, mock_llm) -> None:
    """Identical prompts in different namespaces must remain strictly isolated."""
    cache = make_cache()

    resp_a = cache.ask("How do I request a refund?", namespace="tenant-a")
    resp_b = cache.ask("How do I request a refund?", namespace="tenant-b")

    assert resp_a.cached is False
    assert resp_b.cached is False
    assert resp_a.answer != resp_b.answer
    assert len(mock_llm.calls) == 2

    repeat_a = cache.ask("How can I get a refund?", namespace="tenant-a")
    assert repeat_a.cached is True
    assert repeat_a.answer == resp_a.answer


def test_lru_eviction_policy(make_cache, fake_clock, mock_llm) -> None:
    """When max_cache_size is reached, the least-recently-used entry is evicted."""
    cache = make_cache(max_cache_size=2)

    cache.ask("How do I reset my password?", namespace="faq")
    fake_clock.advance(1)
    cache.ask("What are your customer support hours?", namespace="faq")
    fake_clock.advance(1)

    # Touch the first entry via exact tier so the second entry becomes LRU.
    hit = cache.ask("How do I reset my password?", namespace="faq")
    assert hit.cached is True
    assert hit.cache_tier == "exact"
    fake_clock.advance(1)

    # Insert a third entry, evicting "What are your customer support hours?".
    cache.ask("Do you offer a student discount?", namespace="faq")

    assert cache.stats().total_entries == 2
    evicted = cache.ask("What are your customer support hours?", namespace="faq")
    assert evicted.cached is False
    assert len(mock_llm.calls) == 4


def test_skip_rule_for_time_sensitive_and_personalized_queries(make_cache, mock_llm) -> None:
    """Queries matching time-sensitive or personalized rules must bypass both cache tiers."""
    cache = make_cache()

    r1 = cache.ask("What is the weather today?", namespace="general")
    r2 = cache.ask("What is the weather today?", namespace="general")
    r3 = cache.ask("Show me my account balance", namespace="general")
    r4 = cache.ask("Show me my account balance", namespace="general")

    assert all(r.cached is False and r.cache_tier == "skipped" for r in (r1, r2, r3, r4))
    assert len(mock_llm.calls) == 4
    assert cache.stats().total_entries == 0


def test_disk_persistence_survives_restart(make_cache, mock_llm) -> None:
    """Restarting SemanticCache with the same persist_dir retains exact + semantic entries and stats."""
    cache_first = make_cache(persist_subdir="persisted")
    first = cache_first.ask("Where can I download my invoice?", namespace="billing")
    assert first.cached is False
    cache_first.save()

    # Simulate process restart with a brand new SemanticCache + FaissVectorStore
    cache_restarted = make_cache(persist_subdir="persisted")
    semantic_hit = cache_restarted.ask("How do I download my invoice?", namespace="billing")
    exact_hit = cache_restarted.ask("where can i download my invoice?", namespace="billing")

    assert semantic_hit.cached is True
    assert semantic_hit.cache_tier == "semantic"
    assert exact_hit.cached is True
    assert exact_hit.cache_tier == "exact"
    assert len(mock_llm.calls) == 1

    stats = cache_restarted.stats()
    assert stats.semantic_hits == 1
    assert stats.exact_hits == 1
    assert stats.hits == 2
    assert stats.misses == 1
    assert stats.estimated_llm_calls_saved == 2


def test_fastapi_endpoints_and_prometheus_metrics(make_cache) -> None:
    """Verify /health, /ask, /stats, and /metrics HTTP endpoints end-to-end."""
    cache = make_cache()
    app = create_app(cache_override=cache)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        miss = client.post(
            "/ask",
            json={"prompt": "Do you offer a student discount?", "namespace": "pricing"},
        )
        assert miss.status_code == 200
        miss_body = miss.json()
        assert miss_body["cached"] is False
        assert miss_body["cache_tier"] == "miss"

        semantic_hit = client.post(
            "/ask",
            json={
                "prompt": "Is there a student discount available?",
                "namespace": "pricing",
            },
        )
        assert semantic_hit.status_code == 200
        semantic_body = semantic_hit.json()
        assert semantic_body["cached"] is True
        assert semantic_body["cache_tier"] == "semantic"
        assert semantic_body["answer"] == miss_body["answer"]

        exact_hit = client.post(
            "/ask",
            json={
                "prompt": "do you offer a student discount?",
                "namespace": "pricing",
            },
        )
        assert exact_hit.status_code == 200
        exact_body = exact_hit.json()
        assert exact_body["cached"] is True
        assert exact_body["cache_tier"] == "exact"
        assert exact_body["similarity"] == 1.0

        stats = client.get("/stats")
        assert stats.status_code == 200
        stats_body = stats.json()
        assert stats_body["exact_hits"] == 1
        assert stats_body["semantic_hits"] == 1
        assert stats_body["hits"] == 2
        assert stats_body["misses"] == 1
        assert stats_body["estimated_llm_calls_saved"] == 2

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "text/plain" in metrics.headers["content-type"]
        body_text = metrics.text
        assert "semantic_cache_requests_total" in body_text
        assert "semantic_cache_request_latency_seconds_bucket" in body_text
        assert "semantic_cache_entries 1.0" in body_text
        assert "semantic_cache_estimated_llm_calls_saved_total 2.0" in body_text
