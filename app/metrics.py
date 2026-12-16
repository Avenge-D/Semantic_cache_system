"""Prometheus metrics instrumentation for the semantic cache service."""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

_SIMILARITY_BUCKETS = (0.5, 0.7, 0.75, 0.8, 0.82, 0.85, 0.88, 0.9, 0.92, 0.95, 0.98, 1.0)


class CacheMetrics:
    """Isolated per-instance Prometheus registry and metric recorders."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "semantic_cache_requests_total",
            "Total /ask requests partitioned by namespace and outcome",
            ["namespace", "outcome"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "semantic_cache_request_latency_seconds",
            "End-to-end /ask latency in seconds",
            ["outcome"],
            registry=self.registry,
        )
        self.similarity_score = Histogram(
            "semantic_cache_similarity_score",
            "Best similarity score observed during semantic lookup",
            buckets=_SIMILARITY_BUCKETS,
            registry=self.registry,
        )
        self.active_entries = Gauge(
            "semantic_cache_entries",
            "Current number of active non-expired cache entries",
            registry=self.registry,
        )
        self.evictions_total = Counter(
            "semantic_cache_evictions_total",
            "Cache entry evictions partitioned by reason (ttl, lru)",
            ["reason"],
            registry=self.registry,
        )
        self.guard_rejections_total = Counter(
            "semantic_cache_guard_rejections_total",
            "Candidate matches rejected by safety guards (negation, reranker)",
            ["reason"],
            registry=self.registry,
        )
        self.llm_calls_saved_total = Counter(
            "semantic_cache_estimated_llm_calls_saved_total",
            "Estimated LLM API calls avoided due to exact or semantic cache hits",
            registry=self.registry,
        )

    def record_outcome(
        self,
        namespace: str,
        outcome: str,
        latency_seconds: float,
        active_count: int,
        similarity: float | None = None,
    ) -> None:
        """Record request outcome, latency, hit savings, and active gauge."""
        self.requests_total.labels(namespace=namespace, outcome=outcome).inc()
        self.request_latency_seconds.labels(outcome=outcome).observe(latency_seconds)
        self.active_entries.set(active_count)
        if similarity is not None:
            self.similarity_score.observe(similarity)
        if outcome in {"exact_hit", "semantic_hit"}:
            self.llm_calls_saved_total.inc()

    def record_eviction(self, reason: str, count: int = 1) -> None:
        """Increment eviction counter for 'ttl' or 'lru'."""
        if count > 0:
            self.evictions_total.labels(reason=reason).inc(count)

    def record_rejection(self, reason: str) -> None:
        """Increment guard rejection counter for 'negation' or 'reranker'."""
        self.guard_rejections_total.labels(reason=reason).inc()

    def set_active_entries(self, count: int) -> None:
        """Update the active entries gauge directly."""
        self.active_entries.set(count)

    def render_prometheus(self) -> tuple[bytes, str]:
        """Serialize metrics in Prometheus text exposition format."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
