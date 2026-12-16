"""Semantic cache coordinator: exact tier, FAISS semantic tier, reranker, TTL, LRU, metrics."""

from collections import OrderedDict
import json
import os
from pathlib import Path
import threading
import time
from typing import Callable

from app.config import Settings
from app.embeddings import Embedder
from app.guards import (
    compile_skip_patterns,
    has_negation_mismatch,
    normalize_prompt,
    should_skip_cache,
)
from app.llm import LLMClient
from app.metrics import CacheMetrics
from app.models import AskResponse, CacheEntry, StatsResponse
from app.reranker import Reranker
from app.vector_store import VectorStore


class SemanticCache:
    """Two-tier (exact + semantic) cache with reranking, TTL, LRU, disk persistence, and metrics."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vector_store: VectorStore,
        llm_client: LLMClient,
        reranker: Reranker | None = None,
        metrics: CacheMetrics | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm_client = llm_client
        self._reranker = reranker
        self._metrics = metrics or CacheMetrics()
        self._clock = clock or time.time

        self._skip_patterns = compile_skip_patterns(settings.skip_patterns)
        self._persist_dir = Path(settings.persist_dir)
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._exact_index: dict[tuple[str, str], int] = {}
        self._next_id: int = 1
        self._exact_hits: int = 0
        self._semantic_hits: int = 0
        self._misses: int = 0
        self._lock = threading.RLock()

        self.load()
        self._metrics.set_active_entries(len(self._entries))

    @property
    def metrics(self) -> CacheMetrics:
        """Expose the Prometheus metrics collector for /metrics."""
        return self._metrics

    def ask(self, prompt: str, namespace: str = "default") -> AskResponse:
        """Serve from exact cache, semantic cache, or LLM fallback on miss."""
        start = time.perf_counter()

        if should_skip_cache(prompt, self._skip_patterns):
            answer = self._llm_client.generate(prompt, namespace)
            with self._lock:
                self._misses += 1
                self._save_metadata()
                active_count = len(self._entries)
            latency_sec = time.perf_counter() - start
            self._metrics.record_outcome(
                namespace=namespace,
                outcome="skipped",
                latency_seconds=latency_sec,
                active_count=active_count,
            )
            return AskResponse(
                answer=answer,
                cached=False,
                similarity=0.0,
                latency_ms=round(latency_sec * 1000.0, 2),
                namespace=namespace,
                cache_tier="skipped",
            )

        now = self._clock()

        # Tier 1: O(1) normalized exact-string lookup (skips embedding inference).
        if self._settings.exact_cache_enabled:
            with self._lock:
                exact_entry = self._lookup_exact(namespace=namespace, prompt=prompt, now=now)
                if exact_entry is not None:
                    exact_entry.last_accessed_at = now
                    self._entries.move_to_end(exact_entry.entry_id)
                    self._exact_hits += 1
                    self._save_metadata()
                    active_count = len(self._entries)
                    latency_sec = time.perf_counter() - start
                    self._metrics.record_outcome(
                        namespace=namespace,
                        outcome="exact_hit",
                        latency_seconds=latency_sec,
                        active_count=active_count,
                        similarity=1.0,
                    )
                    return AskResponse(
                        answer=exact_entry.answer,
                        cached=True,
                        similarity=1.0,
                        latency_ms=round(latency_sec * 1000.0, 2),
                        namespace=namespace,
                        cache_tier="exact",
                    )

        # Tier 2: Local embedding + FAISS semantic lookup (+ optional borderline reranker).
        query_vector = self._embedder.embed(prompt)
        now = self._clock()
        best_similarity = 0.0

        with self._lock:
            match_entry, match_score, best_similarity = self._find_valid_match(
                namespace=namespace,
                query_prompt=prompt,
                query_vector=query_vector,
                now=now,
            )
            if match_entry is not None:
                match_entry.last_accessed_at = now
                self._entries.move_to_end(match_entry.entry_id)
                self._semantic_hits += 1
                self._save_metadata()
                active_count = len(self._entries)
                latency_sec = time.perf_counter() - start
                self._metrics.record_outcome(
                    namespace=namespace,
                    outcome="semantic_hit",
                    latency_seconds=latency_sec,
                    active_count=active_count,
                    similarity=match_score,
                )
                return AskResponse(
                    answer=match_entry.answer,
                    cached=True,
                    similarity=round(match_score, 4),
                    latency_ms=round(latency_sec * 1000.0, 2),
                    namespace=namespace,
                    cache_tier="semantic",
                )

        # Call LLM outside the lock so concurrent requests are not blocked on network I/O.
        answer = self._llm_client.generate(prompt, namespace)
        write_time = self._clock()

        with self._lock:
            self._misses += 1
            self._store_entry(
                namespace=namespace,
                prompt=prompt,
                answer=answer,
                vector=query_vector,
                now=write_time,
            )
            self.save()
            active_count = len(self._entries)

        latency_sec = time.perf_counter() - start
        self._metrics.record_outcome(
            namespace=namespace,
            outcome="miss",
            latency_seconds=latency_sec,
            active_count=active_count,
            similarity=best_similarity,
        )
        return AskResponse(
            answer=answer,
            cached=False,
            similarity=round(best_similarity, 4),
            latency_ms=round(latency_sec * 1000.0, 2),
            namespace=namespace,
            cache_tier="miss",
        )

    def stats(self) -> StatsResponse:
        """Return cache hit/miss counters and active entry count."""
        with self._lock:
            if self._purge_expired(self._clock()) > 0:
                self.save()
            self._metrics.set_active_entries(len(self._entries))
            total_hits = self._exact_hits + self._semantic_hits
            total = total_hits + self._misses
            hit_rate = round(total_hits / total, 4) if total > 0 else 0.0
            return StatsResponse(
                hits=total_hits,
                exact_hits=self._exact_hits,
                semantic_hits=self._semantic_hits,
                misses=self._misses,
                hit_rate=hit_rate,
                estimated_llm_calls_saved=total_hits,
                total_entries=len(self._entries),
            )

    def _lookup_exact(self, namespace: str, prompt: str, now: float) -> CacheEntry | None:
        key = (namespace, normalize_prompt(prompt))
        entry_id = self._exact_index.get(key)
        if entry_id is None:
            return None
        entry = self._entries.get(entry_id)
        if entry is None:
            self._exact_index.pop(key, None)
            return None
        if now >= entry.expires_at:
            self._delete_entry(entry_id, reason="ttl")
            return None
        return entry

    def _find_valid_match(
        self,
        namespace: str,
        query_prompt: str,
        query_vector,
        now: float,
    ) -> tuple[CacheEntry | None, float, float]:
        """Search vector store while enforcing TTL, negation polarity, and borderline reranking."""
        best_similarity = 0.0
        # Retry once if expired hits were evicted so valid older entries are not masked.
        for _ in range(2):
            evicted_expired = False
            matches = self._vector_store.search(
                namespace=namespace,
                vector=query_vector,
                top_k=self._settings.search_top_k,
            )
            for match in matches:
                entry = self._entries.get(match.entry_id)
                if entry is None:
                    self._vector_store.delete(namespace, match.entry_id)
                    continue
                if now >= entry.expires_at:
                    self._delete_entry(entry.entry_id, reason="ttl")
                    evicted_expired = True
                    continue

                if match.score > best_similarity:
                    best_similarity = match.score

                if match.score < self._settings.similarity_threshold:
                    return None, 0.0, best_similarity

                if has_negation_mismatch(query_prompt, entry.prompt):
                    self._metrics.record_rejection("negation")
                    continue

                if (
                    self._reranker is not None
                    and match.score < self._settings.reranker_upper_threshold
                ):
                    equivalent, _ = self._reranker.is_equivalent(query_prompt, entry.prompt)
                    if not equivalent:
                        self._metrics.record_rejection("reranker")
                        continue

                return entry, match.score, best_similarity

            if not evicted_expired:
                break

        return None, 0.0, best_similarity

    def _store_entry(
        self,
        namespace: str,
        prompt: str,
        answer: str,
        vector,
        now: float,
    ) -> None:
        """Insert a new cache entry after purging expired items and enforcing LRU max size."""
        self._purge_expired(now)

        while len(self._entries) >= self._settings.max_cache_size:
            oldest_id, _ = self._entries.popitem(last=False)
            self._remove_entry_indexes(oldest_id, reason="lru")

        entry_id = self._next_id
        self._next_id += 1
        entry = CacheEntry(
            entry_id=entry_id,
            namespace=namespace,
            prompt=prompt,
            answer=answer,
            created_at=now,
            expires_at=now + self._settings.ttl_seconds,
            last_accessed_at=now,
        )
        self._entries[entry_id] = entry
        self._exact_index[(namespace, normalize_prompt(prompt))] = entry_id
        self._vector_store.add(namespace, entry_id, vector)

    def _remove_entry_indexes(
        self,
        entry_id: int,
        reason: str | None = None,
        removed_entry: CacheEntry | None = None,
    ) -> None:
        if removed_entry is not None:
            exact_key = (removed_entry.namespace, normalize_prompt(removed_entry.prompt))
            if self._exact_index.get(exact_key) == entry_id:
                del self._exact_index[exact_key]
            self._vector_store.delete(removed_entry.namespace, entry_id)
        if reason is not None:
            self._metrics.record_eviction(reason)

    def _delete_entry(self, entry_id: int, reason: str | None = None) -> None:
        entry = self._entries.pop(entry_id, None)
        if entry is not None:
            self._remove_entry_indexes(entry_id, reason=reason, removed_entry=entry)

    def _purge_expired(self, now: float) -> int:
        expired_ids = [
            entry_id
            for entry_id, entry in self._entries.items()
            if now >= entry.expires_at
        ]
        for entry_id in expired_ids:
            self._delete_entry(entry_id, reason="ttl")
        return len(expired_ids)

    def save(self) -> None:
        """Persist both metadata entries and vector store indexes to disk."""
        with self._lock:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._save_metadata()
            self._vector_store.save(self._persist_dir)

    def _save_metadata(self) -> None:
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "next_id": self._next_id,
            "hits": self._exact_hits + self._semantic_hits,
            "exact_hits": self._exact_hits,
            "semantic_hits": self._semantic_hits,
            "misses": self._misses,
            "entries": [entry.to_dict() for entry in self._entries.values()],
        }
        target = self._persist_dir / "entries.json"
        tmp_target = self._persist_dir / "entries.json.tmp"
        tmp_target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_target, target)

    def load(self) -> None:
        """Restore metadata, exact index, and vector indexes from disk, dropping expired entries."""
        entries_path = self._persist_dir / "entries.json"
        if not entries_path.exists():
            return

        with self._lock:
            self._vector_store.load(self._persist_dir)
            raw = json.loads(entries_path.read_text(encoding="utf-8"))
            self._next_id = int(raw.get("next_id", 1))
            legacy_hits = int(raw.get("hits", 0))
            self._exact_hits = int(raw.get("exact_hits", 0))
            self._semantic_hits = int(raw.get("semantic_hits", legacy_hits))
            self._misses = int(raw.get("misses", 0))

            restored = [CacheEntry.from_dict(item) for item in raw.get("entries", [])]
            restored.sort(key=lambda e: e.last_accessed_at)

            now = self._clock()
            self._entries.clear()
            self._exact_index.clear()
            dropped = 0
            for entry in restored:
                if now >= entry.expires_at:
                    self._vector_store.delete(entry.namespace, entry.entry_id)
                    dropped += 1
                else:
                    self._entries[entry.entry_id] = entry
                    self._exact_index[(entry.namespace, normalize_prompt(entry.prompt))] = (
                        entry.entry_id
                    )

            if dropped > 0:
                self._metrics.record_eviction("ttl", count=dropped)
                self.save()
            self._metrics.set_active_entries(len(self._entries))
