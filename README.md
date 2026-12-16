# Semantic Cache Service

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-0467DF)](https://github.com/facebookresearch/faiss)
[![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

A standalone **FastAPI semantic cache** that sits in front of an LLM API to cut latency and API costs. It combines an **O(1) normalized exact cache**, local **`all-MiniLM-L6-v2` + per-namespace FAISS (`IndexFlatIP`)** vector search, a **borderline NLI cross-encoder reranker**, **TTL + LRU eviction**, **atomic disk persistence**, and **Prometheus/Grafana observability**.

---

## Table of Contents

- [Architecture](#architecture)
- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [Option 1: Docker Compose (Recommended)](#option-1-docker-compose-recommended)
  - [Option 2: Local Python](#option-2-local-python)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Testing & Threshold Tuning](#testing--threshold-tuning)
- [Observability (Prometheus & Grafana)](#observability-prometheus--grafana)
- [Swapping FAISS for Qdrant](#swapping-faiss-for-qdrant)

---

## Architecture

```mermaid
flowchart TD
    A["POST /ask {prompt, namespace}"] --> B{"Matches skip_patterns?<br/>(e.g. today, my account)"}
    B -- Yes --> L["Call LLM directly<br/>(cache_tier = skipped)"]
    B -- No --> C{"Tier 1: Exact Cache<br/>(namespace, normalized prompt)"}
    C -- "Valid & not expired" --> H1["Cache Hit (exact)<br/>similarity = 1.0, LRU promote"]
    C -- Miss / Expired --> D["Embed with all-MiniLM-L6-v2<br/>+ Search namespace FAISS IndexFlatIP"]
    D --> E{"TTL valid &<br/>score >= similarity_threshold?"}
    E -- No --> M["Call LLM -> Store entry -> Save to disk<br/>(cache_tier = miss)"]
    E -- Yes --> F{"Negation polarity match?"}
    F -- Mismatch --> M
    F -- Match --> G{"score < reranker_upper_threshold?"}
    G -- "No (>= 0.92 fast path)" --> H2["Cache Hit (semantic)<br/>LRU promote"]
    G -- "Yes (borderline band)" --> R{"CrossEncoder NLI<br/>is_equivalent?"}
    R -- Yes --> H2
    R -- No --> M
```

---

## Features

- **Two-tier caching (`exact` + `semantic`)**: Canonicalized repeat queries (`"  How DO I reset? "`) hit an O(1) in-memory map without running embedding inference (`cache_tier="exact"`, `similarity=1.0`). Paraphrases fall through to semantic vector lookup (`cache_tier="semantic"`).
- **Borderline cross-encoder reranker**: Candidates scoring in `[similarity_threshold, reranker_upper_threshold)` (`0.82`–`0.92` by default) are verified with `cross-encoder/nli-deberta-v3-xsmall` to reject subtle antonym/near-miss pairs such as `"upgrade my subscription plan"` vs. `"downgrade my subscription plan"`.
- **Negation polarity guard**: Catches opposite-polarity pairs like `"cancel my order"` vs. `"don't cancel my order"` that embed close together in dense vector space.
- **Configurable skip rules**: Bypasses both cache tiers for time-sensitive or personalized queries (`"today"`, `"my account"`, etc.) via regex patterns in config.
- **Namespace isolation**: Each `namespace` (tenant, model, or system-prompt hash) has its own isolated FAISS `IndexIDMap(IndexFlatIP)` index—preventing cross-contamination and top-k crowding.
- **TTL + global LRU eviction**: Expired entries are rejected and evicted on read; once `max_cache_size` is reached, the least-recently-used entry is evicted globally across namespaces.
- **Atomic disk persistence**: Metadata (`entries.json`) and per-namespace FAISS indexes (`ns_*.faiss`) are written atomically (`os.replace`) so restarts preserve cached entries and hit/miss stats.
- **Swappable vector store**: `SemanticCache` depends only on the `VectorStore` ABC in [`app/vector_store.py`](app/vector_store.py).

---

## Project Structure

```text
semantic_cache_system/
├── app/
│   ├── __init__.py
│   ├── cache.py            # Two-tier cache coordinator (TTL, LRU, persistence, metrics)
│   ├── config.py           # Centralized Settings loaded from environment / .env
│   ├── embeddings.py       # Embedder ABC + local SentenceTransformerEmbedder
│   ├── guards.py           # Prompt normalization, skip regexes, negation polarity check
│   ├── llm.py              # LLMClient ABC + OpenAILLMClient
│   ├── main.py             # FastAPI app (/health, /ask, /stats, /metrics)
│   ├── metrics.py          # Isolated Prometheus CollectorRegistry & recorders
│   ├── models.py           # Pydantic request/response schemas & CacheEntry
│   ├── reranker.py         # Reranker ABC + CrossEncoderReranker (NLI/STS)
│   └── vector_store.py     # VectorStore ABC + per-namespace FaissVectorStore
├── monitoring/
│   ├── prometheus.yml
│   ├── grafana_dashboard.json
│   └── grafana/provisioning/
│       ├── dashboards/dashboards.yml
│       └── datasources/prometheus.yml
├── scripts/
│   └── sweep_threshold.py  # Threshold sweep (0.80–0.98) printing precision, recall, F1
├── tests/
│   ├── conftest.py         # Shared session models, FakeClock, RecordingLLMClient
│   ├── test_pairs.py       # Paraphrase (HIT) & near-miss (MISS) evaluation pairs
│   ├── test_cache.py       # Full integration tests with real models + FAISS
│   └── test_unit.py        # Fast deterministic unit tests (no model download needed)
├── .env.example
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quick Start

### Option 1: Docker Compose (Recommended)

Starts the FastAPI service, Prometheus, and Grafana with the dashboard pre-provisioned:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...
docker compose up --build
```

Once running:
- **API & Swagger UI:** `http://localhost:8000/docs`
- **Prometheus:** `http://localhost:9090`
- **Grafana:** `http://localhost:3000` (login: `admin` / `admin`, dashboard: **Semantic Cache Overview**)

### Option 2: Local Python

Requires Python 3.11+:

```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> **Windows note:** On Windows machines with Application Control / Smart App Control enabled, native `.pyd` extensions in `faiss-cpu` (`_swigfaiss.pyd`) or `regex` (`_regex.pyd`) may be blocked locally. Use **Option 1 (Docker Compose)** or WSL2 if you hit a DLL load policy error.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness probe returning `{"status": "ok"}` |
| `POST` | `/ask` | Check exact + semantic cache, or call LLM on miss |
| `GET` | `/stats` | Return hit/miss breakdown, hit rate, saved calls, and active entries |
| `GET` | `/metrics` | Prometheus text exposition endpoint |

### `POST /ask`

1. **First request (cache miss — calls the LLM):**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"prompt": "How do I reset my password?", "namespace": "faq"}'
```

```json
{
  "answer": "Go to Settings -> Security -> Reset Password...",
  "cached": false,
  "similarity": 0.0,
  "latency_ms": 642.15,
  "namespace": "faq",
  "cache_tier": "miss"
}
```

2. **Paraphrased request (semantic cache hit — skips the LLM):**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"prompt": "I forgot my password, how do I reset it?", "namespace": "faq"}'
```

```json
{
  "answer": "Go to Settings -> Security -> Reset Password...",
  "cached": true,
  "similarity": 0.8912,
  "latency_ms": 18.4,
  "namespace": "faq",
  "cache_tier": "semantic"
}
```

3. **Repeated normalized request (exact-tier hit — skips embedding, FAISS, and LLM):**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"prompt": "how do i reset my password?", "namespace": "faq"}'
```

```json
{
  "answer": "Go to Settings -> Security -> Reset Password...",
  "cached": true,
  "similarity": 1.0,
  "latency_ms": 0.42,
  "namespace": "faq",
  "cache_tier": "exact"
}
```

### `GET /stats`

```bash
curl http://localhost:8000/stats
```

```json
{
  "hits": 2,
  "exact_hits": 1,
  "semantic_hits": 1,
  "misses": 1,
  "hit_rate": 0.6667,
  "estimated_llm_calls_saved": 2,
  "total_entries": 1
}
```

---

## Configuration

All tunable parameters live in [`app/config.py`](app/config.py) and can be overridden in `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | `""` | OpenAI API key (required on cache misses) |
| `LLM_PROVIDER` | `openai` | Configured LLM provider label |
| `LLM_MODEL_NAME` | `gpt-4o-mini` | Chat completion model |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence-Transformers embedding model |
| `EMBEDDING_DIM` | `384` | Vector dimensionality |
| `CACHE_EXACT_ENABLED` | `true` | Enable/disable Tier-1 normalized exact cache |
| `CACHE_SIMILARITY_THRESHOLD` | `0.82` | Minimum cosine similarity for a semantic hit |
| `CACHE_TTL_SECONDS` | `3600` | Entry time-to-live in seconds (enforced on read) |
| `CACHE_MAX_SIZE` | `10000` | Global max entries before LRU eviction |
| `CACHE_SEARCH_TOP_K` | `5` | Number of FAISS neighbors checked per lookup |
| `CACHE_PERSIST_DIR` | `./data/cache` | Directory for `entries.json` and `ns_*.faiss` |
| `CACHE_RERANKER_ENABLED` | `true` | Enable borderline cross-encoder verification |
| `RERANKER_MODEL_NAME` | `cross-encoder/nli-deberta-v3-xsmall` | Cross-encoder model for borderline checks |
| `CACHE_RERANKER_UPPER_THRESHOLD` | `0.92` | Scores at or above this skip reranking |
| `CACHE_RERANKER_MIN_ENTAILMENT` | `0.45` | Minimum NLI entailment probability |
| `CACHE_RERANKER_MAX_CONTRADICTION` | `0.35` | Maximum NLI contradiction probability |
| `CACHE_SKIP_PATTERNS` | *(built-in regexes)* | Comma-separated regexes that bypass the cache |

---

## Testing & Threshold Tuning

All tests use a mock LLM client (`RecordingLLMClient` / `UnitLLM`), so **no `OPENAI_API_KEY` is needed** to run `pytest`.

- **Fast deterministic unit tests** (no HuggingFace download or FAISS bindings required):
  ```bash
  pytest tests/test_unit.py -v
  ```
- **Full integration suite** (`all-MiniLM-L6-v2`, `FaissVectorStore`, `CrossEncoderReranker`):
  ```bash
  pytest -v
  # Or via Docker:
  docker compose run --rm semantic-cache pytest -v
  ```
- **Threshold sweep (`0.80` to `0.98`)** reporting precision, recall, and F1 over [`tests/test_pairs.py`](tests/test_pairs.py):
  ```bash
  python scripts/sweep_threshold.py
  # Or via Docker:
  docker compose run --rm semantic-cache python scripts/sweep_threshold.py
  ```
  Update `CACHE_SIMILARITY_THRESHOLD` in `.env` based on the sweep output—no code changes required.

---

## Observability (Prometheus & Grafana)

`GET /metrics` exposes:

- `semantic_cache_requests_total{namespace, outcome}` (`exact_hit`, `semantic_hit`, `miss`, `skipped`)
- `semantic_cache_request_latency_seconds{outcome}`
- `semantic_cache_similarity_score`
- `semantic_cache_entries`
- `semantic_cache_evictions_total{reason}` (`ttl`, `lru`)
- `semantic_cache_guard_rejections_total{reason}` (`negation`, `reranker`)
- `semantic_cache_estimated_llm_calls_saved_total`

If running Prometheus standalone outside Docker against a local `uvicorn` process, update the target in [`monitoring/prometheus.yml`](monitoring/prometheus.yml) from `semantic-cache:8000` to `host.docker.internal:8000` or `localhost:8000`.

---

## Swapping FAISS for Qdrant

`SemanticCache` only calls methods on the `VectorStore` ABC in [`app/vector_store.py`](app/vector_store.py). To scale across multiple API replicas with Qdrant:

1. Install the client: `pip install qdrant-client`
2. Implement `QdrantVectorStore(VectorStore)`:

<details>
<summary>Show QdrantVectorStore implementation</summary>

```python
from pathlib import Path
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from app.models import VectorMatch
from app.vector_store import VectorStore


class QdrantVectorStore(VectorStore):
    def __init__(self, url: str, collection: str, dimension: int) -> None:
        self._client = QdrantClient(url=url)
        self._collection = collection
        self._dimension = dimension
        if not self._client.collection_exists(collection):
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )

    def add(self, namespace: str, entry_id: int, vector: np.ndarray) -> None:
        self._client.upsert(
            collection_name=self._collection,
            points=[
                PointStruct(
                    id=entry_id,
                    vector=vector.tolist(),
                    payload={"namespace": namespace},
                )
            ],
        )

    def search(self, namespace: str, vector: np.ndarray, top_k: int = 5) -> list[VectorMatch]:
        hits = self._client.query_points(
            collection_name=self._collection,
            query=vector.tolist(),
            query_filter=Filter(
                must=[FieldCondition(key="namespace", match=MatchValue(value=namespace))]
            ),
            limit=top_k,
        ).points
        return [VectorMatch(entry_id=int(p.id), score=float(p.score)) for p in hits]

    def delete(self, namespace: str, entry_id: int) -> None:
        self._client.delete(
            collection_name=self._collection,
            points_selector=PointIdsList(points=[entry_id]),
        )

    def count(self, namespace: str | None = None) -> int:
        flt = (
            Filter(must=[FieldCondition(key="namespace", match=MatchValue(value=namespace))])
            if namespace is not None
            else None
        )
        return self._client.count(collection_name=self._collection, count_filter=flt).count

    def save(self, directory: Path) -> None:
        pass  # Managed server-side by Qdrant

    def load(self, directory: Path) -> None:
        pass  # Managed server-side by Qdrant
```

</details>

3. In [`app/main.py`](app/main.py), replace `FaissVectorStore(dimension=embedder.dimension)` with `QdrantVectorStore(url="http://localhost:6333", collection="semantic_cache", dimension=embedder.dimension)`.
