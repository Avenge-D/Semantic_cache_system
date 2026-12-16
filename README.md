# Two-Tier Semantic Cache System

A production-oriented Semantic Cache Service built with **FastAPI**, **FAISS**, **SentenceTransformers**, and **Groq LLM**, complete with live **Prometheus** and **Grafana** observability.

## Live Observability Dashboard
![Grafana Semantic Cache Dashboard](docs/grafana_dashboard.png)

## Architecture
- **Tier 1 (Exact Cache):** Instant exact-match lookup (~1–3 ms).
- **Tier 2 (Semantic Cache):** 384-dimensional `all-MiniLM-L6-v2` FAISS vector search + Cross-Encoder reranking (~50–350 ms).
- **LLM Fallback:** Groq API (`llama-3.3-70b-versatile`) on cache misses.
- **Monitoring:** Built-in `/metrics` endpoint scraped by Prometheus and visualized in Grafana.

## Sample Benchmark Output
- **Cache Miss (First Request):** `cache_tier: "miss"` | Calls Groq LLM and caches vector + response.
- **Exact Hit (Repeated Prompt):** `cache_tier: "exact"` | `similarity: 1.0` | Latency: **~1.3 ms**
- **Semantic Hit (Paraphrased Prompt):** `cache_tier: "semantic"` | `similarity: 0.9414` | Latency: **~68 ms**

## Quick Start
1. Copy `.env.example` to `.env` and add your `GROQ_API_KEY`.
2. Launch all services:
   ```bash
   docker compose up --build