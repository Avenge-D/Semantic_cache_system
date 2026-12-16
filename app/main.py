"""FastAPI entrypoint for the semantic cache service."""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response

from app.cache import SemanticCache
from app.config import Settings
from app.embeddings import SentenceTransformerEmbedder
from app.llm import OpenAILLMClient
from app.metrics import CacheMetrics
from app.models import AskRequest, AskResponse, StatsResponse
from app.reranker import CrossEncoderReranker
from app.vector_store import FaissVectorStore


def create_app(cache_override: SemanticCache | None = None) -> FastAPI:
    """Create the FastAPI application, wiring dependencies on startup."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if cache_override is not None:
            application.state.cache = cache_override
        else:
            settings = Settings()
            embedder = SentenceTransformerEmbedder(
                model_name=settings.embedding_model_name,
                dimension=settings.embedding_dim,
            )
            vector_store = FaissVectorStore(dimension=embedder.dimension)
            llm_client = OpenAILLMClient(
                api_key=os.getenv("GROQ_API_KEY") or settings.llm_api_key,
                model_name=os.getenv("LLM_MODEL_NAME") or settings.llm_model_name,
                temperature=settings.llm_temperature,
            )
            reranker = (
                CrossEncoderReranker(
                    model_name=settings.reranker_model_name,
                    min_entailment=settings.reranker_min_entailment,
                    max_contradiction=settings.reranker_max_contradiction,
                )
                if settings.reranker_enabled
                else None
            )
            application.state.cache = SemanticCache(
                settings=settings,
                embedder=embedder,
                vector_store=vector_store,
                llm_client=llm_client,
                reranker=reranker,
                metrics=CacheMetrics(),
            )
        yield
        application.state.cache.save()

    application = FastAPI(
        title="Semantic Cache Service",
        description="Two-tier exact + FAISS semantic cache with borderline reranking and Prometheus metrics.",
        version="1.1.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        """Lightweight readiness check."""
        return {"status": "ok"}

    @application.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        """Return cached answer on exact/semantic hit, or call LLM and cache on miss."""
        cache: SemanticCache = request.app.state.cache
        return cache.ask(prompt=payload.prompt, namespace=payload.namespace)

    @application.get("/stats", response_model=StatsResponse)
    def stats(request: Request) -> StatsResponse:
        """Return cache hit/miss statistics and estimated LLM calls saved."""
        cache: SemanticCache = request.app.state.cache
        return cache.stats()

    @application.get("/metrics")
    def metrics(request: Request) -> Response:
        """Expose Prometheus metrics for scraping by Grafana/Prometheus."""
        cache: SemanticCache = request.app.state.cache
        payload, content_type = cache.metrics.render_prometheus()
        return Response(content=payload, media_type=content_type)

    return application


app = create_app()