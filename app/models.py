"""Pydantic schemas and internal data models for the semantic cache."""

from dataclasses import dataclass
from typing import Literal
from pydantic import BaseModel, Field

CacheTier = Literal["exact", "semantic", "miss", "skipped"]


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    prompt: str = Field(..., min_length=1, description="User query to evaluate")
    namespace: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Isolation namespace (tenant, model, or system-prompt hash)",
    )


class AskResponse(BaseModel):
    """Response payload for POST /ask."""

    answer: str
    cached: bool
    similarity: float
    latency_ms: float
    namespace: str
    cache_tier: CacheTier = "miss"


class StatsResponse(BaseModel):
    """Response payload for GET /stats."""

    hits: int
    exact_hits: int
    semantic_hits: int
    misses: int
    hit_rate: float
    estimated_llm_calls_saved: int
    total_entries: int


@dataclass
class CacheEntry:
    """Stored semantic cache item with TTL and LRU timestamps."""

    entry_id: int
    namespace: str
    prompt: str
    answer: str
    created_at: float
    expires_at: float
    last_accessed_at: float

    def to_dict(self) -> dict:
        """Serialize entry for JSON disk persistence."""
        return {
            "entry_id": self.entry_id,
            "namespace": self.namespace,
            "prompt": self.prompt,
            "answer": self.answer,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "last_accessed_at": self.last_accessed_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CacheEntry":
        """Deserialize entry from JSON disk persistence."""
        return cls(
            entry_id=int(data["entry_id"]),
            namespace=str(data["namespace"]),
            prompt=str(data["prompt"]),
            answer=str(data["answer"]),
            created_at=float(data["created_at"]),
            expires_at=float(data["expires_at"]),
            last_accessed_at=float(data["last_accessed_at"]),
        )


@dataclass(frozen=True)
class VectorMatch:
    """Single nearest-neighbor search result from a VectorStore."""

    entry_id: int
    score: float
