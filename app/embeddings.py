"""Embedding interface and local sentence-transformers implementation."""

from abc import ABC, abstractmethod
import numpy as np


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 vector for cosine similarity via inner product."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


class Embedder(ABC):
    """Abstract text embedding interface."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the fixed embedding vector dimensionality."""

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text string into a normalized 1D float32 vector."""


class SentenceTransformerEmbedder(Embedder):
    """Local sentence-transformers embedder defaulting to all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimension: int = 384) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Return embedding dimensionality (384 for all-MiniLM-L6-v2)."""
        return self._dimension

    def embed(self, text: str) -> np.ndarray:
        """Encode and L2-normalize a single prompt."""
        raw = self._model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return normalize_vector(raw)
