"""Swappable vector store interface and FAISS IndexFlatIP implementation."""

from abc import ABC, abstractmethod
import hashlib
import json
import os
from pathlib import Path
import threading
import numpy as np

from app.embeddings import normalize_vector
from app.models import VectorMatch


class VectorStore(ABC):
    """Abstract vector index interface so FAISS can be swapped for Redis or Qdrant."""

    @abstractmethod
    def add(self, namespace: str, entry_id: int, vector: np.ndarray) -> None:
        """Insert or update a vector under the given namespace and integer entry ID."""

    @abstractmethod
    def search(self, namespace: str, vector: np.ndarray, top_k: int = 5) -> list[VectorMatch]:
        """Return top-k nearest neighbors within the specified namespace."""

    @abstractmethod
    def delete(self, namespace: str, entry_id: int) -> None:
        """Remove an entry vector from the specified namespace."""

    @abstractmethod
    def count(self, namespace: str | None = None) -> int:
        """Return stored vector count globally or for one namespace."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist vector index state to disk."""

    @abstractmethod
    def load(self, directory: Path) -> None:
        """Restore vector index state from disk."""


class FaissVectorStore(VectorStore):
    """Per-namespace FAISS IndexFlatIP (cosine similarity on normalized vectors)."""

    def __init__(self, dimension: int) -> None:
        import faiss

        self._faiss = faiss
        self._dimension = dimension
        self._indexes: dict[str, object] = {}
        self._lock = threading.RLock()

    def _new_index(self):
        return self._faiss.IndexIDMap(self._faiss.IndexFlatIP(self._dimension))

    def _prepare_vector(self, vector: np.ndarray) -> np.ndarray:
        normalized = normalize_vector(vector)
        if normalized.shape != (self._dimension,):
            raise ValueError(
                f"Expected vector shape ({self._dimension},), got {normalized.shape}"
            )
        return np.ascontiguousarray(normalized.reshape(1, self._dimension), dtype=np.float32)

    def add(self, namespace: str, entry_id: int, vector: np.ndarray) -> None:
        """Store normalized vector in the namespace's isolated FAISS index."""
        vec = self._prepare_vector(vector)
        id_array = np.array([entry_id], dtype=np.int64)
        with self._lock:
            index = self._indexes.get(namespace)
            if index is None:
                index = self._new_index()
                self._indexes[namespace] = index
            else:
                index.remove_ids(id_array)
            index.add_with_ids(vec, id_array)

    def search(self, namespace: str, vector: np.ndarray, top_k: int = 5) -> list[VectorMatch]:
        """Search only inside the requested namespace's FAISS index."""
        vec = self._prepare_vector(vector)
        with self._lock:
            index = self._indexes.get(namespace)
            if index is None or index.ntotal == 0:
                return []

            k = min(top_k, index.ntotal)
            scores, ids = index.search(vec, k)

        matches: list[VectorMatch] = []
        for score, raw_id in zip(scores[0], ids[0]):
            if raw_id == -1:
                continue
            clamped_score = max(0.0, min(1.0, float(score)))
            matches.append(VectorMatch(entry_id=int(raw_id), score=clamped_score))
        return matches

    def delete(self, namespace: str, entry_id: int) -> None:
        """Remove entry_id from the namespace index and drop empty indexes."""
        id_array = np.array([entry_id], dtype=np.int64)
        with self._lock:
            index = self._indexes.get(namespace)
            if index is None:
                return
            index.remove_ids(id_array)
            if index.ntotal == 0:
                del self._indexes[namespace]

    def count(self, namespace: str | None = None) -> int:
        """Return vector count for one namespace or across all namespaces."""
        with self._lock:
            if namespace is not None:
                index = self._indexes.get(namespace)
                return int(index.ntotal) if index is not None else 0
            return sum(int(idx.ntotal) for idx in self._indexes.values())

    @staticmethod
    def _index_filename(namespace: str) -> str:
        digest = hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:24]
        return f"ns_{digest}.faiss"

    def save(self, directory: Path) -> None:
        """Persist each namespace FAISS index and a manifest.json mapping."""
        directory.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, str] = {}

        with self._lock:
            active_files: set[str] = set()
            for namespace, index in self._indexes.items():
                if index.ntotal == 0:
                    continue
                filename = self._index_filename(namespace)
                target = directory / filename
                tmp_target = directory / f"{filename}.tmp"
                self._faiss.write_index(index, str(tmp_target))
                os.replace(tmp_target, target)
                manifest[namespace] = filename
                active_files.add(filename)

            # Remove obsolete index files from deleted or emptied namespaces.
            for existing in directory.glob("ns_*.faiss"):
                if existing.name not in active_files:
                    existing.unlink(missing_ok=True)

            manifest_path = directory / "manifest.json"
            tmp_manifest = directory / "manifest.json.tmp"
            tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            os.replace(tmp_manifest, manifest_path)

    def load(self, directory: Path) -> None:
        """Load persisted namespace FAISS indexes from manifest.json."""
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            return

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded: dict[str, object] = {}
        for namespace, filename in manifest.items():
            index_path = directory / filename
            if index_path.exists():
                loaded[namespace] = self._faiss.read_index(str(index_path))

        with self._lock:
            self._indexes = loaded
