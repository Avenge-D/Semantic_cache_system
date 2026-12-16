"""Borderline semantic-match reranker to catch subtle intent/antonym mismatches."""

from abc import ABC, abstractmethod
import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class Reranker(ABC):
    """Abstract equivalence verifier invoked only on borderline semantic matches."""

    @abstractmethod
    def is_equivalent(self, query: str, candidate: str) -> tuple[bool, float]:
        """Return (is_equivalent, confidence_score) for a query/candidate pair."""


class CrossEncoderReranker(Reranker):
    """Cross-encoder NLI/STS verifier built on sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
        min_entailment: float = 0.45,
        max_contradiction: float = 0.35,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)
        self._min_entailment = min_entailment
        self._max_contradiction = max_contradiction
        self._entailment_idx, self._contradiction_idx = self._resolve_label_indices()

    def _resolve_label_indices(self) -> tuple[int | None, int | None]:
        """Read id2label from the HuggingFace config so any NLI label ordering works."""
        config = getattr(getattr(self._model, "model", None), "config", None)
        id2label = getattr(config, "id2label", None) or {}
        entail_idx: int | None = None
        contra_idx: int | None = None
        for raw_idx, label in id2label.items():
            idx = int(raw_idx)
            lower = str(label).lower()
            if "entail" in lower:
                entail_idx = idx
            elif "contradict" in lower:
                contra_idx = idx
        return entail_idx, contra_idx

    def is_equivalent(self, query: str, candidate: str) -> tuple[bool, float]:
        """Verify query and candidate express the same intent without contradiction."""
        raw_scores = np.asarray(
            self._model.predict([(query, candidate)], show_progress_bar=False),
            dtype=np.float32,
        )
        scores = np.squeeze(raw_scores)

        # Single-logit STS cross-encoder fallback (0..1 similarity score)
        if scores.ndim == 0 or scores.shape[0] == 1:
            prob = float(1.0 / (1.0 + np.exp(-float(scores)))) if float(scores) > 1.0 or float(scores) < 0.0 else float(scores)
            return prob >= self._min_entailment, round(prob, 4)

        probs = _softmax(scores)
        if self._entailment_idx is not None and self._contradiction_idx is not None:
            entail_prob = float(probs[self._entailment_idx])
            contra_prob = float(probs[self._contradiction_idx])
            accepted = (
                entail_prob >= self._min_entailment
                and contra_prob <= self._max_contradiction
                and entail_prob > contra_prob
            )
            return accepted, round(entail_prob, 4)

        best_prob = float(np.max(probs))
        return best_prob >= self._min_entailment, round(best_prob, 4)
