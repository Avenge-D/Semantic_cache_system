"""Sweep similarity thresholds from 0.80 to 0.98 and report precision/recall."""

from pathlib import Path
import sys
import numpy as np

# Allow running directly as `python scripts/sweep_threshold.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings
from app.embeddings import SentenceTransformerEmbedder
from app.guards import has_negation_mismatch
from app.reranker import CrossEncoderReranker
from tests.test_pairs import NEAR_MISS_PAIRS, PARAPHRASE_PAIRS


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized vectors."""
    return float(np.dot(vec_a, vec_b))


def main() -> None:
    """Evaluate thresholds 0.80..0.98 with negation guard and optional borderline reranker."""
    settings = Settings()
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name,
        dimension=settings.embedding_dim,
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

    labeled_pairs: list[tuple[str, str, bool, float, bool, bool]] = []
    for cached_prompt, query in PARAPHRASE_PAIRS + NEAR_MISS_PAIRS:
        expected_hit = (cached_prompt, query) in PARAPHRASE_PAIRS
        sim = cosine_similarity(embedder.embed(cached_prompt), embedder.embed(query))
        neg_blocked = has_negation_mismatch(query, cached_prompt)
        rerank_ok = True
        if reranker is not None and not neg_blocked and sim < settings.reranker_upper_threshold:
            rerank_ok, _ = reranker.is_equivalent(query, cached_prompt)
        labeled_pairs.append((cached_prompt, query, expected_hit, sim, neg_blocked, rerank_ok))

    print("Pair similarities:")
    for cached_prompt, query, expected_hit, sim, neg_blocked, rerank_ok in labeled_pairs:
        label = "HIT " if expected_hit else "MISS"
        notes: list[str] = []
        if neg_blocked:
            notes.append("blocked by negation guard")
        if not rerank_ok:
            notes.append("rejected by reranker")
        note_str = f" [{', '.join(notes)}]" if notes else ""
        print(f"  [{label}] sim={sim:.4f}{note_str} | {cached_prompt!r} <-> {query!r}")

    print("\nThreshold sweep (0.80 to 0.98, including negation guard + borderline reranker):")
    print(f"{'Threshold':>9} | {'TP':>2} {'FP':>2} {'FN':>2} {'TN':>2} | {'Precision':>9} | {'Recall':>6} | {'F1':>6}")
    print("-" * 64)

    best_threshold = 0.80
    best_f1 = -1.0

    for step in range(80, 99, 2):
        threshold = step / 100.0
        tp = fp = fn = tn = 0
        for _, _, expected_hit, sim, neg_blocked, rerank_ok in labeled_pairs:
            predicted_hit = (sim >= threshold) and not neg_blocked and rerank_ok
            if expected_hit and predicted_hit:
                tp += 1
            elif not expected_hit and predicted_hit:
                fp += 1
            elif expected_hit and not predicted_hit:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        print(
            f"{threshold:9.2f} | {tp:2d} {fp:2d} {fn:2d} {tn:2d} | "
            f"{precision:9.3f} | {recall:6.3f} | {f1:6.3f}"
        )
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print(f"\nBest F1={best_f1:.3f} at threshold={best_threshold:.2f}")


if __name__ == "__main__":
    main()
