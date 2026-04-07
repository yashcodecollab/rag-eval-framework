"""
Deterministic retrieval quality metrics.

These don't require an LLM call — they compare retrieved chunk IDs
against ground-truth expected chunk IDs.
"""

from typing import List


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Of the top-K retrieved chunks, what fraction were relevant?

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Number of top results to evaluate.

    Returns:
        Precision score between 0.0 and 1.0.
    """
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for cid in top_k if cid in relevant_set)
    return hits / k


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Of all relevant chunks, what fraction appeared in the top-K retrieved?

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Number of top results to evaluate.

    Returns:
        Recall score between 0.0 and 1.0.
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    hits = len(top_k & relevant_set)
    return hits / len(relevant_set)


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    Reciprocal of the rank of the first relevant chunk.

    If the first relevant chunk is at position 1, MRR = 1.0.
    If at position 3, MRR = 0.333.
    If no relevant chunk is found, MRR = 0.0.

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Ground-truth relevant chunk IDs.

    Returns:
        MRR score between 0.0 and 1.0.
    """
    relevant_set = set(relevant_ids)
    for i, cid in enumerate(retrieved_ids):
        if cid in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def compute_retrieval_metrics(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int = 5,
) -> dict:
    """Compute all retrieval metrics in one call."""
    return {
        "precision_at_k": round(precision_at_k(retrieved_ids, relevant_ids, k), 4),
        "recall_at_k": round(recall_at_k(retrieved_ids, relevant_ids, k), 4),
        "mrr": round(mean_reciprocal_rank(retrieved_ids, relevant_ids), 4),
        "k": k,
        "num_retrieved": len(retrieved_ids),
        "num_relevant": len(relevant_ids),
    }
