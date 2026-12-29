"""Ranking metrics for the retrieval half of a RAG system.

They compare ``retrieved_ids`` (ranked, best first) with ``relevant_ids``. A document
retrieved twice counts once, at its best rank.
"""

from __future__ import annotations

import math

from plumbeval.evaluator import evaluator


def _prepare(
    retrieved: list[str], relevant: list[str], k: int | None
) -> tuple[list[str], set[str]]:
    if k is not None and k < 1:
        raise ValueError("k must be at least 1")
    if not relevant:
        raise ValueError("relevant_ids is empty, so there is nothing to retrieve")
    return list(dict.fromkeys(retrieved))[:k], set(relevant)


@evaluator
def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], *, k: int = 5) -> float:
    """Share of the top k that is relevant. Returning fewer than k results costs points."""
    top, relevant = _prepare(retrieved_ids, relevant_ids, k)
    return sum(doc in relevant for doc in top) / k


@evaluator
def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], *, k: int = 5) -> float:
    """Share of the relevant documents found in the top k."""
    top, relevant = _prepare(retrieved_ids, relevant_ids, k)
    return sum(doc in relevant for doc in top) / len(relevant)


@evaluator
def hit_rate_at_k(retrieved_ids: list[str], relevant_ids: list[str], *, k: int = 5) -> bool:
    """1 if any relevant document is in the top k."""
    top, relevant = _prepare(retrieved_ids, relevant_ids, k)
    return any(doc in relevant for doc in top)


@evaluator
def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """1 / rank of the first relevant document. The mean over cases is MRR."""
    top, relevant = _prepare(retrieved_ids, relevant_ids, None)
    return next((1 / rank for rank, doc in enumerate(top, 1) if doc in relevant), 0.0)


@evaluator
def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], *, k: int = 5) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    top, relevant = _prepare(retrieved_ids, relevant_ids, k)
    gain = sum(1 / math.log2(rank + 1) for rank, doc in enumerate(top, 1) if doc in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return gain / ideal
