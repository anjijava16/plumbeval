"""Evaluators that use a model as the judge."""

from plumbeval.judges.base import Judge, ModelEvaluator
from plumbeval.judges.builtin import (
    Faithfulness,
    answer_relevance,
    coherence,
    context_relevance,
    correctness,
    faithfulness,
    hallucination,
    task_completion,
    toxicity,
)

__all__ = [
    "Faithfulness",
    "Judge",
    "ModelEvaluator",
    "answer_relevance",
    "coherence",
    "context_relevance",
    "correctness",
    "faithfulness",
    "hallucination",
    "task_completion",
    "toxicity",
]
