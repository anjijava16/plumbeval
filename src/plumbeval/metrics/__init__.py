"""Deterministic metrics. None of them call a model."""

from plumbeval.metrics.agent import (
    repeated_tool_calls,
    tool_call_count,
    tool_calls_match,
    tool_selection_f1,
    tools_allowed,
    trajectory_similarity,
)
from plumbeval.metrics.ocr import (
    bounding_box_iou,
    character_error_rate,
    field_f1,
    word_error_rate,
)
from plumbeval.metrics.ops import latency
from plumbeval.metrics.retrieval import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from plumbeval.metrics.safety import no_pii
from plumbeval.metrics.structured import json_fields, json_schema, json_valid
from plumbeval.metrics.text import (
    bleu,
    contains,
    cosine_similarity,
    edit_similarity,
    exact_match,
    jaccard,
    jaro_winkler,
    keyword_coverage,
    normalized_match,
    numeric_match,
    regex_match,
    rouge_l,
    rouge_n,
    token_f1,
    word_count,
)

__all__ = [
    "bleu",
    "bounding_box_iou",
    "character_error_rate",
    "contains",
    "cosine_similarity",
    "edit_similarity",
    "exact_match",
    "field_f1",
    "hit_rate_at_k",
    "jaccard",
    "jaro_winkler",
    "json_fields",
    "json_schema",
    "json_valid",
    "keyword_coverage",
    "latency",
    "ndcg_at_k",
    "no_pii",
    "normalized_match",
    "numeric_match",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "regex_match",
    "repeated_tool_calls",
    "rouge_l",
    "rouge_n",
    "token_f1",
    "tool_call_count",
    "tool_calls_match",
    "tool_selection_f1",
    "tools_allowed",
    "trajectory_similarity",
    "word_count",
    "word_error_rate",
]
