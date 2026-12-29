"""Operational metrics."""

from __future__ import annotations

from plumbeval.evaluator import evaluator


@evaluator(direction="lower")
def latency(latency_ms: float) -> float:
    """Milliseconds the target took. Set a threshold to enforce a limit."""
    return latency_ms
