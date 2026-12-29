"""OpenTelemetry spans for evaluations.

This module only uses the OpenTelemetry API. Your application decides where spans go
by configuring a tracer provider. Without the API installed, or without a provider,
nothing happens. Case content is never recorded.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from plumbeval.types import Score

try:
    from opentelemetry import trace as _trace
except ImportError:
    _trace = None  # type: ignore[assignment]


@contextmanager
def evaluation_span(evaluator_name: str, case_id: str) -> Iterator[Any]:
    """Open a span around one evaluation. Yields ``None`` if OpenTelemetry is absent."""
    if _trace is None:
        yield None
        return
    tracer = _trace.get_tracer("plumbeval")
    with tracer.start_as_current_span(f"evaluate {evaluator_name}") as span:
        span.set_attribute("gen_ai.evaluation.name", evaluator_name)
        span.set_attribute("plumbeval.case.id", case_id)
        yield span


def record_score(span: Any, score: Score) -> None:
    """Attach a score to a span, using the OpenTelemetry GenAI attribute names."""
    if span is None or not span.is_recording():
        return
    span.set_attribute("plumbeval.status", score.status)
    if score.value is not None:
        span.set_attribute("gen_ai.evaluation.score.value", score.value)
    if score.label is not None:
        span.set_attribute("gen_ai.evaluation.score.label", score.label)
    if score.passed is not None:
        span.set_attribute("plumbeval.passed", score.passed)
    if score.usage.calls:
        span.set_attribute("gen_ai.usage.input_tokens", score.usage.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", score.usage.output_tokens)
    if score.status == "error" and _trace is not None:
        # The message can quote case content, so only the exception type is recorded.
        kind = str(score.metadata.get("error_type", "error"))
        span.set_attribute("error.type", kind)
        span.set_status(_trace.Status(_trace.StatusCode.ERROR, kind))
