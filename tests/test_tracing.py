import pytest
from conftest import FakeModel, verdict

from plumbeval import evaluate, evaluator, tracing
from plumbeval.judges import correctness

pytest.importorskip("opentelemetry.sdk")


def test_spans_nest_under_the_caller_and_hold_no_content(monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing._trace, "get_tracer", provider.get_tracer)

    @evaluator
    def broken(output):
        raise ValueError(f"cannot read {output}")

    case = {"id": "c1", "input": "q", "output": "secret", "expected": "secret"}
    judge = correctness(FakeModel(verdict("correct", "it says secret")))
    with provider.get_tracer("app").start_as_current_span("request") as parent:
        evaluate([case], [judge, broken])
    spans = {span.name: span for span in exporter.get_finished_spans()}
    good, bad = spans["evaluate correctness"], spans["evaluate broken"]
    assert good.parent.span_id == parent.get_span_context().span_id
    assert good.attributes["gen_ai.evaluation.score.value"] == 1.0
    assert good.attributes["gen_ai.evaluation.score.label"] == "correct"
    assert good.attributes["gen_ai.usage.input_tokens"] == 10
    assert bad.attributes["error.type"] == "ValueError"
    assert not bad.status.is_ok
    assert all("secret" not in span.to_json() for span in spans.values())


def test_works_without_opentelemetry(monkeypatch):
    monkeypatch.setattr(tracing, "_trace", None)
    assert (
        correctness(FakeModel(verdict("correct")))
        .evaluate({"input": "q", "output": "a", "expected": "a"})
        .passed
    )
