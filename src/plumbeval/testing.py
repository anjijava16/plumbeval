"""Use evaluators as assertions in pytest or any other test runner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from plumbeval.evaluator import Evaluator
from plumbeval.types import Case, Score


def assert_passes(case: Case | Mapping[str, Any], *evaluators: Evaluator) -> list[Score]:
    """Fail unless the case passes every evaluator.

    Errors and skips count as failures, since neither shows that the case is fine. Every
    evaluator runs before the assertion, so one failure does not hide the next.
    """
    if not evaluators:
        raise ValueError("assert_passes needs at least one evaluator")
    for evaluator in evaluators:
        if evaluator.threshold is None:
            raise ValueError(f"{evaluator.name} has no threshold, so it cannot pass or fail")
    scores = [evaluator.evaluate(case) for evaluator in evaluators]
    problems = []
    for score in scores:
        if score.passed:
            continue
        if score.value is None:
            detail = str(score.status)
        else:
            sign = ">=" if score.direction == "higher" else "<="
            detail = f"{score.value:.3f}, needs {sign} {score.threshold:g}"
        problems.append(f"{score.name}: {detail}" + (f" ({score.reason})" if score.reason else ""))
    if problems:
        raise AssertionError("evaluation failed\n  " + "\n  ".join(problems))
    return scores
