"""Run cheap checks first and call a model only when they cannot decide."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from plumbeval.errors import PlumbEvalError
from plumbeval.evaluator import Evaluator, meets
from plumbeval.types import Case, Direction, Score, Usage

_OPPOSITE: dict[Direction, Direction] = {"higher": "lower", "lower": "higher"}


@dataclass(frozen=True)
class Layer:
    """An evaluator plus the scores at which its word is final.

    A score at least as good as ``accept`` passes the case. A score at least as bad as
    ``reject`` fails it. Anything between goes to the next layer.
    """

    evaluator: Evaluator
    accept: float | None = None
    reject: float | None = None

    def __post_init__(self) -> None:
        if self.accept is None and self.reject is None:
            raise ValueError(f"layer {self.evaluator.name!r} can never decide anything")
        if self.accept is not None and self.reject is not None:
            if meets(self.reject, self.accept, self.evaluator.direction):
                raise ValueError(f"layer {self.evaluator.name!r}: accept and reject overlap")

    def decide(self, score: Score) -> bool | None:
        if score.value is None:
            return None
        direction = self.evaluator.direction
        if self.accept is not None and meets(score.value, self.accept, direction):
            return True
        if self.reject is not None and meets(score.value, self.reject, _OPPOSITE[direction]):
            return False
        return None


class Cascade(Evaluator):
    """Layers in order of cost, ending with an evaluator that always decides.

    The score is 1 for a pass and 0 for a fail, because values from different layers are
    not on one scale. ``metadata`` records which layer decided and what each one said.

    Early layers trade accuracy for cost, so give them bounds you have checked. High word
    overlap, for instance, does not mean agreement: "approved" and "not approved" share
    most of their words.
    """

    def __init__(self, layers: Sequence[Layer], final: Evaluator, *, name: str = "cascade") -> None:
        if not layers:
            raise ValueError("a cascade needs at least one layer before the final evaluator")
        if final.threshold is None:
            raise ValueError("the final evaluator needs a threshold, or it cannot decide")
        self.layers = tuple(layers)
        self.final = final
        self.name = name
        self.direction = "higher"
        self.threshold = 1.0

    def score(self, case: Case) -> Score:
        trail: list[dict[str, Any]] = []
        usage = Usage()
        for layer in self.layers:
            score = layer.evaluator.evaluate(case)
            usage += score.usage
            trail.append(_entry(score))
            verdict = layer.decide(score)
            if verdict is not None:
                return self._result(verdict, score, trail, usage)
        score = self.final.evaluate(case)
        usage += score.usage
        trail.append(_entry(score))
        if score.status == "skipped":
            return Score.skipped(
                f"{score.name}: {score.reason}", usage=usage, metadata={"trail": trail}
            )
        if score.passed is None:
            return Score.error(
                f"{score.name}: {score.reason}",
                usage=usage,
                metadata={"trail": trail, "error_type": PlumbEvalError.__name__},
            )
        return self._result(score.passed, score, trail, usage)

    @staticmethod
    def _result(passed: bool, score: Score, trail: list[dict[str, Any]], usage: Usage) -> Score:
        return Score(
            float(passed),
            label=score.label,
            reason=score.reason,
            usage=usage,
            metadata={"decided_by": score.name, "trail": trail},
        )


def _entry(score: Score) -> dict[str, Any]:
    return {"evaluator": score.name, "status": score.status, "value": score.value}
