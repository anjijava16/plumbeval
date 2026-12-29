"""Compare two runs over the same cases."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from plumbeval.errors import DatasetError
from plumbeval.runner import EvalRun
from plumbeval.stats import MIN_VALUES, mean_interval
from plumbeval.types import Score

Verdict = Literal["improved", "regressed", "no clear change", "too few cases"]


@dataclass(frozen=True)
class Comparison:
    """How one evaluator moved between a baseline and a candidate."""

    evaluator: str
    pairs: int
    baseline_mean: float
    candidate_mean: float
    delta: float
    interval: tuple[float, float] | None
    verdict: Verdict
    newly_failing: list[str]
    newly_passing: list[str]
    lost: list[str]
    """Cases the baseline scored and the candidate did not."""


def compare(baseline: EvalRun, candidate: EvalRun) -> list[Comparison]:
    """Compare two runs evaluator by evaluator, pairing cases by id.

    A change is only called an improvement or regression if the 95% interval of the paired
    differences excludes zero. With fewer than 10 pairs no verdict is given, but
    ``newly_failing`` still lists every case that broke.
    """
    shared = [name for name in baseline.evaluators if name in candidate.evaluators]
    if not shared:
        raise DatasetError("the two runs have no evaluator in common")
    comparisons = [_compare_one(name, baseline, candidate) for name in shared]
    if not any(comparisons):
        raise DatasetError("the two runs have no scored case in common; compare matches case ids")
    return [item for item in comparisons if item is not None]


def _scores(run: EvalRun, name: str) -> dict[str, Score]:
    return {r.case.id: s for r in run.results for s in r.scores if s.name == name}


def _compare_one(name: str, baseline: EvalRun, candidate: EvalRun) -> Comparison | None:
    before, after = _scores(baseline, name), _scores(candidate, name)
    old, new, failing, passing, lost = [], [], [], [], []
    for case_id, first in before.items():
        second = after.get(case_id)
        if first.value is None or second is None:
            continue
        if second.value is None:
            lost.append(case_id)
            continue
        old.append(first.value)
        new.append(second.value)
        if first.passed and second.passed is False:
            failing.append(case_id)
        elif first.passed is False and second.passed:
            passing.append(case_id)
    if not old:
        return None
    differences = [b - a for a, b in zip(old, new, strict=True)]
    interval = mean_interval(differences)
    direction = next(iter(after.values())).direction
    verdict: Verdict = "no clear change"
    if len(old) < MIN_VALUES:
        verdict = "too few cases"
    elif interval is not None and (interval[0] > 0 or interval[1] < 0):
        rose = interval[0] > 0
        verdict = "improved" if rose == (direction == "higher") else "regressed"
    return Comparison(
        evaluator=name,
        pairs=len(old),
        baseline_mean=fmean(old),
        candidate_mean=fmean(new),
        delta=fmean(differences),
        interval=interval,
        verdict=verdict,
        newly_failing=failing,
        newly_passing=passing,
        lost=lost,
    )
