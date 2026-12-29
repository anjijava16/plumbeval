"""The statistics behind summaries, comparisons and judge calibration."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev

# Resampling a handful of values gives intervals that look far too certain.
MIN_VALUES = 10
# Above this many values the normal approximation is as good as resampling, and instant.
_BOOTSTRAP_LIMIT = 1000


def mean_interval(
    values: Sequence[float], *, confidence: float = 0.95, resamples: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """Confidence interval for a mean. ``None`` for fewer than 10 values.

    Percentile bootstrap, which does not assume the scores are normally distributed.
    Seeded, so the same scores always give the same interval.
    """
    n = len(values)
    if n < MIN_VALUES:
        return None
    if n > _BOOTSTRAP_LIMIT:
        margin = NormalDist().inv_cdf((1 + confidence) / 2) * stdev(values) / math.sqrt(n)
        mean = fmean(values)
        return mean - margin, mean + margin
    rng = random.Random(seed)  # noqa: S311
    means = sorted(fmean(rng.choices(values, k=n)) for _ in range(resamples))
    tail = (1 - confidence) / 2
    return means[int(tail * resamples)], means[math.ceil((1 - tail) * resamples) - 1]


def proportion_interval(
    successes: int, total: int, *, confidence: float = 0.95
) -> tuple[float, float] | None:
    """Wilson interval for a pass rate. Stays honest at 0%, at 100% and for few cases."""
    if total == 0:
        return None
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


@dataclass(frozen=True)
class Agreement:
    """How well a judge's labels match human labels."""

    n: int
    accuracy: float
    kappa: float | None
    confusion: dict[tuple[str, str], int]
    """Counts keyed by ``(human label, judge label)``."""


def agreement(judge: Sequence[str], human: Sequence[str]) -> Agreement:
    """Compare a judge with human labels on the same cases.

    ``kappa`` is Cohen's kappa, which discounts agreement expected by chance. A judge that
    always says "correct" can reach 90% accuracy on easy data and still have a kappa of 0.
    It is ``None`` when both sides used a single identical label throughout.
    """
    if len(judge) != len(human):
        raise ValueError("judge and human must have the same length")
    n = len(judge)
    if n == 0:
        raise ValueError("there are no labels to compare")
    observed = sum(a == b for a, b in zip(judge, human, strict=True)) / n
    judge_counts, human_counts = Counter(judge), Counter(human)
    chance = sum(judge_counts[label] * human_counts[label] for label in human_counts) / n**2
    kappa = None if chance == 1 else (observed - chance) / (1 - chance)
    return Agreement(n, observed, kappa, dict(Counter(zip(human, judge, strict=True))))
