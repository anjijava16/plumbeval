"""Run evaluators over many cases and summarise the outcome."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from statistics import fmean
from typing import Any

from plumbeval._async import run_sync
from plumbeval._version import __version__
from plumbeval.errors import ConfigError, DatasetError
from plumbeval.evaluator import Evaluator, meets
from plumbeval.stats import mean_interval, proportion_interval
from plumbeval.types import Case, Direction, Score, ToolCall, Usage

_FORMAT_VERSION = 1


@dataclass
class TargetResult:
    """What a target returns when it has more to report than its answer."""

    output: Any
    context: list[str] | None = None
    retrieved_ids: list[str] | None = None
    tool_calls: list[ToolCall] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    """All scores for one case. ``error`` is set if the target failed."""

    case: Case
    scores: list[Score]
    error: str | None = None


@dataclass(frozen=True)
class Summary:
    """One evaluator across all cases. Errors and skips are left out of the averages."""

    evaluator: str
    direction: Direction
    total: int
    scored: int
    errors: int
    skipped: int
    mean: float | None
    mean_interval: tuple[float, float] | None
    pass_rate: float | None
    pass_rate_interval: tuple[float, float] | None


@dataclass(frozen=True)
class Gate:
    """A requirement an evaluator must meet for the run to pass.

    By default no evaluation may error. An evaluator that scored nothing always fails its
    gate, so a renamed dataset column cannot turn a check off unnoticed.
    """

    evaluator: str
    min_mean: float | None = None
    max_mean: float | None = None
    min_pass_rate: float | None = None
    max_error_rate: float = 0.0
    max_skip_rate: float | None = None
    errors_fail: bool = False
    """Count each error as a failed case in ``min_pass_rate``, instead of limiting errors."""

    def __post_init__(self) -> None:
        for name in ("min_pass_rate", "max_error_rate", "max_skip_rate"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ConfigError(f"gate {self.evaluator!r}: {name} must be between 0 and 1")
        if self.errors_fail and self.min_pass_rate is None:
            raise ConfigError(f"gate {self.evaluator!r}: errors_fail needs min_pass_rate")

    def check(self, summary: Summary) -> GateResult:
        failures = []
        if summary.scored == 0:
            failures.append(
                f"nothing was scored ({summary.errors} errors, {summary.skipped} skipped)"
            )
        if summary.total:
            error_rate = summary.errors / summary.total
            if not self.errors_fail and not meets(error_rate, self.max_error_rate, "lower"):
                failures.append(f"error rate {error_rate:.1%} > {self.max_error_rate:.1%}")
            skip_rate = summary.skipped / summary.total
            if self.max_skip_rate is not None and not meets(skip_rate, self.max_skip_rate, "lower"):
                failures.append(f"skip rate {skip_rate:.1%} > {self.max_skip_rate:.1%}")
        if summary.mean is not None:
            if self.min_mean is not None and not meets(summary.mean, self.min_mean, "higher"):
                failures.append(f"mean {summary.mean:.3f} < {self.min_mean:g}")
            if self.max_mean is not None and not meets(summary.mean, self.max_mean, "lower"):
                failures.append(f"mean {summary.mean:.3f} > {self.max_mean:g}")
        if self.min_pass_rate is not None and summary.scored:
            if summary.pass_rate is None:
                failures.append("min_pass_rate is set but the evaluator has no threshold")
            else:
                rate, note = summary.pass_rate, ""
                if self.errors_fail and summary.errors:
                    rate *= summary.scored / (summary.scored + summary.errors)
                    note = f" with {summary.errors} errors counted as failures"
                if not meets(rate, self.min_pass_rate, "higher"):
                    failures.append(f"pass rate {rate:.1%} < {self.min_pass_rate:.1%}{note}")
        return GateResult(self.evaluator, not failures, failures)


@dataclass(frozen=True)
class GateResult:
    evaluator: str
    passed: bool
    failures: list[str]


@dataclass
class EvalRun:
    """The result of :func:`evaluate`."""

    results: list[CaseResult]
    evaluators: list[str]
    gates: list[Gate] = field(default_factory=list)
    name: str = "eval"
    created_at: str = ""
    duration_s: float = 0.0
    version: str = __version__

    @cached_property
    def summaries(self) -> dict[str, Summary]:
        """One :class:`Summary` per evaluator. Computed once, on first use."""
        return {name: self._summarise(name) for name in self.evaluators}

    def _summarise(self, name: str) -> Summary:
        scores = [score for result in self.results for score in result.scores if score.name == name]
        values = [score.value for score in scores if score.value is not None]
        verdicts = [score.passed for score in scores if score.passed is not None]
        return Summary(
            evaluator=name,
            direction=scores[0].direction if scores else "higher",
            total=len(scores),
            scored=len(values),
            errors=sum(score.status == "error" for score in scores),
            skipped=sum(score.status == "skipped" for score in scores),
            mean=fmean(values) if values else None,
            mean_interval=mean_interval(values),
            pass_rate=sum(verdicts) / len(verdicts) if verdicts else None,
            pass_rate_interval=proportion_interval(sum(verdicts), len(verdicts)),
        )

    @property
    def gate_results(self) -> list[GateResult]:
        """Outcome of each gate.

        Without gates, every evaluator is held to a strict default: no failed score, no
        error, and at least one score.
        """
        summaries = self.summaries
        if self.gates:
            return [gate.check(summaries[gate.evaluator]) for gate in self.gates]
        return [
            Gate(name, min_pass_rate=None if summary.pass_rate is None else 1.0).check(summary)
            for name, summary in summaries.items()
        ]

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.gate_results)

    @property
    def usage(self) -> Usage:
        total = Usage()
        for result in self.results:
            for score in result.scores:
                total += score.usage
        return total

    def to_dict(self, *, include_content: bool = True) -> dict[str, Any]:
        """Plain data for JSON. ``include_content=False`` leaves only ids and numbers."""
        results = []
        for result in self.results:
            scores = [score.to_dict() for score in result.scores]
            if not include_content:
                for score in scores:
                    score["reason"] = None
                    score["metadata"] = {}
            results.append(
                {
                    "case": result.case.to_dict() if include_content else {"id": result.case.id},
                    "error": result.error if include_content or not result.error else "error",
                    "scores": scores,
                }
            )
        return {
            "format_version": _FORMAT_VERSION,
            "plumbeval_version": self.version,
            "name": self.name,
            "created_at": self.created_at,
            "duration_s": self.duration_s,
            "passed": self.passed,
            "usage": asdict(self.usage),
            "evaluators": self.evaluators,
            "gates": [asdict(gate) for gate in self.gates],
            "gate_results": [asdict(result) for result in self.gate_results],
            "summaries": {name: asdict(summary) for name, summary in self.summaries.items()},
            "results": results,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalRun:
        if data.get("format_version") != _FORMAT_VERSION:
            raise DatasetError(
                f"unsupported run format {data.get('format_version')!r}; expected {_FORMAT_VERSION}"
            )
        return cls(
            results=[
                CaseResult(
                    Case.from_dict(item["case"]),
                    [Score.from_dict(score) for score in item["scores"]],
                    item.get("error"),
                )
                for item in data["results"]
            ],
            evaluators=list(data["evaluators"]),
            gates=[Gate(**gate) for gate in data["gates"]],
            name=data["name"],
            created_at=data["created_at"],
            duration_s=data["duration_s"],
            version=data["plumbeval_version"],
        )

    def save(self, path: str | Path, *, include_content: bool = True) -> None:
        """Write the run as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict(include_content=include_content)
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> EvalRun:
        """Read a run written by :meth:`save`."""
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise DatasetError(f"cannot read run {path}: {exc}") from exc


Target = Callable[[Any], Any]


def evaluate(
    cases: Iterable[Case | Mapping[str, Any]],
    evaluators: Sequence[Evaluator],
    *,
    target: Target | None = None,
    gates: Sequence[Gate] = (),
    max_workers: int = 8,
    name: str = "eval",
    on_result: Callable[[CaseResult], None] | None = None,
) -> EvalRun:
    """Score every case with every evaluator.

    ``target`` is the system under test. It gets each case's ``input`` and returns an
    output or a :class:`TargetResult`; it may be async. Leave it out if the cases already
    have outputs. One failing case or evaluator never stops the run.

    Cases run in up to ``max_workers`` threads. There is no per-case time limit, because a
    Python thread cannot be stopped from outside, so set timeouts in your target's client.
    """
    prepared = [case if isinstance(case, Case) else Case.from_dict(case) for case in cases]
    names = [evaluator.name for evaluator in evaluators]
    _check(prepared, names, gates, max_workers)
    started = time.perf_counter()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results: list[CaseResult] = []
    pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="plumbeval")
    try:
        futures = [
            # Copying the context keeps the caller's OpenTelemetry span as the parent.
            pool.submit(contextvars.copy_context().run, _run_case, case, evaluators, target)
            for case in prepared
        ]
        for future in futures:
            result = future.result()
            results.append(result)
            if on_result is not None:
                on_result(result)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return EvalRun(
        results=results,
        evaluators=names,
        gates=list(gates),
        name=name,
        created_at=created_at,
        duration_s=time.perf_counter() - started,
    )


async def aevaluate(
    cases: Iterable[Case | Mapping[str, Any]], evaluators: Sequence[Evaluator], **options: Any
) -> EvalRun:
    """Async version of :func:`evaluate`. Does not block the event loop."""
    return await asyncio.to_thread(evaluate, cases, evaluators, **options)


def _check(cases: list[Case], names: list[str], gates: Sequence[Gate], max_workers: int) -> None:
    if not cases:
        raise DatasetError("there are no cases to evaluate")
    if not names:
        raise ConfigError("there are no evaluators")
    if max_workers < 1:
        raise ConfigError("max_workers must be at least 1")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ConfigError(f"evaluator names must be unique; set name= on one of {repeated}")
    unknown = [gate.evaluator for gate in gates if gate.evaluator not in names]
    if unknown:
        raise ConfigError(f"gates refer to evaluators that are not in the run: {unknown}")
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise DatasetError(f"case id {case.id!r} appears twice; give each case its own id")
        seen.add(case.id)


def _run_case(case: Case, evaluators: Sequence[Evaluator], target: Target | None) -> CaseResult:
    if target is not None:
        try:
            case = _call_target(case, target)
        except Exception as exc:
            error = f"target failed: {type(exc).__name__}: {exc}"
            scores = [
                Score.error(
                    error,
                    name=evaluator.name,
                    direction=evaluator.direction,
                    threshold=evaluator.threshold,
                    metadata={"error_type": type(exc).__name__},
                )
                for evaluator in evaluators
            ]
            return CaseResult(case, scores, error)
    return CaseResult(case, [evaluator.evaluate(case) for evaluator in evaluators])


def _call_target(case: Case, target: Target) -> Case:
    started = time.perf_counter()
    result = target(case.input)
    if inspect.iscoroutine(result):
        result = run_sync(result)
    latency_ms = (time.perf_counter() - started) * 1000
    if not isinstance(result, TargetResult):
        return case.with_updates(output=result, latency_ms=latency_ms)
    changes: dict[str, Any] = {"output": result.output, "latency_ms": latency_ms}
    for name in ("context", "retrieved_ids", "tool_calls"):
        if getattr(result, name) is not None:
            changes[name] = getattr(result, name)
    changes["metadata"] = {**case.metadata, **result.metadata}
    return case.with_updates(**changes)
