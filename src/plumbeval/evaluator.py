"""The evaluator interface and the ``@evaluator`` decorator."""

from __future__ import annotations

import asyncio
import copy
import inspect
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, overload

from plumbeval import tracing
from plumbeval._async import run_sync
from plumbeval.types import Case, Direction, Score, Usage

_MISSING = inspect.Parameter.empty


class Evaluator(ABC):
    """Base class for everything that can score a case.

    Subclasses implement :meth:`score`. Callers use :meth:`evaluate`, which adds
    pass/fail, timing and tracing, and turns exceptions into error scores.
    """

    name: str
    direction: Direction = "higher"
    threshold: float | None = None

    @abstractmethod
    def score(self, case: Case) -> Score:
        """Score one case. May raise; :meth:`evaluate` handles it."""

    def evaluate(self, case: Case | Mapping[str, Any]) -> Score:
        """Score one case. Never raises for a failing evaluator."""
        case = case if isinstance(case, Case) else Case.from_dict(case)
        started = time.perf_counter()
        with tracing.evaluation_span(self.name, case.id) as span:
            try:
                score = self.score(case)
            except Exception as exc:
                score = Score.error(
                    f"{type(exc).__name__}: {exc}",
                    usage=getattr(exc, "usage", None) or Usage(),
                    metadata={"error_type": type(exc).__name__},
                )
            score.name = self.name
            score.direction = self.direction
            score.threshold = self.threshold
            score.duration_ms = (time.perf_counter() - started) * 1000
            if score.value is None:
                score.passed = None
            elif self.threshold is not None:
                score.passed = meets(score.value, self.threshold, self.direction)
            tracing.record_score(span, score)
        return score

    async def aevaluate(self, case: Case | Mapping[str, Any]) -> Score:
        """Async version of :meth:`evaluate`. Does not block the event loop."""
        return await asyncio.to_thread(self.evaluate, case)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, direction={self.direction!r}, "
            f"threshold={self.threshold!r})"
        )


def meets(value: float, threshold: float, direction: Direction) -> bool:
    """Whether ``value`` is on the good side of ``threshold``. The threshold itself passes."""
    # The tolerance keeps 0.1 + 0.2 style rounding from failing a threshold of 0.3.
    if direction == "higher":
        return value >= threshold - 1e-9
    return value <= threshold + 1e-9


class FunctionEvaluator(Evaluator):
    """An evaluator made from a plain function by :func:`evaluator`."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        direction: Direction = "higher",
        threshold: float | None = None,
    ) -> None:
        check_direction(direction)
        self.fn = fn
        self.name = name or getattr(fn, "__name__", type(fn).__name__)
        self.direction = direction
        self.threshold = threshold
        self.options: dict[str, Any] = {}
        self.__doc__ = fn.__doc__
        self._fields: dict[str, Any] = {}
        self._option_names: set[str] = set()
        for param in inspect.signature(fn).parameters.values():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise TypeError(f"evaluator {self.name!r} cannot take *args or **kwargs")
            if param.kind is param.KEYWORD_ONLY:
                self._option_names.add(param.name)
            else:
                self._fields[param.name] = param.default
        self._required_options = {
            p.name
            for p in inspect.signature(fn).parameters.values()
            if p.kind is p.KEYWORD_ONLY and p.default is _MISSING
        }

    def __call__(self, *args: Any, **options: Any) -> FunctionEvaluator:
        """Return a copy with different options, e.g. ``token_f1(threshold=0.8)``."""
        if args:
            raise TypeError(
                f"{self.name}(...) sets options and takes keyword arguments only. "
                f"To score something, use {self.name}.evaluate({{...}})"
            )
        clone = copy.copy(self)
        clone.options = dict(self.options)
        for key, value in options.items():
            if key == "direction":
                check_direction(value)
            if key in ("name", "threshold", "direction"):
                setattr(clone, key, value)
            elif key in self._option_names:
                clone.options[key] = value
            else:
                allowed = sorted({"name", "threshold", "direction"} | self._option_names)
                raise TypeError(f"{self.name} has no option {key!r}; options are {allowed}")
        return clone

    def score(self, case: Case) -> Score:
        unset = self._required_options - self.options.keys()
        if unset:
            raise TypeError(f"{self.name} needs the option(s) {sorted(unset)}")
        kwargs: dict[str, Any] = {}
        missing = []
        for field_name, default in self._fields.items():
            value = case if field_name == "case" else case.get(field_name)
            if value is not None:
                kwargs[field_name] = value
            elif default is _MISSING:
                missing.append(field_name)
        if missing:
            return Score.skipped(f"case has no {', '.join(missing)}")
        result = self.fn(**kwargs, **self.options)
        if inspect.iscoroutine(result):
            result = run_sync(result)
        return result if isinstance(result, Score) else Score(value=result)


@overload
def evaluator(fn: Callable[..., Any], /) -> FunctionEvaluator: ...


@overload
def evaluator(
    *,
    name: str | None = ...,
    direction: Direction = ...,
    threshold: float | None = ...,
) -> Callable[[Callable[..., Any]], FunctionEvaluator]: ...


def evaluator(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    direction: Direction = "higher",
    threshold: float | None = None,
) -> Any:
    """Turn a function into an evaluator.

    Ordinary parameters are filled from the case by name. Keyword-only parameters
    are options. The function returns a number, a bool or a :class:`Score`, and may
    be async.

    >>> @evaluator(threshold=1.0)
    ... def mentions(output, *, word):
    ...     return word in output
    >>> mentions(word="refund").evaluate({"output": "Your refund is on its way"}).passed
    True
    """

    def wrap(func: Callable[..., Any]) -> FunctionEvaluator:
        return FunctionEvaluator(func, name=name, direction=direction, threshold=threshold)

    return wrap if fn is None else wrap(fn)


def check_direction(direction: str) -> None:
    if direction not in ("higher", "lower"):
        raise ValueError(f"direction must be 'higher' or 'lower', got {direction!r}")
