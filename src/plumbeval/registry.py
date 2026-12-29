"""Find evaluators by name, for config files and the command line."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import Any

from plumbeval import judges, metrics
from plumbeval.errors import ConfigError
from plumbeval.evaluator import Evaluator, FunctionEvaluator

ENTRY_POINT_GROUP = "plumbeval.evaluators"

METRICS: dict[str, FunctionEvaluator] = {name: getattr(metrics, name) for name in metrics.__all__}

JUDGES: dict[str, Callable[..., Evaluator]] = {
    "answer_relevance": judges.answer_relevance,
    "coherence": judges.coherence,
    "context_relevance": judges.context_relevance,
    "correctness": judges.correctness,
    "faithfulness": judges.faithfulness,
    "hallucination": judges.hallucination,
    "judge": judges.Judge,
    "task_completion": judges.task_completion,
    "toxicity": judges.toxicity,
}


def import_object(path: str) -> Any:
    """Import ``"package.module:name"``."""
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute:
        raise ConfigError(f"{path!r} should look like package.module:name")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(f"cannot import {module_name!r}: {exc}") from exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ConfigError(f"module {module_name!r} has no {attribute!r}") from exc


def build(name: str, options: Mapping[str, Any], judge_options: Mapping[str, Any]) -> Evaluator:
    """Create an evaluator from its name.

    Looks at built-in metrics, built-in judges, ``module:object`` paths and installed
    plugins, in that order. ``judge_options`` (model, cache) only go to built-in judges.
    """
    try:
        if name in METRICS:
            return METRICS[name](**options)
        if name in JUDGES:
            merged = {**judge_options, **options}
            if "model" not in merged:
                raise ConfigError(f"{name} needs a judge model; set 'model' in the config")
            return JUDGES[name](**merged)
        if ":" in name:
            return _finish(name, import_object(name), options)
        for plugin in entry_points(group=ENTRY_POINT_GROUP):
            if plugin.name == name:
                return _finish(name, plugin.load(), options)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"evaluator {name!r}: {exc}") from exc
    raise ConfigError(f"unknown evaluator {name!r}; run 'plumbeval list' to see what there is")


def _finish(name: str, found: Any, options: Mapping[str, Any]) -> Evaluator:
    if isinstance(found, FunctionEvaluator):
        return found(**options)
    if isinstance(found, Evaluator):
        if options:
            raise ConfigError(f"{name} is already configured and takes no options")
        return found
    problem = ""
    if callable(found):  # an Evaluator subclass, or a function that returns one
        try:
            built = found(**options)
        except TypeError as exc:
            problem = f" ({exc})"
        else:
            if isinstance(built, Evaluator):
                return built
    raise ConfigError(
        f"{name} is not an evaluator{problem}; did you forget the @evaluator decorator?"
    )
