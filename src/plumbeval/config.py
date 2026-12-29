"""Read YAML run configurations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from plumbeval.cache import VerdictCache
from plumbeval.datasets import load_cases
from plumbeval.errors import ConfigError
from plumbeval.evaluator import Evaluator
from plumbeval.models import get_model
from plumbeval.registry import JUDGES, build, import_object
from plumbeval.runner import Gate, Target
from plumbeval.types import Case

_KEYS = {
    "name",
    "dataset",
    "fields",
    "target",
    "model",
    "cache",
    "max_workers",
    "evaluators",
    "gates",
    "reports",
}
_REPORTS = {"json", "markdown", "junit"}


@dataclass
class RunConfig:
    """Everything :func:`plumbeval.evaluate` needs, loaded and checked."""

    name: str
    cases: list[Case]
    evaluators: list[Evaluator]
    gates: list[Gate] = field(default_factory=list)
    target: Target | None = None
    max_workers: int = 8
    reports: dict[str, Path] = field(default_factory=dict)


def load_config(path: str | Path) -> RunConfig:
    """Load a config file. Paths inside it are relative to the file itself.

    A config can name Python objects to import, so treat it as code: only run configs you
    trust.
    """
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} should contain a mapping")
    _only(data, _KEYS, "config")
    for key in ("dataset", "evaluators"):
        if not data.get(key):
            raise ConfigError(f"{path}: {key!r} is required")

    root = path.resolve().parent
    reports = _mapping(data.get("reports"), "reports")
    _only(reports, _REPORTS, "reports")
    max_workers = data.get("max_workers", 8)
    if not isinstance(max_workers, int) or isinstance(max_workers, bool):
        raise ConfigError("max_workers must be a whole number")
    target = None
    if data.get("target"):
        target = import_object(str(data["target"]))
        if not callable(target):
            raise ConfigError(f"target {data['target']!r} is not callable")
    return RunConfig(
        name=str(data.get("name") or path.stem),
        cases=load_cases(
            root / str(data["dataset"]), fields=_mapping(data.get("fields"), "fields")
        ),
        evaluators=_evaluators(data["evaluators"], data, root),
        gates=_gates(data.get("gates") or []),
        target=target,
        max_workers=max_workers,
        reports={kind: root / str(where) for kind, where in reports.items()},
    )


def _judge_options(data: Mapping[str, Any], root: Path) -> dict[str, Any]:
    options: dict[str, Any] = {}
    model = data.get("model")
    if model:
        settings = {"name": model} if isinstance(model, str) else _mapping(model, "model").copy()
        spec = settings.pop("name", None)
        if not isinstance(spec, str):
            raise ConfigError("model needs a 'name', written as provider/model")
        if "api_key" in settings:
            raise ConfigError("do not put api_key in a config file; use an environment variable")
        options["model"] = get_model(spec, **settings)
    cache = data.get("cache")
    if cache:
        options["cache"] = VerdictCache(root / (".plumbeval_cache.db" if cache is True else cache))
    return options


def _evaluators(items: Any, data: Mapping[str, Any], root: Path) -> list[Evaluator]:
    if not isinstance(items, list):
        raise ConfigError("evaluators must be a list")
    # Only create a client if a judge will use it, so other runs need no API key.
    names = {next(iter(item), None) if isinstance(item, dict) else str(item) for item in items}
    judge_options = _judge_options(data, root) if names & JUDGES.keys() else {}
    built = []
    for item in items:
        if isinstance(item, str):
            name, options = item, {}
        elif isinstance(item, dict) and len(item) == 1:
            name, raw = next(iter(item.items()))
            options = _mapping(raw, f"options of {name}")
        else:
            raise ConfigError(f"cannot read evaluator {item!r}; use a name or 'name: {{options}}'")
        built.append(build(str(name), options, judge_options))
    return built


def _gates(items: Any) -> list[Gate]:
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ConfigError("gates must be a list of mappings")
    try:
        return [Gate(**item) for item in items]
    except TypeError as exc:
        raise ConfigError(f"gates: {exc}") from exc


def _mapping(value: Any, what: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{what} must be a mapping")
    return value


def _only(data: Mapping[str, Any], allowed: set[str], what: str) -> None:
    unknown = sorted(str(key) for key in data if key not in allowed)
    if unknown:
        raise ConfigError(f"unknown {what} key(s) {unknown}; allowed: {sorted(allowed)}")
