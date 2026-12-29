"""Metrics for JSON output."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from plumbeval.evaluator import evaluator
from plumbeval.types import Score


def _load(output: Any) -> Any:
    def reject(token: str) -> Any:
        raise ValueError(f"{token} is not valid JSON")

    if isinstance(output, str):
        return json.loads(output, parse_constant=reject)
    return output


@evaluator(threshold=1.0)
def json_valid(output: Any) -> Score:
    """1 if the output parses as JSON. A Markdown code fence around it is a failure."""
    try:
        _load(output)
    except ValueError as exc:
        return Score(0.0, reason=str(exc))
    return Score(1.0)


@evaluator(threshold=1.0)
def json_schema(output: Any, *, schema: dict[str, Any]) -> Score:
    """1 if the output satisfies a JSON Schema. Needs ``pip install plumbeval[schema]``."""
    try:
        import jsonschema
    except ImportError as exc:
        raise ImportError("json_schema needs: pip install 'plumbeval[schema]'") from exc
    validator = jsonschema.validators.validator_for(schema)
    validator.check_schema(schema)
    try:
        data = _load(output)
    except ValueError as exc:
        return Score(0.0, reason=str(exc))
    errors = sorted(validator(schema).iter_errors(data), key=lambda e: list(map(str, e.path)))
    if not errors:
        return Score(1.0)
    shown = "; ".join(f"{error.json_path}: {error.message}" for error in errors[:5])
    return Score(0.0, reason=shown, metadata={"error_count": len(errors)})


def _flatten(value: Any, path: str = "$") -> dict[str, Any]:
    if isinstance(value, Mapping) and value:
        items = [(f"{path}.{key}", child) for key, child in value.items()]
    elif isinstance(value, list) and value:
        items = [(f"{path}[{i}]", child) for i, child in enumerate(value)]
    else:
        return {path: value}
    flat: dict[str, Any] = {}
    for child_path, child in items:
        flat.update(_flatten(child, child_path))
    return flat


def json_equal(a: Any, b: Any) -> bool:
    """Equality as JSON sees it: 1 equals 1.0, but true does not equal 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


@evaluator
def json_fields(output: Any, expected: Any) -> Score:
    """F1 over the leaf values of the output and the expected object.

    Missing, wrong and invented fields all lower the score.
    """
    expected_leaves = _flatten(_load(expected))
    try:
        output_leaves = _flatten(_load(output))
    except ValueError as exc:
        return Score(0.0, reason=str(exc))
    wrong = [
        path
        for path, value in expected_leaves.items()
        if path in output_leaves and not json_equal(output_leaves[path], value)
    ]
    missing = [path for path in expected_leaves if path not in output_leaves]
    extra = [path for path in output_leaves if path not in expected_leaves]
    correct = len(expected_leaves) - len(wrong) - len(missing)
    problems = [
        f"{kind}: {', '.join(paths[:5])}"
        for kind, paths in (("wrong", wrong), ("missing", missing), ("extra", extra))
        if paths
    ]
    return Score(
        2 * correct / (len(expected_leaves) + len(output_leaves)),
        reason="; ".join(problems) or None,
        metadata={"wrong": wrong, "missing": missing, "extra": extra},
    )
