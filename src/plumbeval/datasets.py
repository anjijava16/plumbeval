"""Read cases from JSONL, JSON and CSV files."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from plumbeval.errors import DatasetError
from plumbeval.types import Case

_LIST_FIELDS = (
    "context",
    "retrieved_ids",
    "relevant_ids",
    "tool_calls",
    "expected_tool_calls",
)


def load_cases(path: str | Path, *, fields: Mapping[str, str] | None = None) -> list[Case]:
    """Load cases from a ``.jsonl``, ``.json`` or ``.csv`` file.

    ``fields`` maps case fields to the file's own column names, for example
    ``{"output": "answer"}``. In CSV files an empty cell means "not given", and list fields
    such as ``context`` may hold a JSON array.
    """
    path = Path(path)
    readers = {".jsonl": _read_jsonl, ".json": _read_json, ".csv": _read_csv}
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise DatasetError(f"{path}: unsupported file type; use one of {sorted(readers)}")
    if not path.is_file():
        raise DatasetError(f"{path}: file not found")
    cases = []
    for where, row in reader(path):
        if not isinstance(row, dict):
            raise DatasetError(f"{path}, {where}: expected an object, got {type(row).__name__}")
        try:
            cases.append(Case.from_dict(_rename(row, fields or {})))
        except (ValueError, TypeError) as exc:
            raise DatasetError(f"{path}, {where}: {exc}") from exc
    if not cases:
        raise DatasetError(f"{path}: the file has no cases")
    return cases


def _rename(row: dict[str, Any], fields: Mapping[str, str]) -> dict[str, Any]:
    if not fields:
        return row
    missing = [source for source in fields.values() if source not in row]
    if missing:
        raise ValueError(f"no column named {missing[0]!r}")
    renamed = {key: value for key, value in row.items() if key not in fields.values()}
    renamed.update({name: row[source] for name, source in fields.items()})
    return renamed


def _read_jsonl(path: Path) -> Iterator[tuple[str, Any]]:
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield f"line {number}", json.loads(line)
                except ValueError as exc:
                    raise DatasetError(f"{path}, line {number}: {exc}") from exc


def _read_json(path: Path) -> Iterator[tuple[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise DatasetError(f"{path}: {exc}") from exc
    if not isinstance(data, list):
        raise DatasetError(f"{path}: expected a list of cases")
    for number, row in enumerate(data, 1):
        yield f"item {number}", row


def _read_csv(path: Path) -> Iterator[tuple[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            where = f"line {reader.line_num}"
            if None in row:
                raise DatasetError(f"{path}, {where}: more cells than column headings")
            cleaned: dict[str, Any] = {k: v for k, v in row.items() if v not in (None, "")}
            for name in _LIST_FIELDS:
                value = cleaned.get(name)
                if isinstance(value, str) and value.lstrip().startswith("["):
                    try:
                        cleaned[name] = json.loads(value)
                    except ValueError:
                        if name != "context":  # context may be prose that starts with "["
                            raise DatasetError(
                                f"{path}, {where}: {name} is not valid JSON"
                            ) from None
            if "latency_ms" in cleaned:
                try:
                    cleaned["latency_ms"] = float(cleaned["latency_ms"])
                except ValueError:
                    raise DatasetError(f"{path}, {where}: latency_ms is not a number") from None
            yield where, cleaned
