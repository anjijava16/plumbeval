"""Data types shared across the package."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Literal

Direction = Literal["higher", "lower"]
Status = Literal["ok", "error", "skipped"]


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation made by an agent."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, value: Any) -> ToolCall:
        """Build from a ToolCall, a bare tool name, or a ``{"name", "arguments"}`` mapping."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        if isinstance(value, Mapping) and isinstance(value.get("name"), str):
            arguments = value.get("arguments") or {}
            if isinstance(arguments, str):  # OpenAI returns arguments as a JSON string
                try:
                    arguments = json.loads(arguments)
                except ValueError as exc:
                    raise ValueError(
                        f"arguments of tool call {value['name']!r} are not valid JSON"
                    ) from exc
            if not isinstance(arguments, Mapping):
                raise ValueError(f"arguments of tool call {value['name']!r} must be an object")
            return cls(value["name"], dict(arguments))
        raise ValueError(f"cannot read a tool call from {value!r}")


@dataclass
class Case:
    """One thing to evaluate.

    Only fill in the fields your evaluators need. Anything that has no field of
    its own goes in ``metadata``, where evaluators can still ask for it by name.
    """

    input: Any = None
    output: Any = None
    expected: Any = None
    context: list[str] | None = None
    retrieved_ids: list[str] | None = None
    relevant_ids: list[str] | None = None
    tool_calls: list[ToolCall] | None = None
    expected_tool_calls: list[ToolCall] | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.context, str):
            self.context = [self.context]
        for name in ("context", "retrieved_ids", "relevant_ids"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, (str, bytes, Mapping)):
                    raise ValueError(f"{name} must be a list, got {type(value).__name__}")
                setattr(self, name, [str(item) for item in value])
        for name in ("tool_calls", "expected_tool_calls"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, (str, bytes, Mapping)):
                    raise ValueError(f"{name} must be a list, got {type(value).__name__}")
                setattr(self, name, [ToolCall.parse(item) for item in value])
        if not self.id:
            self.id = self._content_id()

    def _content_id(self) -> str:
        """Derive an id from the question, not the answer, so it survives a model change."""
        payload = json.dumps([self.input, self.expected], sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Case:
        """Build a case from a flat mapping. Unknown keys are kept in ``metadata``."""
        known = {f.name for f in fields(cls)}
        kwargs = {key: value for key, value in data.items() if key in known}
        metadata = kwargs.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be an object")
        extra = {key: value for key, value in data.items() if key not in known}
        kwargs["metadata"] = {**metadata, **extra}
        kwargs["id"] = "" if kwargs.get("id") is None else str(kwargs["id"])
        return cls(**kwargs)

    def get(self, name: str) -> Any:
        """Look a value up by field name, then in ``metadata``. ``None`` if absent."""
        if name in _CASE_FIELDS:
            return getattr(self, name)
        return self.metadata.get(name)

    def with_updates(self, **changes: Any) -> Case:
        """Copy the case with some fields replaced."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != {}}


_CASE_FIELDS = frozenset(f.name for f in fields(Case))


@dataclass
class Usage:
    """Tokens spent by judge calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.calls + other.calls,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass
class Score:
    """What one evaluator said about one case.

    ``value`` is ``None`` whenever ``status`` is not ``"ok"``. A judge that timed out
    has no opinion, and reporting that as 0.0 would look like a real result.
    """

    value: float | None = None
    name: str = ""
    status: Status = "ok"
    passed: bool | None = None
    label: str | None = None
    reason: str | None = None
    direction: Direction = "higher"
    threshold: float | None = None
    duration_ms: float | None = None
    usage: Usage = field(default_factory=Usage)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status == "ok":
            if self.value is None:
                raise ValueError("a score with status 'ok' needs a value")
            self.value = float(self.value)
            if not math.isfinite(self.value):
                raise ValueError(f"score value must be finite, got {self.value}")
        elif self.value is not None:
            raise ValueError(f"a score with status {self.status!r} cannot carry a value")

    @classmethod
    def error(cls, reason: str, **kwargs: Any) -> Score:
        return cls(status="error", reason=reason, **kwargs)

    @classmethod
    def skipped(cls, reason: str, **kwargs: Any) -> Score:
        return cls(status="skipped", reason=reason, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Score:
        values = dict(data)
        values["usage"] = Usage(**(values.get("usage") or {}))
        return cls(**values)
