"""Metrics for what an agent did, as opposed to what it said."""

from __future__ import annotations

import json
from collections import Counter

from plumbeval.evaluator import evaluator
from plumbeval.metrics._text import f1, lcs_length
from plumbeval.metrics.structured import json_equal
from plumbeval.types import Score, ToolCall


def _names(calls: list[ToolCall]) -> str:
    return " > ".join(call.name for call in calls) or "(none)"


@evaluator(threshold=1.0)
def tool_calls_match(
    tool_calls: list[ToolCall],
    expected_tool_calls: list[ToolCall],
    *,
    ordered: bool = True,
    check_arguments: bool = True,
    allow_extra: bool = False,
) -> Score:
    """1 if the agent made the expected tool calls.

    ``ordered=False`` ignores order. ``allow_extra=True`` tolerates additional calls,
    which is only safe when none of the extra tools change anything.
    """

    def same(a: ToolCall, b: ToolCall) -> bool:
        return a.name == b.name and (not check_arguments or json_equal(a.arguments, b.arguments))

    remaining = list(tool_calls)
    unmatched: list[ToolCall] = []
    if ordered:
        position = 0
        for wanted in expected_tool_calls:
            found = next(
                (i for i in range(position, len(remaining)) if same(remaining[i], wanted)), None
            )
            if found is None:
                unmatched.append(wanted)
            else:
                position = found + 1
    else:
        for wanted in expected_tool_calls:
            found = next((i for i, call in enumerate(remaining) if same(call, wanted)), None)
            if found is None:
                unmatched.append(wanted)
            else:
                del remaining[found]
    extra = len(tool_calls) - (len(expected_tool_calls) - len(unmatched))
    ok = not unmatched and (allow_extra or extra == 0)
    reason = None
    if not ok:
        reason = f"expected {_names(expected_tool_calls)}, got {_names(tool_calls)}"
        if check_arguments and [c.name for c in tool_calls] == [
            c.name for c in expected_tool_calls
        ]:
            reason += " (arguments differ)"
    return Score(float(ok), reason=reason)


@evaluator
def tool_selection_f1(tool_calls: list[ToolCall], expected_tool_calls: list[ToolCall]) -> float:
    """F1 over tool names, ignoring order and arguments. Gives partial credit."""
    left = Counter(call.name for call in tool_calls)
    right = Counter(call.name for call in expected_tool_calls)
    return f1((left & right).total(), left.total(), right.total())[2]


@evaluator
def trajectory_similarity(tool_calls: list[ToolCall], expected_tool_calls: list[ToolCall]) -> float:
    """F1 over the longest common subsequence of tool names. Order matters."""
    left = [call.name for call in tool_calls]
    right = [call.name for call in expected_tool_calls]
    return f1(lcs_length(left, right), len(left), len(right))[2]


@evaluator(threshold=1.0)
def tools_allowed(tool_calls: list[ToolCall], *, allowed: list[str]) -> Score:
    """1 if every tool the agent used is on the ``allowed`` list."""
    if isinstance(allowed, str):
        raise ValueError("allowed must be a list of tool names")
    banned = sorted({call.name for call in tool_calls} - set(allowed))
    return Score(float(not banned), reason=f"used: {', '.join(banned)}" if banned else None)


@evaluator(direction="lower", threshold=0.0)
def repeated_tool_calls(tool_calls: list[ToolCall]) -> int:
    """How many calls repeat an earlier one with identical arguments. A sign of looping."""
    keys = Counter(
        (call.name, json.dumps(call.arguments, sort_keys=True, default=str)) for call in tool_calls
    )
    return sum(count - 1 for count in keys.values())


@evaluator(direction="lower")
def tool_call_count(tool_calls: list[ToolCall]) -> int:
    """Number of tool calls. Set a threshold to enforce a budget."""
    return len(tool_calls)
