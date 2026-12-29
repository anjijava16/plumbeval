"""Check what an agent did, not only what it said."""

from plumbeval import evaluate, reports
from plumbeval.metrics import contains, tool_calls_match, tools_allowed

LOOKUP = {"name": "get_order", "arguments": {"id": 7}}
REFUND = {"name": "refund_order", "arguments": {"id": 7}}

cases = [
    {
        "id": "refund-done",
        "input": "Refund order 7",
        "output": "Order 7 has been refunded.",
        "expected": "refunded",
        "tool_calls": [LOOKUP, REFUND],
        "expected_tool_calls": [LOOKUP, REFUND],
    },
    {
        # The answer looks right, but the refund never happened.
        "id": "refund-claimed",
        "input": "Refund order 7, please",
        "output": "Order 7 has been refunded.",
        "expected": "refunded",
        "tool_calls": [LOOKUP],
        "expected_tool_calls": [LOOKUP, REFUND],
    },
]

run = evaluate(
    cases,
    [contains, tool_calls_match, tools_allowed(allowed=["get_order", "refund_order"])],
)
print(reports.to_text(run))
assert not run.passed
