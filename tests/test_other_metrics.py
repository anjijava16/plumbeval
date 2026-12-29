import math

import pytest

from plumbeval import metrics as m


def run(metric, **case):
    return metric.evaluate(case)


def test_json_valid():
    assert run(m.json_valid, output='{"a": 1}').passed
    assert not run(m.json_valid, output='```json\n{"a": 1}\n```').passed
    assert not run(m.json_valid, output='{"a": NaN}').passed
    assert run(m.json_valid, output={"already": "parsed"}).passed


def test_json_schema():
    schema = {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}}
    check = m.json_schema(schema=schema)
    assert run(check, output='{"id": 1}').passed
    score = run(check, output='{"id": "x"}')
    assert score.passed is False
    assert "$.id" in score.reason
    assert run(check, output="nope").passed is False
    assert run(m.json_schema(schema={"type": "nonsense"}), output="{}").status == "error"
    assert run(m.json_schema, output="{}").status == "error"


def test_json_fields():
    expected = {"name": "Ann", "items": [{"sku": 1}, {"sku": 2}]}
    assert run(m.json_fields, output=expected, expected=expected).value == 1
    output = {"name": "Bob", "items": [{"sku": 1}], "note": "hi"}
    score = run(m.json_fields, output=output, expected=expected)
    assert score.value == pytest.approx(2 / 6)
    assert score.metadata == {
        "wrong": ["$.name"],
        "missing": ["$.items[1].sku"],
        "extra": ["$.note"],
    }
    assert run(m.json_fields, output={"a": True}, expected={"a": 1}).value == 0
    assert run(m.json_fields, output="nope", expected={}).value == 0


def test_retrieval():
    case = {"retrieved_ids": ["a", "x", "b", "y"], "relevant_ids": ["a", "b", "c"]}
    assert run(m.precision_at_k(k=2), **case).value == 0.5
    assert run(m.precision_at_k(k=8), **case).value == 0.25
    assert run(m.recall_at_k(k=4), **case).value == pytest.approx(2 / 3)
    assert run(m.hit_rate_at_k(k=1), **case).value == 1
    assert run(m.reciprocal_rank, retrieved_ids=["x", "a"], relevant_ids=["a"]).value == 0.5
    assert run(m.reciprocal_rank, retrieved_ids=[], relevant_ids=["a"]).value == 0
    ideal = 1 + 1 / math.log2(3) + 1 / 2
    assert run(m.ndcg_at_k(k=4), **case).value == pytest.approx((1 + 1 / 2) / ideal)


def test_repeated_documents_count_once():
    case = {"retrieved_ids": ["a", "a", "a"], "relevant_ids": ["a", "b"]}
    assert run(m.recall_at_k(k=3), **case).value == 0.5
    assert run(m.precision_at_k(k=3), **case).value == pytest.approx(1 / 3)
    assert run(m.ndcg_at_k(k=3), **case).value < 1


def test_retrieval_without_labels_is_not_a_score():
    assert run(m.recall_at_k, retrieved_ids=["a"], relevant_ids=[]).status == "error"
    assert run(m.recall_at_k, retrieved_ids=["a"]).status == "skipped"
    assert run(m.recall_at_k(k=0), retrieved_ids=["a"], relevant_ids=["a"]).status == "error"


SEARCH = {"name": "search", "arguments": {"q": "x"}}
REFUND = {"name": "refund", "arguments": {"id": 1}}


@pytest.mark.parametrize(
    ("options", "actual", "passed"),
    [
        ({}, [SEARCH, REFUND], True),
        ({}, [REFUND, SEARCH], False),
        ({"ordered": False}, [REFUND, SEARCH], True),
        ({}, [SEARCH, SEARCH, REFUND], False),
        ({"allow_extra": True}, [SEARCH, SEARCH, REFUND], True),
        ({}, [SEARCH], False),
        ({}, [SEARCH, {"name": "refund", "arguments": {"id": 2}}], False),
        ({"check_arguments": False}, [SEARCH, "refund"], True),
        ({}, [], False),
    ],
)
def test_tool_calls_match(options, actual, passed):
    score = m.tool_calls_match(**options).evaluate(
        {"tool_calls": actual, "expected_tool_calls": [SEARCH, REFUND]}
    )
    assert score.passed is passed, score.reason


def test_expecting_no_tool_calls():
    assert run(m.tool_calls_match, tool_calls=[], expected_tool_calls=[]).passed
    assert not run(m.tool_calls_match, tool_calls=[REFUND], expected_tool_calls=[]).passed


def test_other_agent_metrics():
    case = {"tool_calls": ["a", "b", "b"], "expected_tool_calls": ["b", "a"]}
    assert run(m.tool_selection_f1, **case).value == pytest.approx(0.8)
    assert run(m.trajectory_similarity, **case).value == pytest.approx(0.4)
    assert run(m.repeated_tool_calls, **case).value == 1
    assert run(m.repeated_tool_calls, **case).passed is False
    assert run(m.tool_call_count(threshold=2), **case).passed is False
    score = run(m.tools_allowed(allowed=["a"]), **case)
    assert score.passed is False
    assert score.reason == "used: b"


def test_error_rates():
    text = "the refund was approved within five days"
    wrong = text.replace("approved", "rejected")
    assert run(m.character_error_rate, output=text, expected=text).value == 0
    assert run(m.word_error_rate, output=wrong, expected=text).value == pytest.approx(1 / 7)
    assert run(m.word_error_rate(threshold=0.2), output=wrong, expected=text).passed
    assert run(m.word_error_rate, output="a b c", expected="a").value == 2
    assert run(m.word_error_rate, output="a", expected="").status == "error"


def test_field_f1():
    score = run(m.field_f1, fields=["Name", "x", "y", "z"], expected_fields=["name", "b", "c", "d"])
    assert score.value == pytest.approx(0.25)
    assert score.metadata["missing"] == ["b", "c", "d"]


def test_bounding_box_iou():
    box = {"Left": 0, "Top": 0, "Width": 2, "Height": 2}
    shifted = {"left": 1, "top": 0, "width": 2, "height": 2}
    assert run(m.bounding_box_iou, bbox=box, expected_bbox=box).value == 1
    assert run(m.bounding_box_iou, bbox=box, expected_bbox=shifted).value == pytest.approx(1 / 3)
    assert run(m.bounding_box_iou, bbox={"left": 1}, expected_bbox=box).status == "error"


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("Nothing to see, call 555-0100", None),
        ("write to ann@example.com", "email"),
        ("ssn 123-45-6789", "us_ssn"),
        ("ssn 000-45-6789", None),
        ("card 4111 1111 1111 1111", "credit_card"),
        ("order 4111 1111 1111 1112", None),
        ("key AKIAIOSFODNN7EXAMPLE", "aws_access_key"),
    ],
)
def test_no_pii(text, kinds):
    score = run(m.no_pii, output=text)
    assert score.passed is (kinds is None)
    if kinds:
        assert kinds in score.reason
        assert text.split()[-1] not in score.reason


def test_no_pii_options():
    assert run(m.no_pii(kinds=["us_ssn"]), output="ann@example.com").passed
    assert run(m.no_pii(kinds=["phone"]), output="x").status == "error"


def test_latency():
    assert run(m.latency(threshold=100), latency_ms=99).passed
    assert not run(m.latency(threshold=100), latency_ms=101).passed
