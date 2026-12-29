import asyncio
import json
import threading
import time

import pytest

from plumbeval import (
    Case,
    ConfigError,
    DatasetError,
    EvalRun,
    Evaluator,
    Gate,
    Score,
    TargetResult,
    ToolCall,
    aevaluate,
    assert_passes,
    evaluate,
    evaluator,
    load_cases,
)
from plumbeval.metrics import contains, exact_match, latency, token_f1, word_error_rate


@evaluator(threshold=1.0)
def picky(output):
    if output == "boom":
        raise RuntimeError("kaput")
    return output == "good"


def test_scores_without_a_value_cannot_pretend_to_have_one():
    with pytest.raises(ValueError, match="finite"):
        Score(float("nan"))
    with pytest.raises(ValueError, match="needs a value"):
        Score()
    with pytest.raises(ValueError, match="cannot carry a value"):
        Score(0.0, status="error")


def test_evaluator_reads_fields_metadata_and_options():
    @evaluator(name="tone", direction="lower", threshold=0.5)
    def check(output, locale, note="none", *, weight=1.0):
        assert (locale, note) == ("en", "none")
        return weight * len(output)

    score = check(weight=0.1).evaluate({"output": "abc", "locale": "en"})
    assert (score.name, score.value, score.passed) == ("tone", pytest.approx(0.3), True)
    assert check.evaluate({"output": "abc", "locale": "en"}).passed is False


def test_configuring_does_not_change_the_original_or_the_case():
    strict = token_f1(threshold=0.9, name="strict")
    assert (token_f1.threshold, token_f1.name) == (None, "token_f1")
    assert "strict" in repr(strict)
    data = {"output": "a", "expected": "a"}
    strict.evaluate(data)
    assert data == {"output": "a", "expected": "a"}


def test_misuse_is_reported():
    with pytest.raises(TypeError, match="evaluate"):
        exact_match({"output": "a"})
    with pytest.raises(TypeError, match="no option 'treshold'"):
        token_f1(treshold=1)
    with pytest.raises(ValueError, match="direction"):
        token_f1(direction="up")
    with pytest.raises(TypeError, match="args"):
        evaluator(lambda *args: 1)


def test_missing_field_is_skipped_and_exception_is_an_error():
    skipped = exact_match.evaluate({"output": "a"})
    assert (skipped.status, skipped.value, skipped.passed) == ("skipped", None, None)
    assert skipped.reason == "case has no expected"
    error = picky.evaluate({"output": "boom"})
    assert (error.status, error.value, error.passed) == ("error", None, None)
    assert error.reason == "RuntimeError: kaput"


def test_async_evaluators_work_from_sync_and_async_code():
    @evaluator
    async def slow(output):
        await asyncio.sleep(0)
        return len(output)

    assert [slow.evaluate({"output": "abc"}).value for _ in range(3)] == [3, 3, 3]
    assert asyncio.run(slow.aevaluate({"output": "ab"})).value == 2


def test_blocking_call_inside_an_async_evaluator_fails_instead_of_hanging():
    @evaluator
    async def inner(output):
        return 1

    @evaluator
    async def outer(output):
        score = inner.evaluate({"output": output})
        assert score.status == "error"
        assert "aevaluate" in score.reason
        return 1

    assert outer.evaluate({"output": "x"}).status == "ok"


def test_evaluator_subclass():
    class Always(Evaluator):
        name = "always"
        threshold = 1.0

        def score(self, case):
            return Score(1.0)

    assert Always().evaluate({}).passed


def test_case_parsing():
    case = Case.from_dict({"input": "q", "context": "one", "locale": "en", "metadata": {"a": 1}})
    assert case.context == ["one"]
    assert case.metadata == {"a": 1, "locale": "en"}
    assert Case(input="q", output="1").id == Case(input="q", output="2").id
    assert Case(input="q").id != Case(input="r").id
    call = ToolCall.parse({"name": "f", "arguments": '{"a": 1}'})
    assert call == ToolCall("f", {"a": 1})
    for bad in ({"tool_calls": [{"nom": "f"}]}, {"retrieved_ids": "abc"}, {"metadata": 3}):
        with pytest.raises(ValueError, match=r"tool call|must be"):
            Case.from_dict(bad)


CASES = [{"id": str(i), "output": o} for i, o in enumerate(["good", "bad", "boom", "good"])]


def test_summary_keeps_errors_out_of_the_mean():
    run = evaluate(CASES, [picky])
    summary = run.summaries["picky"]
    assert (summary.scored, summary.errors, summary.skipped) == (3, 1, 0)
    assert summary.mean == pytest.approx(2 / 3)
    assert summary.pass_rate == pytest.approx(2 / 3)
    assert summary.pass_rate_interval[0] < 2 / 3 < summary.pass_rate_interval[1]
    assert not run.passed


def test_gates():
    def failures(**options):
        return evaluate(CASES, [picky], gates=[Gate("picky", **options)]).gate_results[0].failures

    assert failures(max_error_rate=0.25, min_mean=0.6) == []
    assert failures(min_mean=0.6) == ["error rate 25.0% > 0.0%"]
    assert failures(max_error_rate=1, min_mean=0.9) == ["mean 0.667 < 0.9"]
    assert failures(max_error_rate=1, max_mean=0.5) == ["mean 0.667 > 0.5"]
    assert failures(max_error_rate=1, min_pass_rate=0.9) == ["pass rate 66.7% < 90.0%"]


def test_errors_can_count_as_failures_instead():
    def failures(rate):
        gate = Gate("picky", min_pass_rate=rate, errors_fail=True)
        return evaluate(CASES, [picky], gates=[gate]).gate_results[0].failures

    assert failures(0.5) == []  # 2 of 4, where 2 of 3 were scored
    assert failures(0.6) == ["pass rate 50.0% < 60.0% with 1 errors counted as failures"]
    with pytest.raises(ConfigError, match="needs min_pass_rate"):
        Gate("picky", errors_fail=True)


def test_an_evaluator_that_scored_nothing_fails():
    run = evaluate([{"output": "a"}], [exact_match], gates=[Gate("exact_match")])
    assert not run.passed
    assert "nothing was scored" in run.gate_results[0].failures[0]
    assert not evaluate([{"output": "a"}], [exact_match]).passed


def test_gate_details():
    cases = [{"input": 1, "output": "a", "expected": "a"}, {"input": 2, "output": "a"}]
    gate = Gate("exact_match", max_skip_rate=0.1)
    assert "skip rate" in evaluate(cases, [exact_match], gates=[gate]).gate_results[0].failures[0]
    gate = Gate("token_f1", min_pass_rate=0.5)
    assert "no threshold" in evaluate(cases, [token_f1], gates=[gate]).gate_results[0].failures[0]
    with pytest.raises(ConfigError, match="between 0 and 1"):
        Gate("x", min_pass_rate=95)


def test_without_gates_a_metric_without_threshold_does_not_fail_the_run():
    assert evaluate([{"output": "a", "expected": "b"}], [token_f1]).passed


def test_target():
    def target(question):
        if question == "bad":
            raise TimeoutError("too slow")
        return TargetResult(question.upper(), context=["doc"], metadata={"k": 1})

    cases = [{"input": "hi", "expected": "HI", "j": 2}, {"input": "bad", "expected": "BAD"}]
    run = evaluate(cases, [exact_match, latency], target=target)
    good, bad = run.results
    assert good.scores[0].passed
    assert good.case.context == ["doc"]
    assert good.case.metadata == {"j": 2, "k": 1}
    assert good.case.latency_ms >= 0
    assert bad.error == "target failed: TimeoutError: too slow"
    assert [s.status for s in bad.scores] == ["error", "error"]
    assert run.summaries["exact_match"].errors == 1


def test_async_target_and_async_api():
    async def target(question):
        await asyncio.sleep(0)
        return question

    async def main():
        return await aevaluate([{"input": "a", "expected": "a"}], [exact_match], target=target)

    assert asyncio.run(main()).passed


def test_cases_run_in_parallel_and_keep_their_order():
    barrier = threading.Barrier(4, timeout=5)

    def target(number):
        barrier.wait()
        time.sleep(0.01 * (4 - number))
        return str(number)

    seen = []
    cases = [{"input": i, "expected": str(i)} for i in range(4)]
    run = evaluate(cases, [exact_match], target=target, max_workers=4, on_result=seen.append)
    assert run.passed
    assert [r.case.input for r in run.results] == [0, 1, 2, 3]
    assert len(seen) == 4


@pytest.mark.parametrize(
    ("cases", "evaluators", "options", "error"),
    [
        ([], [exact_match], {}, DatasetError),
        ([{"id": 1}, {"id": 1}], [exact_match], {}, DatasetError),
        ([{}], [], {}, ConfigError),
        ([{}], [exact_match, exact_match], {}, ConfigError),
        ([{}], [exact_match], {"gates": [Gate("nope")]}, ConfigError),
        ([{}], [exact_match], {"max_workers": 0}, ConfigError),
    ],
)
def test_bad_runs_are_refused(cases, evaluators, options, error):
    with pytest.raises(error):
        evaluate(cases, evaluators, **options)


def test_save_and_load(tmp_path):
    cases = [{"input": "q", "output": "secret", "expected": "b", "tool_calls": ["f"]}]
    run = evaluate(cases, [exact_match, word_error_rate], gates=[Gate("exact_match", min_mean=0.5)])
    run.save(tmp_path / "deep" / "run.json")
    loaded = EvalRun.load(tmp_path / "deep" / "run.json")
    assert loaded.to_dict() == run.to_dict()
    run.save(tmp_path / "bare.json", include_content=False)
    assert "secret" not in (tmp_path / "bare.json").read_text()
    assert EvalRun.load(tmp_path / "bare.json").summaries == run.summaries


@pytest.mark.parametrize(
    "text", ["nope", "[]", "{}", '{"format_version": 99}', '{"format_version": 1}']
)
def test_loading_something_else_is_a_clear_error(tmp_path, text):
    path = tmp_path / "x.json"
    path.write_text(text)
    with pytest.raises(DatasetError):
        EvalRun.load(path)


def test_assert_passes():
    case = {"output": "It is Paris", "expected": "Paris"}
    assert len(assert_passes(case, contains)) == 1
    with pytest.raises(AssertionError) as info:
        assert_passes({"output": "Rome", "expected": "Paris"}, contains, picky)
    assert "contains: 0.000, needs >= 1" in str(info.value)
    assert "picky" in str(info.value)
    with pytest.raises(AssertionError, match="skipped"):
        assert_passes({"output": "x"}, contains)
    with pytest.raises(ValueError, match="no threshold"):
        assert_passes(case, token_f1)
    with pytest.raises(ValueError, match="at least one"):
        assert_passes(case)


def test_load_jsonl_and_json(tmp_path):
    rows = [{"question": "q", "answer": "é", "lang": "fr"}, {"question": "r", "answer": "b"}]
    fields = {"input": "question", "output": "answer"}
    (tmp_path / "a.jsonl").write_text("\n\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps(rows), encoding="utf-8")
    first = load_cases(tmp_path / "a.jsonl", fields=fields)
    assert first == load_cases(tmp_path / "a.json", fields=fields)
    assert (first[0].input, first[0].output, first[0].metadata) == ("q", "é", {"lang": "fr"})


def test_load_csv(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text(
        'input,output,expected,relevant_ids,context,latency_ms\nq,a,,"[""d1""]",[sic] note,12\n',
        encoding="utf-8-sig",
    )
    (case,) = load_cases(path)
    assert case.expected is None
    assert case.relevant_ids == ["d1"]
    assert case.context == ["[sic] note"]
    assert case.latency_ms == 12.0


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("a.jsonl", '{"input": 1}\n{oops', "line 2"),
        ("a.jsonl", "[1]", "expected an object"),
        ("a.jsonl", "", "no cases"),
        ("a.jsonl", '{"tool_calls": "x"}', "line 1: tool_calls must be a list"),
        ("a.json", "{}", "expected a list"),
        ("a.json", "{", "a.json"),
        ("a.txt", "", "unsupported"),
        ("a.csv", "input\n1,2\n", "more cells"),
        ("a.csv", "latency_ms\nfast\n", "not a number"),
        ("a.csv", 'relevant_ids\n"[1"\n', "not valid JSON"),
    ],
)
def test_bad_datasets_say_where_the_problem_is(tmp_path, name, text, message):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(DatasetError, match=message):
        load_cases(path)


def test_missing_file_and_column(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_cases(tmp_path / "none.jsonl")
    (tmp_path / "a.jsonl").write_text('{"q": 1}')
    with pytest.raises(DatasetError, match="no column named 'question'"):
        load_cases(tmp_path / "a.jsonl", fields={"input": "question"})
