# Guide

## Cases

A case is one thing to evaluate. Pass a `Case` or a plain dictionary.

| Field | Meaning |
|---|---|
| `id` | Name of the case. Derived from `input` and `expected` if you leave it out |
| `input` | What the application was asked |
| `output` | What it answered |
| `expected` | The reference answer, or a list of acceptable ones |
| `context` | List of passages the answer should rest on |
| `retrieved_ids`, `relevant_ids` | Ranked documents that were retrieved, and the ones that should be |
| `tool_calls`, `expected_tool_calls` | Tool names, or `{"name": ..., "arguments": {...}}` |
| `latency_ms` | Filled in when you use a target |
| `metadata` | Everything else. Unknown keys in a dictionary land here |

Fill in only what your evaluators read. `load_cases("cases.jsonl")` reads JSONL, JSON and CSV files,
and `fields={"output": "answer"}` maps your own column names.

## Evaluating an application

`target` is the function under test. It receives `input` and returns the output. To pass on more
than the answer, return a `TargetResult`:

```python
from plumbeval import TargetResult, evaluate
from plumbeval.metrics import contains, recall_at_k


def rag_app(question):
    documents = [{"id": "d7", "text": "The bridge opened in 1932."}]  # your retriever
    return TargetResult(
        output="In 1932.",
        context=[d["text"] for d in documents],
        retrieved_ids=[d["id"] for d in documents],
    )


run = evaluate(
    [{"input": "When did the bridge open?", "expected": "1932", "relevant_ids": ["d7"]}],
    [contains, recall_at_k(k=3, threshold=1.0)],
    target=rag_app,
)
assert run.passed
```

Targets and evaluators can be `async`. Inside a running event loop, use `await aevaluate(...)`.

Cases run in `max_workers` threads, 8 by default. There is no time limit per case, because Python
cannot stop a running thread. Set timeouts on the client your target uses.

## Scores

`evaluator.evaluate(case)` returns a `Score`:

- `status` is `ok`, `error` or `skipped`. `value` is `None` unless it is `ok`.
- `direction` says whether higher or lower is better.
- `passed` is set if the evaluator has a `threshold`. Reaching the threshold exactly is a pass.
- `reason`, `label` and `metadata` explain the value.

Any built-in metric takes `threshold`, `name` and `direction` along with its own options:
`token_f1(threshold=0.8, name="strict_f1")`.

## Gates

```python
from plumbeval import Gate

gates = [
    Gate("contains", min_pass_rate=0.95),
    Gate("faithfulness", min_mean=0.9, max_error_rate=0.02),
    Gate("word_error_rate", max_mean=0.1),
]
```

With gates, `run.passed` depends on them alone. Without any, the run passes only if no score failed
and nothing errored.

Two limits deserve thought. `max_error_rate` is 0 by default, so one judge outage fails the run;
raise it a little for large runs. The limit also bounds the damage: for scores between 0 and 1, leaving
out a share *e* of the cases moves the mean by at most *e*. Alternatively, `errors_fail=True` drops the
limit and counts every error as a failed case in `min_pass_rate`, which holds up better when a few
errors are normal. `max_skip_rate` is off by default, because in a mixed dataset some
evaluators rightly skip many cases.

## Comparing runs

```python
from plumbeval import EvalRun, compare

for change in compare(EvalRun.load("main.json"), EvalRun.load("branch.json")):
    print(change.evaluator, change.delta, change.verdict, change.newly_failing)
```

Cases are paired by `id`, which cancels out the fact that some questions are harder than others.
The verdict is `regressed` or `improved` when the 95% interval of the differences excludes zero.
`no clear change` does not mean "no change": with few cases, a real drop can go undetected.
If you compare many evaluators at once, expect about one false alarm in twenty.

Set explicit ids if you might reword questions. A derived id changes with the text, and the case
would no longer be paired.

## In pytest

```python
from plumbeval import assert_passes
from plumbeval.metrics import contains, no_pii


def test_refund_answer():
    answer = "Refunds take five days."  # call your application
    assert_passes({"output": answer, "expected": "five days"}, contains, no_pii)
```

Errors and skips fail the test as well.

## Tracing

With `opentelemetry-api` installed, each evaluation opens a span under whatever span is current. It
carries the evaluator name, score, label and token counts, using the OpenTelemetry GenAI attribute
names where they exist. Those conventions are still marked as in development and may change.

The library does not configure an exporter; your application does that, as it would for any other
instrumentation. Inputs, outputs and reasons are not recorded.

## Sharing evaluators

Expose an evaluator from your own package and it can be used by name in config files:

```toml
[project.entry-points."plumbeval.evaluators"]
cites_source = "my_package.evals:cites_source"
```
