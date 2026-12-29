# PlumbEval

Evaluate LLM applications, RAG pipelines and agents from Python or the command line, and fail
the build when quality drops.

```bash
pip install plumbeval
```

The core needs only PyYAML. Model judges and other extras are optional:

```bash
pip install "plumbeval[openai]"      # or [anthropic], [litellm], [schema], [otel]
```

## Quick start

```python
from plumbeval import Gate, evaluate, reports
from plumbeval.metrics import normalized_match, token_f1


def my_app(question):
    return "Paris"  # call your application here


cases = [
    {"input": "What is the capital of France?", "expected": "Paris"},
    {"input": "What is the capital of Japan?", "expected": ["Tokyo", "Tokyo, Japan"]},
]

run = evaluate(
    cases,
    [normalized_match, token_f1(threshold=0.7)],
    target=my_app,
    gates=[Gate("token_f1", min_mean=0.8)],
)
print(reports.to_text(run))
```

Every case runs with every evaluator, in parallel. `run.passed` tells you whether the gates were
met, and `run.save("run.json")` keeps the result for later comparison.

The same thing from a terminal:

```bash
plumbeval init                 # writes evals.yaml and cases.jsonl
plumbeval run evals.yaml       # exit code 0 = passed, 1 = failed, 2 = could not run
plumbeval list                 # all metrics and judges
```

## What it measures

| Area | Evaluators |
|---|---|
| Text | `exact_match`, `normalized_match`, `numeric_match`, `contains`, `regex_match`, `keyword_coverage`, `word_count`, `token_f1`, `jaccard`, `cosine_similarity`, `edit_similarity`, `jaro_winkler`, `bleu`, `rouge_n`, `rouge_l` |
| JSON | `json_valid`, `json_schema`, `json_fields` |
| Retrieval | `precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `reciprocal_rank`, `ndcg_at_k` |
| Agents | `tool_calls_match`, `tool_selection_f1`, `trajectory_similarity`, `tools_allowed`, `repeated_tool_calls`, `tool_call_count` |
| OCR | `character_error_rate`, `word_error_rate`, `field_f1`, `bounding_box_iou` |
| Other | `no_pii`, `latency` |
| Judges | `correctness`, `faithfulness`, `hallucination`, `answer_relevance`, `context_relevance`, `coherence`, `toxicity`, `task_completion`, and `Judge` for your own |

## Judges

A judge is an evaluator that asks a model. It needs an API key in the environment.

```python
from plumbeval import OpenAIModel, VerdictCache
from plumbeval.judges import faithfulness

judge = faithfulness(OpenAIModel("gpt-4o-mini"), cache=VerdictCache())
score = judge.evaluate(
    {
        "input": "When was the bridge built?",
        "context": ["The bridge opened in 1932."],
        "output": "It opened in 1932 and cost 6 million pounds.",
    }
)
print(score.value, score.metadata["unsupported"])
```

To keep the bill down, a cascade settles easy cases with a cheap check and sends only the rest to
the model:

```python
from plumbeval import Cascade, Layer
from plumbeval.judges import correctness
from plumbeval.metrics import normalized_match

check = Cascade([Layer(normalized_match, accept=1.0)], final=correctness("openai/gpt-4o-mini"))
```

## Your own evaluator

```python
from plumbeval import evaluator


@evaluator(threshold=1.0)
def cites_source(output, context, *, marker="[1]"):
    return marker in output
```

Parameters are filled from the case by name. Keyword-only parameters are options, so
`cites_source(marker="(1)")` gives you a second version.

## How failures are treated

An evaluation tool that hides its own failures is worse than none, so:

- A judge that times out, refuses or returns nonsense produces an **error with no score**. It never
  becomes a 0.0, which would read as "not hallucinated".
- A case that lacks a field an evaluator needs is **skipped**, and skips are counted.
- Gates allow no errors unless you say otherwise, and an evaluator that scored nothing fails.
- `compare` only reports a regression when the confidence interval of the paired differences
  excludes zero, and gives no verdict on fewer than 10 cases.

## Documentation

- [Guide](https://github.com/anjijava16/plumbeval/blob/HEAD/docs/guide.md): cases, evaluators, gates, comparing runs, pytest, tracing
- [Judges](https://github.com/anjijava16/plumbeval/blob/HEAD/docs/judges.md): models, caching, cascades, checking a judge against people
- [Metrics](https://github.com/anjijava16/plumbeval/blob/HEAD/docs/metrics.md): what each metric computes, and when it misleads
- [Command line](https://github.com/anjijava16/plumbeval/blob/HEAD/docs/cli.md): config reference and CI setup
- [Moving from `custom.evals`](https://github.com/anjijava16/plumbeval/blob/HEAD/docs/migration.md)

## Contributing

See [CONTRIBUTING.md](https://github.com/anjijava16/plumbeval/blob/HEAD/CONTRIBUTING.md). Licensed under [MIT](https://github.com/anjijava16/plumbeval/blob/HEAD/LICENSE).
