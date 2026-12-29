# Command line

| Command | Does |
|---|---|
| `plumbeval init [DIR]` | Writes an example config and dataset |
| `plumbeval run CONFIG` | Runs an evaluation |
| `plumbeval run CONFIG --baseline RUN.json` | Also fails on a regression against an earlier run |
| `plumbeval compare OLD.json NEW.json` | Compares two saved runs. `--strict` fails if any case broke |
| `plumbeval list` | Lists evaluators, including installed plugins |

Exit codes: 0 passed, 1 the evaluation failed, 2 the command could not run.

`run --no-content` leaves inputs, outputs and reasons out of the JSON report. The Markdown and JUnit
reports still contain reasons, which may quote them.

## Config

```yaml
name: support-bot
dataset: cases.jsonl            # .jsonl, .json or .csv; paths are relative to this file
fields: {output: answer}        # case field: your column

target: my_app:answer           # optional; imported from the directory you run in
max_workers: 8

model:                          # for judges; or just  model: openai/gpt-4o-mini
  name: openai/gpt-4o-mini
  timeout: 30
cache: true                     # or a path

evaluators:
  - normalized_match
  - token_f1: {threshold: 0.7}
  - faithfulness
  - judge:
      name: tone
      instructions: Decide whether the reply is polite.
      choices: {polite: 1, rude: 0}
      threshold: 1
  - my_evals:cites_source       # your own, as module:name

gates:
  - {evaluator: token_f1, min_mean: 0.8}
  - {evaluator: faithfulness, min_mean: 0.9, max_error_rate: 0.02}

reports:
  json: results/run.json
  junit: results/junit.xml
  markdown: results/summary.md
```

API keys come from the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`). A config can import Python
code, so only run configs you trust.

## GitHub Actions

```yaml
- run: pip install "plumbeval[openai]"
- run: plumbeval run evals.yaml --baseline baseline.json
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
- run: cat results/summary.md >> "$GITHUB_STEP_SUMMARY"
  if: always()
```

Commit `baseline.json` and replace it when you accept a new level of quality. Workflows started from a
fork have no access to secrets, so judges cannot run there.
