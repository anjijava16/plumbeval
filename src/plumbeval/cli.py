"""The ``plumbeval`` command.

Exit codes: 0 passed, 1 the evaluation failed, 2 the command could not run.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from importlib.metadata import entry_points
from pathlib import Path

from plumbeval import reports
from plumbeval._version import __version__
from plumbeval.compare import compare
from plumbeval.config import load_config
from plumbeval.errors import PlumbEvalError
from plumbeval.registry import ENTRY_POINT_GROUP, JUDGES, METRICS
from plumbeval.runner import CaseResult, EvalRun, evaluate

_CONFIG = """\
# Run with: plumbeval run evals.yaml
name: example
dataset: cases.jsonl

# The system under test, as module:function. It receives each case's input.
# Leave it out when the dataset already contains outputs.
# target: my_app:answer

# Judges need a model and an API key in the environment.
# model: openai/gpt-4o-mini
# cache: true

evaluators:
  - normalized_match
  - token_f1: {threshold: 0.6}
  # - correctness

gates:
  - evaluator: token_f1
    min_mean: 0.7

reports:
  json: results/run.json
  # junit: results/junit.xml
  # markdown: results/summary.md
"""

_CASES = """\
{"id": "capital-fr", "input": "What is the capital of France?", "output": "Paris.", \
"expected": "Paris"}
{"id": "capital-jp", "input": "What is the capital of Japan?", \
"output": "The capital is Tokyo", "expected": ["Tokyo", "The capital is Tokyo"]}
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="plumbeval", description="Evaluate LLM applications.")
    parser.add_argument("--version", action="version", version=f"plumbeval {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the evaluation described by a config file")
    run.add_argument("config", type=Path)
    run.add_argument("--baseline", type=Path, help="also compare with this earlier run (JSON)")
    run.add_argument("--no-content", action="store_true", help="leave case text out of the JSON")
    run.add_argument("--quiet", action="store_true", help="no progress and no report")
    run.set_defaults(handler=_run)

    diff = commands.add_parser("compare", help="compare two runs saved as JSON")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument(
        "--strict", action="store_true", help="also fail if any single case went from pass to fail"
    )
    diff.set_defaults(handler=_compare)

    commands.add_parser("list", help="list the available evaluators").set_defaults(handler=_list)

    init = commands.add_parser("init", help="write an example config and dataset")
    init.add_argument("directory", type=Path, nargs="?", default=Path())
    init.set_defaults(handler=_init)

    args = parser.parse_args(argv)
    # Lets a config refer to modules in the project it is run from.
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        code: int = args.handler(args)
    except PlumbEvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    return code


def _run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    baseline = EvalRun.load(args.baseline) if args.baseline else None
    progress = None
    if not args.quiet and sys.stderr.isatty():
        progress = _Progress(len(config.cases))
    run = evaluate(
        config.cases,
        config.evaluators,
        target=config.target,
        gates=config.gates,
        max_workers=config.max_workers,
        name=config.name,
        on_result=progress,
    )
    for kind, path in config.reports.items():
        if kind == "json":
            run.save(path, include_content=not args.no_content)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            render = reports.to_markdown if kind == "markdown" else reports.to_junit
            path.write_text(render(run), encoding="utf-8")
    if not args.quiet:
        print(reports.to_text(run))
    passed = run.passed
    if baseline is not None:
        comparisons = compare(baseline, run)
        if not args.quiet:
            print("\n" + reports.comparison_to_text(comparisons))
        passed = passed and not any(item.verdict == "regressed" for item in comparisons)
    return 0 if passed else 1


class _Progress:
    def __init__(self, total: int) -> None:
        self.done, self.total = 0, total

    def __call__(self, _: CaseResult) -> None:
        self.done += 1
        end = "\n" if self.done == self.total else ""
        print(f"\r{self.done}/{self.total} cases", end=end, file=sys.stderr, flush=True)


def _compare(args: argparse.Namespace) -> int:
    comparisons = compare(EvalRun.load(args.baseline), EvalRun.load(args.candidate))
    print(reports.comparison_to_text(comparisons))
    failed = any(
        item.verdict == "regressed" or (args.strict and (item.newly_failing or item.lost))
        for item in comparisons
    )
    return 1 if failed else 0


def _list(_: argparse.Namespace) -> int:
    def show(title: str, items: dict[str, str]) -> None:
        print(title)
        for name, doc in sorted(items.items()):
            print(f"  {name:<24}{doc}")

    show("Metrics (no model needed)", {k: _first_line(v.__doc__) for k, v in METRICS.items()})
    print()
    show("Judges (need a model)", {k: _first_line(v.__doc__) for k, v in JUDGES.items()})
    plugins = {plugin.name: plugin.value for plugin in entry_points(group=ENTRY_POINT_GROUP)}
    if plugins:
        print()
        show("Plugins", plugins)
    return 0


def _first_line(doc: str | None) -> str:
    return (doc or "").strip().split("\n", 1)[0]


def _init(args: argparse.Namespace) -> int:
    files = {
        args.directory / "evals.yaml": _CONFIG,
        args.directory / "cases.jsonl": _CASES,
    }
    existing = [str(path) for path in files if path.exists()]
    if existing:
        print(f"error: already exists: {', '.join(existing)}", file=sys.stderr)
        return 2
    args.directory.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
