"""Render runs and comparisons for terminals, pull requests and CI."""

from __future__ import annotations

import re
from collections.abc import Sequence
from xml.etree import ElementTree

from plumbeval.compare import Comparison
from plumbeval.runner import EvalRun, Summary
from plumbeval.types import Score

_XML_ILLEGAL = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _interval(value: tuple[float, float] | None) -> str:
    return "-" if value is None else f"{value[0]:.3f} to {value[1]:.3f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    lines = [header, ["-" * width for width in widths], *rows]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in lines
    )


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *([_cell(c) for c in row] for row in rows)]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _cell(text: str, limit: int = 300) -> str:
    """Make model-written text safe inside a Markdown table."""
    text = " ".join(text.split())
    text = text if len(text) <= limit else f"{text[:limit]}..."
    for char, entity in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ("@", "&#64;")):
        text = text.replace(char, entity)
    return re.sub(r"([\\`*_\[\]|~])", r"\\\1", text)


_SUMMARY_HEADER = ("evaluator", "mean", "95% interval", "passed", "scored", "errors", "skipped")


def _summary_row(summary: Summary) -> list[str]:
    return [
        summary.evaluator + (" (lower is better)" if summary.direction == "lower" else ""),
        _number(summary.mean),
        _interval(summary.mean_interval),
        _percent(summary.pass_rate),
        str(summary.scored),
        str(summary.errors),
        str(summary.skipped),
    ]


def _problems(run: EvalRun) -> list[tuple[str, Score]]:
    return [
        (result.case.id, score)
        for result in run.results
        for score in result.scores
        if score.status == "error" or score.passed is False
    ]


def _outcome(score: Score) -> str:
    return "error" if score.value is None else f"{score.value:.3f}"


def to_text(run: EvalRun, *, max_problems: int = 20) -> str:
    """A plain-text report for the terminal."""
    parts = [_table(_SUMMARY_HEADER, [_summary_row(s) for s in run.summaries.values()])]
    problems = _problems(run)
    if problems and max_problems:
        rows = []
        for case_id, score in problems[:max_problems]:
            reason = " ".join((score.reason or "").split())
            rows.append([case_id, score.name, _outcome(score), reason[:100]])
        parts.append(_table(("case", "evaluator", "score", "reason"), rows))
        if len(problems) > max_problems:
            parts.append(f"... and {len(problems) - max_problems} more")
    usage = run.usage
    if usage.calls:
        parts.append(
            f"judge calls: {usage.calls}, tokens: {usage.input_tokens} in, "
            f"{usage.output_tokens} out"
        )
    for gate in run.gate_results:
        if not gate.passed:
            parts.append(f"{gate.evaluator}: {'; '.join(gate.failures)}")
    count = len(run.results)
    parts.append(
        f"{'PASSED' if run.passed else 'FAILED'}  "
        f"{count} case{'' if count == 1 else 's'} in {run.duration_s:.1f}s"
    )
    return "\n\n".join(parts)


def to_markdown(run: EvalRun, *, max_problems: int = 20) -> str:
    """A report for pull requests or ``$GITHUB_STEP_SUMMARY``."""
    parts = [
        f"## {_cell(run.name)}: {'passed' if run.passed else 'failed'}",
        _markdown_table(_SUMMARY_HEADER, [_summary_row(s) for s in run.summaries.values()]),
    ]
    failed = [gate for gate in run.gate_results if not gate.passed]
    if failed:
        lines = [f"- {_cell(gate.evaluator)}: {_cell('; '.join(gate.failures))}" for gate in failed]
        parts.append("### Failed requirements\n\n" + "\n".join(lines))
    problems = _problems(run)
    if problems and max_problems:
        rows = [
            [case_id, score.name, _outcome(score), score.reason or ""]
            for case_id, score in problems[:max_problems]
        ]
        table = _markdown_table(("case", "evaluator", "score", "reason"), rows)
        more = len(problems) - max_problems
        suffix = f"\n\n{more} more not shown." if more > 0 else ""
        parts.append(f"### Failing cases\n\n{table}{suffix}")
    return "\n\n".join(parts) + "\n"


def to_junit(run: EvalRun) -> str:
    """JUnit XML, which most CI systems can display."""
    scores = [(r.case.id, s) for r in run.results for s in r.scores]
    attributes = {
        "name": _xml(run.name),
        "time": f"{run.duration_s:.3f}",
        "tests": str(len(scores)),
        "failures": str(sum(s.passed is False for _, s in scores)),
        "errors": str(sum(s.status == "error" for _, s in scores)),
        "skipped": str(sum(s.status == "skipped" for _, s in scores)),
    }
    root = ElementTree.Element("testsuites")
    suite = ElementTree.SubElement(root, "testsuite", attributes)
    for case_id, score in scores:
        test = ElementTree.SubElement(
            suite,
            "testcase",
            classname=_xml(score.name),
            name=_xml(case_id),
            time=f"{(score.duration_ms or 0) / 1000:.3f}",
        )
        reason = _xml(score.reason or "")
        if score.status == "error":
            ElementTree.SubElement(test, "error", message=reason)
        elif score.status == "skipped":
            ElementTree.SubElement(test, "skipped", message=reason)
        elif score.passed is False:
            message = f"score {score.value:.3f}, threshold {score.threshold:g}"
            ElementTree.SubElement(test, "failure", message=message).text = reason
    ElementTree.indent(root)
    return ElementTree.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def _xml(text: str) -> str:
    return _XML_ILLEGAL.sub("\ufffd", text)


def comparison_to_text(comparisons: Sequence[Comparison]) -> str:
    """A plain-text report of :func:`plumbeval.compare`."""
    rows = [
        [
            item.evaluator,
            _number(item.baseline_mean),
            _number(item.candidate_mean),
            f"{item.delta:+.3f}",
            _interval(item.interval),
            str(item.pairs),
            item.verdict,
        ]
        for item in comparisons
    ]
    header = ("evaluator", "baseline", "candidate", "change", "95% interval", "cases", "verdict")
    parts = [_table(header, rows)]
    for item in comparisons:
        for title, ids in (
            ("newly failing", item.newly_failing),
            ("no longer scored", item.lost),
            ("newly passing", item.newly_passing),
        ):
            if ids:
                more = f" and {len(ids) - 10} more" if len(ids) > 10 else ""
                parts.append(f"{item.evaluator}, {title}: {', '.join(ids[:10])}{more}")
    return "\n\n".join(parts)
