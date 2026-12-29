import json
import random
import sys
from xml.etree import ElementTree

import pytest

from plumbeval import DatasetError, agreement, compare, evaluate, evaluator, reports
from plumbeval.cli import main
from plumbeval.metrics import exact_match, word_error_rate
from plumbeval.stats import mean_interval, proportion_interval


@evaluator(threshold=0.5)
def grade(output):
    return output


def run_of(values, **options):
    return evaluate([{"id": str(i), "output": v} for i, v in enumerate(values)], [grade], **options)


def test_intervals():
    assert mean_interval([0.0, 1.0]) is None
    values = random.Random(1).choices(range(100), k=200)
    low, high = mean_interval(values)
    assert low < sum(values) / 200 < high
    assert mean_interval(values) == (low, high)
    big_low, big_high = mean_interval(values * 10)
    assert low < big_low < big_high < high
    low, high = proportion_interval(10, 10)
    assert low == pytest.approx(0.722, abs=1e-3)
    assert high == 1
    assert proportion_interval(0, 0) is None


def test_agreement():
    result = agreement(["yes"] * 10, ["yes"] * 9 + ["no"])
    assert (result.accuracy, result.kappa) == (0.9, 0)
    assert result.confusion == {("yes", "yes"): 9, ("no", "yes"): 1}
    assert agreement(["a", "b"], ["a", "b"]).kappa == 1
    assert agreement(["a"], ["a"]).kappa is None
    with pytest.raises(ValueError, match="same length"):
        agreement(["a"], [])
    with pytest.raises(ValueError, match="no labels"):
        agreement([], [])


def test_compare_verdicts():
    base = run_of([0.8] * 20)
    assert compare(base, run_of([0.4] * 20))[0].verdict == "regressed"
    assert compare(base, run_of([0.9] * 20))[0].verdict == "improved"
    noisy = run_of([0.7, 0.9] * 10)
    assert compare(base, noisy)[0].verdict == "no clear change"
    (small,) = compare(run_of([0.8] * 3), run_of([0.8, 0.1, 0.8]))
    assert (small.verdict, small.newly_failing) == ("too few cases", ["1"])


def test_compare_respects_direction():
    def wer(output):
        cases = [{"id": str(i), "output": output, "expected": "a b"} for i in range(12)]
        return evaluate(cases, [word_error_rate])

    assert compare(wer("a b"), wer("x y"))[0].verdict == "regressed"
    assert compare(wer("x y"), wer("a b"))[0].verdict == "improved"


def test_compare_reports_cases_that_stopped_scoring():
    (item,) = compare(run_of([1.0, 1.0]), run_of([1.0, "broken"]))
    assert (item.pairs, item.lost) == (1, ["1"])
    assert "no longer scored: 1" in reports.comparison_to_text([item])


def test_compare_needs_something_in_common():
    other = evaluate([{"id": "z", "output": 1}], [grade])
    with pytest.raises(DatasetError, match="no scored case"):
        compare(run_of([1]), other)
    with pytest.raises(DatasetError, match="no evaluator"):
        compare(run_of([1]), evaluate([{"output": 1, "expected": 1}], [exact_match]))


def test_reports_survive_hostile_text():
    @evaluator(threshold=1.0)
    def nasty(output):
        from plumbeval import Score

        return Score(0.0, reason="a | b\n<script>alert(1)</script> @team \x00 [x](http://evil)")

    run = evaluate([{"id": "a", "output": 1}, {"id": "b"}], [nasty], name="<n>")
    markdown = reports.to_markdown(run)
    assert "<script>" not in markdown
    assert "@team" not in markdown
    assert r"\[x\](http" in markdown  # escaped, so it is not a link
    row = next(line for line in markdown.splitlines() if "alert" in line)
    assert row.replace("\\|", "").count("|") == 5
    suite = ElementTree.fromstring(reports.to_junit(run)).find("testsuite")
    assert (suite.get("tests"), suite.get("failures"), suite.get("skipped")) == ("2", "1", "1")
    assert "nothing" not in reports.to_text(run)


def test_text_report_limits_the_list():
    text = reports.to_text(run_of([0.0] * 30), max_problems=5)
    assert "and 25 more" in text
    assert "FAILED" in text
    assert "25 more not shown" in reports.to_markdown(run_of([0.0] * 30), max_problems=5)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "cases.jsonl").write_text(
        "\n".join(json.dumps({"id": i, "input": f"q{i}", "expected": f"q{i}"}) for i in range(12))
    )

    def write(**config):
        config = {"dataset": "cases.jsonl", "evaluators": ["exact_match"], **config}
        path = tmp_path / "evals.yaml"
        path.write_text(json.dumps(config))  # JSON is valid YAML
        return str(path)

    yield write
    for name in ("cli_app",):
        sys.modules.pop(name, None)


APP = """
from plumbeval import evaluator, Judge

def good(question): return question
def bad(question): return "no"

@evaluator(threshold=1.0)
def short(output, *, limit=5): return len(output) <= limit
def plain(output): return 1
"""


def test_cli_run_end_to_end(project, tmp_path, capsys):
    (tmp_path / "cli_app.py").write_text(APP)
    options = {
        "target": "cli_app:good",
        "evaluators": ["exact_match", {"cli_app:short": {"limit": 9}}],
        "gates": [{"evaluator": "exact_match", "min_mean": 1}],
    }
    report_paths = {"json": "out/a.json", "markdown": "out/a.md", "junit": "out/a.xml"}
    assert main(["run", project(reports=report_paths, **options)]) == 0
    assert "PASSED" in capsys.readouterr().out
    assert "exact" in (tmp_path / "out/a.md").read_text()
    ElementTree.parse(tmp_path / "out/a.xml")

    options["target"] = "cli_app:bad"
    config = project(reports={"json": "out/b.json"}, **options)
    assert main(["run", config, "--baseline", "out/a.json", "--no-content"]) == 1
    assert "regressed" in capsys.readouterr().out
    assert '"q1"' not in (tmp_path / "out/b.json").read_text()
    assert main(["compare", "out/a.json", "out/b.json"]) == 1
    assert main(["compare", "out/a.json", "out/a.json", "--strict"]) == 0


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"evaluators": ["nope"]}, "unknown evaluator 'nope'"),
        ({"evaluators": []}, "'evaluators' is required"),
        ({"evaluators": "exact_match"}, "must be a list"),
        ({"evaluators": [{"a": 1, "b": 2}]}, "cannot read evaluator"),
        ({"evaluators": [{"token_f1": {"treshold": 1}}]}, "no option 'treshold'"),
        ({"evaluators": ["correctness"]}, "needs a judge model"),
        ({"evaluators": ["correctness"], "model": "gpt"}, "provider/model"),
        ({"evaluators": ["correctness"], "model": {"name": "openai/m", "api_key": "k"}}, "api_key"),
        ({"evaluators": ["cli_app:plain"]}, "decorator"),
        ({"evaluators": ["cli_app:gone"]}, "has no 'gone'"),
        ({"evaluators": ["no_such_module:x"]}, "cannot import"),
        ({"gates": [{"evaluator": "exact_match", "minimum": 1}]}, "minimum"),
        ({"gates": [{"evaluator": "other"}]}, "not in the run"),
        ({"gates": {"a": 1}}, "list of mappings"),
        ({"evaluator": []}, "unknown config key"),
        ({"reports": {"pdf": "x"}}, "unknown reports key"),
        ({"fields": ["a"]}, "must be a mapping"),
        ({"dataset": "none.jsonl"}, "not found"),
        ({"target": "json"}, "package.module:name"),
        ({"target": "json:__name__"}, "not callable"),
        ({"max_workers": "many"}, "whole number"),
    ],
)
def test_cli_explains_bad_configs(project, tmp_path, capsys, config, message):
    (tmp_path / "cli_app.py").write_text(APP)
    assert main(["run", project(**config)]) == 2
    assert message in capsys.readouterr().err


def test_a_model_in_the_config_is_not_needed_without_judges(project, capsys):
    assert main(["run", project(model="nobody/m", cache=True)]) == 1  # no outputs, so it fails
    assert "nothing was scored" in capsys.readouterr().out


def test_cli_init_list_and_bad_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert main(["init", "demo"]) == 0
    assert main(["run", "demo/evals.yaml", "--quiet"]) == 0
    assert main(["init", "demo"]) == 2
    assert main(["list"]) == 0
    assert "faithfulness" in capsys.readouterr().out
    assert main(["run", "missing.yaml"]) == 2
    (tmp_path / "bad.yaml").write_text("a: [")
    assert main(["run", "bad.yaml"]) == 2
    (tmp_path / "list.yaml").write_text("- a")
    assert main(["run", "list.yaml"]) == 2


def test_plugins(monkeypatch):
    from plumbeval import registry

    class Plugin:
        name, value = "mine", "pkg:grade"

        def load(self):
            return grade

    monkeypatch.setattr(registry, "entry_points", lambda group: [Plugin()])
    assert registry.build("mine", {"threshold": 0.9}, {}).threshold == 0.9
