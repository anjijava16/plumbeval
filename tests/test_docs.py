"""The code in the docs has to run."""

import doctest
import importlib
import re
import runpy
import shutil
from pathlib import Path

import pytest

from plumbeval import metrics, registry
from plumbeval.cli import main

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCKS = [
    pytest.param(match.group(1), id=f"{page.name}-{number}")
    for page in PAGES
    for number, match in enumerate(
        re.finditer(r"```python\n(.*?)```", page.read_text("utf-8"), re.S)
    )
]


@pytest.mark.parametrize("code", BLOCKS)
def test_code_blocks(code, tmp_path, monkeypatch):
    compile(code, "docs", "exec")
    if "EvalRun.load" in code or "faithfulness(" in code:
        return  # needs files or a live model
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    pytest.importorskip("openai")
    pytest.importorskip("anthropic")
    namespace = {}
    exec(code, namespace)
    for name, value in namespace.items():
        if name.startswith("test_"):
            value()


def test_readme_and_index_are_the_same_text():
    def text(name):
        return re.sub(r"\]\([^)]*\)", "]", (ROOT / name).read_text("utf-8"))

    assert text("README.md") == text("docs/index.md")


def test_every_evaluator_is_documented():
    readme, page = (
        (ROOT / "README.md").read_text("utf-8"),
        (ROOT / "docs/metrics.md").read_text("utf-8"),
    )
    page = page.replace("`rouge_*`", "")
    for name in metrics.__all__:
        assert f"`{name}`" in readme, name
        assert re.search(rf"`{name}[`(]", page), name
    assert set(registry.JUDGES) - {"judge"} <= set(re.findall(r"`(\w+)`", readme))


@pytest.mark.parametrize("name", ["rag.py", "agent.py"])
def test_examples(name, capsys):
    runpy.run_path(str(ROOT / "examples" / name))
    assert "evaluator" in capsys.readouterr().out


def test_support_bot_example(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "examples/support_bot", tmp_path / "bot")
    monkeypatch.chdir(tmp_path / "bot")
    monkeypatch.syspath_prepend(str(tmp_path / "bot"))
    assert main(["run", "evals.yaml"]) == 0


def test_docstring_example():
    result = doctest.testmod(importlib.import_module("plumbeval.evaluator"))
    assert result.attempted
    assert not result.failed
