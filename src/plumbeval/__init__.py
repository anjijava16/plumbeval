"""Evaluate LLM applications: metrics, model judges and CI gates."""

from plumbeval._version import __version__
from plumbeval.cache import VerdictCache
from plumbeval.cascade import Cascade, Layer
from plumbeval.compare import Comparison, compare
from plumbeval.datasets import load_cases
from plumbeval.errors import ConfigError, DatasetError, JudgeError, PlumbEvalError
from plumbeval.evaluator import Evaluator, evaluator
from plumbeval.judges import Judge
from plumbeval.models import AnthropicModel, Completion, LiteLLMModel, Model, OpenAIModel
from plumbeval.runner import (
    CaseResult,
    EvalRun,
    Gate,
    GateResult,
    Summary,
    TargetResult,
    aevaluate,
    evaluate,
)
from plumbeval.stats import agreement
from plumbeval.testing import assert_passes
from plumbeval.types import Case, Score, ToolCall, Usage

__all__ = [
    "AnthropicModel",
    "Cascade",
    "Case",
    "CaseResult",
    "Comparison",
    "Completion",
    "ConfigError",
    "PlumbEvalError",
    "DatasetError",
    "EvalRun",
    "Evaluator",
    "Gate",
    "GateResult",
    "Judge",
    "JudgeError",
    "Layer",
    "LiteLLMModel",
    "Model",
    "OpenAIModel",
    "Score",
    "Summary",
    "TargetResult",
    "ToolCall",
    "Usage",
    "VerdictCache",
    "__version__",
    "aevaluate",
    "agreement",
    "assert_passes",
    "compare",
    "evaluate",
    "evaluator",
    "load_cases",
]
