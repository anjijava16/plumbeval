"""Exceptions raised by plumbeval."""

from __future__ import annotations

from plumbeval.types import Usage


class PlumbEvalError(Exception):
    """Base class for every error this package raises on purpose."""


class ConfigError(PlumbEvalError):
    """A config file, evaluator name or option is wrong."""


class DatasetError(PlumbEvalError):
    """A dataset could not be read."""


class JudgeError(PlumbEvalError):
    """A judge model gave no usable verdict. ``usage`` holds what the attempt cost."""

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()
