"""String helpers shared by the text metrics. Standard library only."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from functools import lru_cache
from typing import Any

# Japanese and Chinese are written without spaces, so each character is its own token.
_CJK = re.compile(r"([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])")
_ASCII_WORD = re.compile(r"[a-z0-9]+")


def as_text(value: Any) -> str:
    """Datasets hold numbers and objects as well as strings; compare them all as text."""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def references(expected: Any) -> list[str]:
    """``expected`` may be one answer or a list of acceptable answers."""
    if isinstance(expected, (list, tuple)):
        if not expected:
            raise ValueError("expected is an empty list")
        return [as_text(item) for item in expected]
    return [as_text(expected)]


def best(fn: Callable[[str, str], float], output: Any, expected: Any) -> float:
    """Highest score of ``output`` against any acceptable answer."""
    text = as_text(output)
    return max(fn(text, ref) for ref in references(expected))


@lru_cache(maxsize=4096)
def _separates(char: str) -> bool:
    # Punctuation, symbols, separators and control characters. Combining marks are
    # deliberately kept: dropping them would cut Hindi or Telugu words in pieces.
    return unicodedata.category(char)[0] in "PSZC"


def tokenize(text: str) -> list[str]:
    """Lowercase, drop punctuation and split into words."""
    if text.isascii():
        return _ASCII_WORD.findall(text.lower())
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if _separates(char) else char for char in text)
    return _CJK.sub(r" \1 ", text).split()


def ngrams(tokens: Sequence[Hashable], n: int) -> Counter[tuple[Hashable, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def f1(overlap: float, predicted: float, actual: float) -> tuple[float, float, float]:
    """Precision, recall and F1. Two empty sides agree perfectly."""
    if predicted == 0 and actual == 0:
        return 1.0, 1.0, 1.0
    if overlap == 0:
        return 0.0, 0.0, 0.0
    precision, recall = overlap / predicted, overlap / actual
    return precision, recall, 2 * precision * recall / (precision + recall)


def edit_distance(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Levenshtein distance between two strings or two lists of tokens.

    Myers' bit-vector algorithm (1999, in Hyyro's formulation). Python integers act as
    the bit vectors, which keeps page-length texts fast without a C extension.
    """
    if not a or not b:
        return len(a) or len(b)
    positions: dict[Hashable, int] = {}
    for i, item in enumerate(a):
        positions[item] = positions.get(item, 0) | (1 << i)
    mask = (1 << len(a)) - 1
    last = 1 << (len(a) - 1)
    plus, minus, distance = mask, 0, len(a)
    for item in b:
        eq = positions.get(item, 0)
        vertical = eq | minus
        horizontal = (((eq & plus) + plus) ^ plus) | eq
        h_plus = minus | ~(horizontal | plus)
        h_minus = plus & horizontal
        if h_plus & last:
            distance += 1
        if h_minus & last:
            distance -= 1
        h_plus = (h_plus << 1) | 1
        h_minus <<= 1
        plus = (h_minus | ~(vertical | h_plus)) & mask
        minus = h_plus & vertical & mask
    return distance


def lcs_length(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Length of the longest common subsequence, also bit-parallel."""
    if not a or not b:
        return 0
    positions: dict[Hashable, int] = {}
    for i, item in enumerate(a):
        positions[item] = positions.get(item, 0) | (1 << i)
    mask = (1 << len(a)) - 1
    state = mask
    for item in b:
        matched = state & positions.get(item, 0)
        state = ((state + matched) | (state - matched)) & mask
    return len(a) - bin(state).count("1")
