"""Metrics that compare output text with an expected answer.

``expected`` can be a list of acceptable answers; the best match counts.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from plumbeval.evaluator import evaluator
from plumbeval.metrics._text import (
    as_text,
    best,
    edit_distance,
    f1,
    lcs_length,
    ngrams,
    references,
    tokenize,
)
from plumbeval.types import Score


@evaluator(threshold=1.0)
def exact_match(output: Any, expected: Any) -> bool:
    """1 if the output equals the expected answer, character for character."""
    return as_text(output) in references(expected)


@evaluator(threshold=1.0)
def normalized_match(output: Any, expected: Any) -> bool:
    """1 if both texts are equal once case, punctuation and spacing are ignored.

    Punctuation includes decimal points and minus signs, so do not use this for
    numbers: "-5" and "5" match. Use ``numeric_match``.
    """
    tokens = tokenize(as_text(output))
    return any(tokens == tokenize(ref) for ref in references(expected))


_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _parse_number(text: str) -> float | None:
    text = text.strip().strip("$€£¥₹% ")
    if not text or not _NUMBER.fullmatch(text):
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


@evaluator(threshold=1.0)
def numeric_match(
    output: Any, expected: Any, *, rel_tol: float = 1e-9, abs_tol: float = 0.0
) -> Score:
    """1 if both sides are the same number, within a tolerance.

    Accepts thousands separators and a currency or percent sign. The output must be
    only the number: this metric does not hunt for one inside a sentence.
    """
    value = _parse_number(as_text(output))
    if value is None:
        return Score(0.0, reason="output is not a number")
    wanted = [_parse_number(ref) for ref in references(expected)]
    if None in wanted:
        raise ValueError("expected is not a number")
    match = any(
        math.isclose(value, w, rel_tol=rel_tol, abs_tol=abs_tol) for w in wanted if w is not None
    )
    return Score(float(match), reason=None if match else f"got {value:g}")


@evaluator(threshold=1.0)
def contains(output: Any, expected: Any, *, ignore_case: bool = True) -> bool:
    """1 if the expected text appears inside the output."""
    text, refs = as_text(output), references(expected)
    if any(not ref for ref in refs):
        raise ValueError("expected is empty, and every text contains the empty string")
    if ignore_case:
        text, refs = text.lower(), [ref.lower() for ref in refs]
    return any(ref in text for ref in refs)


@evaluator(threshold=1.0)
def regex_match(output: Any, *, pattern: str, ignore_case: bool = False) -> bool:
    """1 if ``pattern`` is found anywhere in the output. Anchor it to match the whole text."""
    return re.search(pattern, as_text(output), re.IGNORECASE if ignore_case else 0) is not None


@evaluator(threshold=1.0)
def keyword_coverage(output: Any, *, keywords: Sequence[str]) -> Score:
    """Share of ``keywords`` that appear in the output as whole words or phrases."""
    if isinstance(keywords, str) or not keywords:
        raise ValueError("keywords must be a non-empty list")
    haystack = f" {' '.join(tokenize(as_text(output)))} "
    missing = [k for k in keywords if f" {' '.join(tokenize(k))} " not in haystack]
    return Score(
        1 - len(missing) / len(keywords),
        reason=f"missing: {', '.join(missing)}" if missing else None,
    )


@evaluator(threshold=1.0)
def word_count(output: Any, *, min_words: int = 1, max_words: int | None = None) -> Score:
    """1 if the output's length in words is within the limits."""
    count = len(tokenize(as_text(output)))
    ok = count >= min_words and (max_words is None or count <= max_words)
    return Score(float(ok), reason=f"{count} words")


@evaluator
def edit_similarity(output: Any, expected: Any) -> float:
    """1 minus the edit distance divided by the length of the longer text."""

    def similarity(a: str, b: str) -> float:
        longest = max(len(a), len(b))
        return 1 - edit_distance(a, b) / longest if longest else 1.0

    return best(similarity, output, expected)


@evaluator
def jaro_winkler(output: Any, expected: Any, *, prefix_weight: float = 0.1) -> float:
    """Jaro-Winkler similarity. Made for short strings such as names."""
    if not 0 <= prefix_weight <= 0.25:
        raise ValueError("prefix_weight must be between 0 and 0.25")

    def similarity(a: str, b: str) -> float:
        jaro = _jaro(a, b)
        prefix = 0
        for x, y in zip(a[:4], b[:4], strict=False):
            if x != y:
                break
            prefix += 1
        # Winkler only rewards a shared prefix once the strings are already similar.
        return jaro + prefix * prefix_weight * (1 - jaro) if jaro > 0.7 else jaro

    return best(similarity, output, expected)


def _jaro(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    taken = [False] * len(b)
    matched_a = []
    for i, char in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not taken[j] and b[j] == char:
                taken[j] = True
                matched_a.append(char)
                break
    if not matched_a:
        return 0.0
    matched_b = [char for char, used in zip(b, taken, strict=True) if used]
    swaps = sum(x != y for x, y in zip(matched_a, matched_b, strict=True)) // 2
    m = len(matched_a)
    return (m / len(a) + m / len(b) + (m - swaps) / m) / 3


@evaluator
def token_f1(output: Any, expected: Any) -> float:
    """F1 over shared words, counting repeats. The usual score for short answers."""

    def score(a: str, b: str) -> float:
        left, right = Counter(tokenize(a)), Counter(tokenize(b))
        return f1((left & right).total(), left.total(), right.total())[2]

    return best(score, output, expected)


@evaluator
def jaccard(output: Any, expected: Any) -> float:
    """Shared distinct words divided by all distinct words."""

    def score(a: str, b: str) -> float:
        left, right = set(tokenize(a)), set(tokenize(b))
        return len(left & right) / len(left | right) if left or right else 1.0

    return best(score, output, expected)


@evaluator
def cosine_similarity(output: Any, expected: Any) -> float:
    """Cosine between word-count vectors.

    Not TF-IDF. Inverse document frequency needs a corpus: computed from only the two
    texts being compared, it gives every shared word a weight of zero.
    """

    def score(a: str, b: str) -> float:
        left, right = Counter(tokenize(a)), Counter(tokenize(b))
        if not left or not right:
            return float(left == right)
        dot = sum(count * right[word] for word, count in left.items())
        norm = math.sqrt(sum(c * c for c in left.values()) * sum(c * c for c in right.values()))
        return min(dot / norm, 1.0)

    return best(score, output, expected)


@evaluator
def bleu(output: Any, expected: Any, *, max_n: int = 4) -> float:
    """Sentence BLEU with exponential smoothing, between 0 and 1.

    Same arithmetic as sacreBLEU's ``sentence_bleu``: n-gram orders longer than the
    output are left out, so a correct one-word answer scores 1 rather than 0.
    """
    if max_n < 1:
        raise ValueError("max_n must be at least 1")

    def score(candidate: str, reference: str) -> float:
        cand, ref = tokenize(candidate), tokenize(reference)
        if not cand or not ref:
            return float(cand == ref)
        logs, smoothing = [], 1.0
        for n in range(1, min(max_n, len(cand)) + 1):
            left = ngrams(cand, n)
            matched, total = (left & ngrams(ref, n)).total(), left.total()
            if n == 1 and matched == 0:
                return 0.0
            if matched == 0:
                smoothing *= 2
                logs.append(math.log(1 / (smoothing * total)))
            else:
                logs.append(math.log(matched / total))
        brevity = min(0.0, 1 - len(ref) / len(cand))
        return min(math.exp(brevity + sum(logs) / len(logs)), 1.0)

    return best(score, output, expected)


@evaluator
def rouge_n(output: Any, expected: Any, *, n: int = 1) -> float:
    """ROUGE-N F1: overlap of n-grams."""
    if n < 1:
        raise ValueError("n must be at least 1")

    def score(a: str, b: str) -> float:
        left, right = ngrams(tokenize(a), n), ngrams(tokenize(b), n)
        if not left and not right:  # both shorter than n words
            return float(tokenize(a) == tokenize(b))
        return f1((left & right).total(), left.total(), right.total())[2]

    return best(score, output, expected)


@evaluator
def rouge_l(output: Any, expected: Any) -> float:
    """ROUGE-L F1: longest common subsequence of words."""

    def score(a: str, b: str) -> float:
        left, right = tokenize(a), tokenize(b)
        return f1(lcs_length(left, right), len(left), len(right))[2]

    return best(score, output, expected)
