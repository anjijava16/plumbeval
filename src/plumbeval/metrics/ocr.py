"""Metrics for OCR and document extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from plumbeval.evaluator import evaluator
from plumbeval.metrics._text import as_text, edit_distance, f1
from plumbeval.types import Score


def _error_rate(output: Sequence[str], expected: Sequence[str]) -> Score:
    if not expected:
        raise ValueError("expected is empty, so an error rate is undefined")
    edits = edit_distance(output, expected)
    return Score(edits / len(expected), metadata={"edits": edits, "length": len(expected)})


@evaluator(direction="lower")
def character_error_rate(output: Any, expected: Any) -> Score:
    """Character edits divided by the length of the expected text.

    0 is perfect. It can exceed 1 when the output is much longer than expected.
    """
    return _error_rate(as_text(output), as_text(expected))


@evaluator(direction="lower")
def word_error_rate(output: Any, expected: Any) -> Score:
    """Word edits divided by the number of expected words. 0 is perfect."""
    return _error_rate(as_text(output).split(), as_text(expected).split())


@evaluator
def field_f1(fields: list[str], expected_fields: list[str], *, ignore_case: bool = True) -> Score:
    """F1 over the names of the form fields that were detected."""
    left, right = set(fields), set(expected_fields)
    if ignore_case:
        left, right = {name.lower() for name in left}, {name.lower() for name in right}
    precision, recall, value = f1(len(left & right), len(left), len(right))
    return Score(
        value,
        metadata={
            "precision": precision,
            "recall": recall,
            "missing": sorted(right - left),
            "extra": sorted(left - right),
        },
    )


def _box(value: Mapping[str, float]) -> tuple[float, float, float, float]:
    lowered = {key.lower(): float(number) for key, number in value.items()}
    try:
        left, top, width, height = (lowered[k] for k in ("left", "top", "width", "height"))
    except KeyError as exc:
        raise ValueError(f"bounding box has no {exc.args[0]!r}") from exc
    if width < 0 or height < 0:
        raise ValueError("bounding box has a negative size")
    return left, top, width, height


@evaluator
def bounding_box_iou(bbox: Mapping[str, float], expected_bbox: Mapping[str, float]) -> float:
    """Intersection over union of two boxes given as left, top, width and height.

    AWS Textract's capitalised keys (``Left``, ``Top``...) work as they are.
    """
    ax, ay, aw, ah = _box(bbox)
    bx, by, bw, bh = _box(expected_bbox)
    overlap_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = overlap_w * overlap_h
    union = aw * ah + bw * bh - intersection
    if union <= 0:
        raise ValueError("both bounding boxes have no area")
    return min(intersection / union, 1.0)
