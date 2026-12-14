"""Shared helpers for training and prediction.

This module only uses the standard library and NumPy, so it can be imported
(and tested) without TensorFlow installed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# Defaults used when training; the values a model was trained with are saved
# to model_meta.json next to the model so predict.py uses the same ones.
DEFAULT_VOCAB_SIZE = 10000
DEFAULT_MAX_LEN = 200
OOV_TOKEN = "<OOV>"

POSITIVE_LABEL = "__label__2"
NEGATIVE_LABEL = "__label__1"

_NON_WORD = re.compile(r"\W+")


def clean_text(text: str) -> str:
    """Lower-case the text and replace runs of non-word characters with a space."""
    return _NON_WORD.sub(" ", text.lower()).strip()


def parse_line(line: str) -> tuple[int, str] | None:
    """Parse one fastText-format line: '__label__1 Title: review text'.

    Returns (label, review) where label is 1 for positive and 0 for negative,
    or None for a blank line. Raises ValueError for any other label.
    """
    line = line.strip()
    if not line:
        return None
    label, _, review = line.partition(" ")
    if label == POSITIVE_LABEL:
        return 1, review.strip()
    if label == NEGATIVE_LABEL:
        return 0, review.strip()
    raise ValueError(f"unknown label {label!r}")


def load_data(path: str | PathLike[str]) -> tuple[list[str], list[int]]:
    """Read a fastText-format file and return (texts, labels).

    Texts are already cleaned with clean_text().
    """
    texts: list[str] = []
    labels: list[int] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            try:
                parsed = parse_line(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from None
            if parsed is None:
                continue
            label, review = parsed
            labels.append(label)
            texts.append(clean_text(review))
    if not texts:
        raise ValueError(f"{path}: no reviews found")
    return texts, labels


def label_for(probability: float, threshold: float = 0.5) -> str:
    """Name the class for a positive-class probability."""
    return "Positive" if probability >= threshold else "Negative"


def save_meta(path: str | PathLike[str], **meta: Any) -> None:
    Path(path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_meta(path: str | PathLike[str]) -> dict[str, Any]:
    """Return the saved training settings, or the defaults if there is no file."""
    meta_path = Path(path)
    meta: dict[str, Any] = {"vocab_size": DEFAULT_VOCAB_SIZE, "max_len": DEFAULT_MAX_LEN}
    if meta_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"{meta_path}: expected a JSON object")
        meta.update(saved)
    return meta


def pad_sequences(sequences: Iterable[Sequence[int]], max_len: int) -> npt.NDArray[np.int32]:
    """Pad or cut token sequences to ``max_len``, keeping the start of each.

    Same result as ``keras.utils.pad_sequences(..., padding="post",
    truncating="post", maxlen=max_len)``, which is what the model was trained
    with, but without needing TensorFlow.
    """
    if max_len < 1:
        raise ValueError("max_len must be at least 1")
    rows = list(sequences)
    padded = np.zeros((len(rows), max_len), dtype=np.int32)
    for index, sequence in enumerate(rows):
        kept = list(sequence)[:max_len]
        padded[index, : len(kept)] = kept
    return padded


def confusion_counts(predicted: Sequence[int], actual: Sequence[int]) -> dict[str, int]:
    """Count true/false positives and negatives for binary 0/1 labels."""
    if len(predicted) != len(actual):
        raise ValueError("predicted and actual must have the same length")
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for guess, truth in zip(predicted, actual, strict=True):
        if guess and truth:
            counts["tp"] += 1
        elif guess:
            counts["fp"] += 1
        elif truth:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return counts
