"""Shared helpers for training and prediction.

This module only uses the standard library so it can be imported (and
tested) without TensorFlow installed.
"""
import json
import re
from pathlib import Path

# Defaults used when training; the values a model was trained with are saved
# to model_meta.json next to the model so predict.py uses the same ones.
DEFAULT_VOCAB_SIZE = 10000
DEFAULT_MAX_LEN = 200
OOV_TOKEN = "<OOV>"

POSITIVE_LABEL = "__label__2"
NEGATIVE_LABEL = "__label__1"

_NON_WORD = re.compile(r"\W+")


def clean_text(text):
    """Lower-case the text and replace runs of non-word characters with a space."""
    return _NON_WORD.sub(" ", text.lower()).strip()


def parse_line(line):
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


def load_data(path):
    """Read a fastText-format file and return (texts, labels).

    Texts are already cleaned with clean_text().
    """
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as handle:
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


def label_for(probability, threshold=0.5):
    return "Positive" if probability >= threshold else "Negative"


def save_meta(path, **meta):
    Path(path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_meta(path):
    """Return the saved training settings, or the defaults if there is no file."""
    path = Path(path)
    meta = {"vocab_size": DEFAULT_VOCAB_SIZE, "max_len": DEFAULT_MAX_LEN}
    if path.is_file():
        meta.update(json.loads(path.read_text(encoding="utf-8")))
    return meta
