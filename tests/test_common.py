from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from common import (
    DEFAULT_MAX_LEN,
    DEFAULT_VOCAB_SIZE,
    clean_text,
    confusion_counts,
    label_for,
    load_data,
    load_meta,
    pad_sequences,
    parse_line,
    save_meta,
)


def test_clean_text() -> None:
    assert clean_text("  GREAT CD!!  Loved it :) ") == "great cd loved it"
    assert clean_text("Don't—stop") == "don t stop"


def test_parse_line() -> None:
    assert parse_line("__label__2 Nice: works\n") == (1, "Nice: works")
    assert parse_line("__label__1 Bad") == (0, "Bad")
    assert parse_line("   \n") is None
    with pytest.raises(ValueError, match="unknown label"):
        parse_line("__label__3 ???")


@pytest.mark.parametrize(
    ("probability", "threshold", "expected"),
    [(0.5, 0.5, "Positive"), (0.49, 0.5, "Negative"), (0.7, 0.8, "Negative"), (1.0, 1.0, "Positive")],
)
def test_label_for(probability: float, threshold: float, expected: str) -> None:
    assert label_for(probability, threshold) == expected


def test_meta_round_trip_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"
    assert load_meta(path) == {"vocab_size": DEFAULT_VOCAB_SIZE, "max_len": DEFAULT_MAX_LEN}

    save_meta(path, max_len=120, vocab_size=5000)

    assert json.loads(path.read_text())["max_len"] == 120
    assert load_meta(path)["vocab_size"] == 5000


def test_load_meta_rejects_non_object(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"
    path.write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        load_meta(path)


def test_load_bundled_data(root: Path) -> None:
    texts, labels = load_data(root / "train.ft.txt")

    assert len(texts) == len(labels) == 6459
    assert sum(labels) == 3322
    assert set(labels) == {0, 1}
    assert all(text == clean_text(text) for text in texts[:50])


def test_load_data_reports_line_number_and_empty_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.ft.txt"
    bad.write_text("__label__2 ok\n\n__label__9 nope\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.ft\.txt:3: unknown label"):
        load_data(bad)

    empty = tmp_path / "empty.ft.txt"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no reviews found"):
        load_data(empty)


def test_pad_sequences_pads_and_truncates_at_the_end() -> None:
    padded = pad_sequences([[1, 2, 3, 4], [5], []], max_len=3)

    assert padded.dtype == np.int32
    assert padded.tolist() == [[1, 2, 3], [5, 0, 0], [0, 0, 0]]
    assert pad_sequences([], max_len=4).shape == (0, 4)
    with pytest.raises(ValueError):
        pad_sequences([[1]], max_len=0)


def test_confusion_counts() -> None:
    assert confusion_counts([1, 1, 0, 0, 1], [1, 0, 0, 1, 1]) == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
    with pytest.raises(ValueError):
        confusion_counts([1], [1, 0])
