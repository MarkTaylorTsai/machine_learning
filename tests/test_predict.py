"""Tests for predict.py that use stand-ins for the Keras model and tokenizer."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import predict


class FakeTokenizer:
    """Maps each word to its length, so token ids are predictable."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def texts_to_sequences(self, texts: list[str]) -> list[list[int]]:
        self.seen.extend(texts)
        return [[len(word) for word in text.split()] for text in texts]


class FakeModel:
    """Returns a 'probability' that grows with the number of tokens."""

    def __init__(self) -> None:
        self.inputs: list[np.ndarray[Any, Any]] = []

    def predict(self, inputs: Any, verbose: int = 0) -> np.ndarray[Any, Any]:
        self.inputs.append(inputs)
        nonzero = (inputs > 0).sum(axis=1)
        return (nonzero / inputs.shape[1]).reshape(-1, 1)


def make_model(max_len: int = 4, threshold: float = 0.5) -> tuple[predict.SentimentModel, FakeModel, FakeTokenizer]:
    model, tokenizer = FakeModel(), FakeTokenizer()
    return predict.SentimentModel(model, tokenizer, max_len, threshold), model, tokenizer


def test_predict_cleans_pads_and_labels() -> None:
    sentiment, model, tokenizer = make_model(max_len=4)

    results = sentiment.predict(["GREAT product!!!", "Five whole words in here, really"])

    assert tokenizer.seen == ["great product", "five whole words in here really"]
    assert model.inputs[0].tolist() == [[5, 7, 0, 0], [4, 5, 5, 2]]
    assert results == [("Positive", 0.5), ("Positive", 1.0)]


def test_predict_threshold_and_empty_input() -> None:
    sentiment, model, _ = make_model(max_len=4, threshold=0.75)

    assert sentiment.predict(["two words"]) == [("Negative", 0.5)]
    assert sentiment.predict([]) == []
    assert len(model.inputs) == 1


def write_model_files(tmp_path: Path) -> list[str]:
    (tmp_path / "model.h5").write_bytes(b"")
    (tmp_path / "tok.json").write_text("{}")
    return ["--model", str(tmp_path / "model.h5"), "--tokenizer", str(tmp_path / "tok.json")]


def test_parse_args_reports_missing_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        predict.parse_args(["--model", str(tmp_path / "missing.h5"), "--tokenizer", str(tmp_path / "t.json")])
    assert "model file not found" in capsys.readouterr().err

    args = write_model_files(tmp_path)
    with pytest.raises(SystemExit):
        predict.parse_args([*args, "--file", str(tmp_path / "nope.txt")])
    assert "file not found" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        predict.parse_args([*args, "--threshold", "1.5"])
    assert "--threshold" in capsys.readouterr().err


def test_default_tokenizer_prefers_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(predict, "HERE", tmp_path)
    assert predict.default_tokenizer_path() == tmp_path / "tokenizer.pickle"
    (tmp_path / "tokenizer.json").write_text("{}")
    assert predict.default_tokenizer_path() == tmp_path / "tokenizer.json"


@pytest.fixture
def fake_loaded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path, Path, float]]:
    calls: list[tuple[Path, Path, Path, float]] = []

    def fake_load(
        cls: type[predict.SentimentModel], model: Path, tokenizer: Path, meta: Path, threshold: float = 0.5
    ) -> predict.SentimentModel:
        calls.append((model, tokenizer, meta, threshold))
        return cls(FakeModel(), FakeTokenizer(), 4, threshold)

    monkeypatch.setattr(predict.SentimentModel, "load", classmethod(fake_load))
    return calls


def test_main_reads_arguments_and_file(
    tmp_path: Path, fake_loaded: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    reviews = tmp_path / "reviews.txt"
    reviews.write_text("one two three\n\nsingle\n", encoding="utf-8")

    code = predict.main([*write_model_files(tmp_path), "--file", str(reviews), "great stuff"])

    assert code == 0
    assert fake_loaded[0][3] == 0.5
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["Positive (0.50)\tgreat stuff", "Positive (0.75)\tone two three", "Negative (0.25)\tsingle"]


def test_main_reads_stdin(
    tmp_path: Path, fake_loaded: list[Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("bad\n\n"))

    assert predict.main(write_model_files(tmp_path)) == 0

    assert capsys.readouterr().out == "Negative (0.25)\tbad\n"


@pytest.mark.tensorflow
def test_bundled_model_predicts(root: Path) -> None:
    sentiment = predict.SentimentModel.load(
        root / "trained_model.h5", root / "tokenizer.pickle", root / "model_meta.json"
    )
    results = sentiment.predict(["Absolutely wonderful, works perfectly", "Terrible, broke after one day"])
    assert results[0][0] == "Positive"
    assert results[1][0] == "Negative"


def test_main_interactive_prompt(
    tmp_path: Path, fake_loaded: list[Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    answers = iter(["good one here", ""])
    monkeypatch.setattr("sys.stdin", Tty())
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert predict.main(write_model_files(tmp_path)) == 0

    out = capsys.readouterr().out
    assert "Enter a review" in out
    assert "Positive (0.75)\tgood one here" in out
