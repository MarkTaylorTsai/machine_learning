"""Predict the sentiment of reviews with a trained model.

Examples:
    python predict.py "Great sound, works perfectly."
    python predict.py --file reviews.txt        # one review per line
    echo "Broke after two days" | python predict.py
    python predict.py                           # interactive prompt

The tokenizer can be the tokenizer.json written by train.py or the older
tokenizer.pickle. Only load pickle files you created yourself: unpickling
can run arbitrary code.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from common import clean_text, label_for, load_meta, pad_sequences

# Default file locations are next to this script, so it works from any directory.
HERE = Path(__file__).resolve().parent


class TextTokenizer(Protocol):
    def texts_to_sequences(self, texts: list[str]) -> list[list[int]]: ...


class ProbabilityModel(Protocol):
    def predict(self, inputs: Any, verbose: int = ...) -> Any: ...


def default_tokenizer_path() -> Path:
    json_path = HERE / "tokenizer.json"
    return json_path if json_path.is_file() else HERE / "tokenizer.pickle"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reviews", nargs="*", help="review text(s) to classify")
    parser.add_argument("--file", type=Path, help="read reviews from a file, one per line")
    parser.add_argument("--model", type=Path, default=HERE / "trained_model.h5")
    parser.add_argument(
        "--tokenizer", type=Path, default=None, help="tokenizer.json or tokenizer.pickle (default: whichever exists)"
    )
    parser.add_argument("--meta", type=Path, default=HERE / "model_meta.json", help="settings saved by train.py")
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="probability at or above which a review is positive"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    args.tokenizer = args.tokenizer or default_tokenizer_path()
    for path, name in ((args.model, "model"), (args.tokenizer, "tokenizer")):
        if not path.is_file():
            parser.error(f"{name} file not found: {path} (run train.py first)")
    if args.file and not args.file.is_file():
        parser.error(f"file not found: {args.file}")
    return args


def load_tokenizer(path: Path) -> TextTokenizer:
    """Load a Keras tokenizer from tokenizer.json, or from a trusted tokenizer.pickle."""
    if path.suffix == ".json":
        from tensorflow.keras.preprocessing.text import tokenizer_from_json

        tokenizer: TextTokenizer = tokenizer_from_json(path.read_text(encoding="utf-8"))
        return tokenizer
    import pickle

    with open(path, "rb") as handle:
        loaded: TextTokenizer = pickle.load(handle)  # only load pickles you created yourself
        return loaded


class SentimentModel:
    """A trained model plus the tokenizer and sequence length it was trained with."""

    def __init__(self, model: ProbabilityModel, tokenizer: TextTokenizer, max_len: int, threshold: float = 0.5) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.threshold = threshold

    @classmethod
    def load(cls, model_path: Path, tokenizer_path: Path, meta_path: Path, threshold: float = 0.5) -> SentimentModel:
        from tensorflow import keras

        model = keras.models.load_model(model_path)
        return cls(model, load_tokenizer(tokenizer_path), int(load_meta(meta_path)["max_len"]), threshold)

    def predict(self, reviews: Sequence[str]) -> list[tuple[str, float]]:
        """Return a list of (label, probability_positive) for the given texts."""
        if not reviews:
            return []
        sequences = self.tokenizer.texts_to_sequences([clean_text(r) for r in reviews])
        padded = pad_sequences(sequences, self.max_len)
        probabilities = self.model.predict(padded, verbose=0).ravel()
        return [(label_for(float(p), self.threshold), float(p)) for p in probabilities]


def print_results(reviews: Iterable[str], results: Iterable[tuple[str, float]]) -> None:
    for review, (label, probability) in zip(reviews, results, strict=True):
        print(f"{label} ({probability:.2f})\t{review}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model = SentimentModel.load(args.model, args.tokenizer, args.meta, args.threshold)

    reviews = list(args.reviews)
    if args.file:
        reviews += [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not reviews and not sys.stdin.isatty():
        reviews = [line.strip() for line in sys.stdin if line.strip()]

    if reviews:
        print_results(reviews, model.predict(reviews))
        return 0

    print("Enter a review (empty line or Ctrl+D to quit).")
    while True:
        try:
            review = input("> ").strip()
        except EOFError:
            break
        if not review:
            break
        print_results([review], model.predict([review]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
