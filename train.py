"""Train the Amazon-review sentiment model.

Reads a fastText-format file (one review per line, starting with
__label__1 for negative or __label__2 for positive), trains a small
embedding + dense network, prints test-set metrics and saves:

  * the model            (--model,     default: trained_model.h5)
  * the tokenizer        (--tokenizer, default: tokenizer.json)
  * the training settings (--meta,     default: model_meta.json)

Example:
    python train.py --data train.ft.txt --epochs 10
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MAX_LEN,
    DEFAULT_VOCAB_SIZE,
    OOV_TOKEN,
    confusion_counts,
    load_data,
    pad_sequences,
    save_meta,
)

# Default file locations are next to this script, so it works from any directory.
HERE = Path(__file__).resolve().parent


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "train.ft.txt", help="training data file")
    parser.add_argument("--model", type=Path, default=HERE / "trained_model.h5", help="where to save the model")
    parser.add_argument("--tokenizer", type=Path, default=HERE / "tokenizer.json", help="where to save the tokenizer")
    parser.add_argument("--meta", type=Path, default=HERE / "model_meta.json", help="where to save training settings")
    parser.add_argument("--epochs", type=int, default=10, help="maximum epochs (early stopping may end sooner)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.2, help="fraction of data held out for testing")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN, help="tokens kept per review")
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--patience", type=int, default=2, help="early-stopping patience in epochs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    for name in ("epochs", "batch_size", "vocab_size", "max_len", "embedding_dim"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.patience < 0:
        parser.error("--patience must not be negative")
    if not args.data.is_file():
        parser.error(f"data file not found: {args.data}")
    return args


def build_model(vocab_size: int, max_len: int, embedding_dim: int) -> Any:
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.layers.Embedding(vocab_size, embedding_dim, input_length=max_len),
            keras.layers.GlobalAveragePooling1D(),
            keras.layers.Dense(24, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    # Imported here so `python train.py --help` works without TensorFlow.
    import numpy as np
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from tensorflow import keras

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    texts, labels = load_data(args.data)
    print(f"Loaded {len(texts)} reviews ({sum(labels)} positive, {len(labels) - sum(labels)} negative)")

    x_train_text, x_test_text, y_train, y_test = train_test_split(
        texts, np.array(labels), test_size=args.test_size, random_state=args.seed, stratify=labels
    )

    # Fit the tokenizer on the training split only, so the test set stays unseen.
    tokenizer = keras.preprocessing.text.Tokenizer(num_words=args.vocab_size, oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(x_train_text)

    x_train = pad_sequences(tokenizer.texts_to_sequences(x_train_text), args.max_len)
    x_test = pad_sequences(tokenizer.texts_to_sequences(x_test_text), args.max_len)

    model = build_model(args.vocab_size, args.max_len, args.embedding_dim)
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(x_test, y_test),
        callbacks=[early_stop],
        verbose=2,
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predicted = (model.predict(x_test, verbose=0).ravel() >= 0.5).astype(int)
    counts = confusion_counts(predicted.tolist(), y_test.tolist())
    print(f"Test accuracy: {accuracy:.4f}  loss: {loss:.4f}")
    print("Confusion matrix: TP={tp} FP={fp} TN={tn} FN={fn}".format(**counts))

    for path in (args.model, args.tokenizer, args.meta):
        path.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    args.tokenizer.write_text(tokenizer.to_json(), encoding="utf-8")
    save_meta(
        args.meta,
        vocab_size=args.vocab_size,
        max_len=args.max_len,
        embedding_dim=args.embedding_dim,
        test_accuracy=round(float(accuracy), 4),
        train_reviews=len(x_train_text),
        test_reviews=len(x_test_text),
    )
    print(f"Saved model to {args.model}, tokenizer to {args.tokenizer}, settings to {args.meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
