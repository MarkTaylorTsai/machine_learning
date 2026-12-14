# Amazon Review Sentiment Classifier

[![CI](https://github.com/MarkTaylorTsai/machine_learning/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkTaylorTsai/machine_learning/actions/workflows/ci.yml)
![Python 3.10–3.11](https://img.shields.io/badge/python-3.10%E2%80%933.11-blue)
![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-orange)

A small TensorFlow/Keras model that predicts whether a product review is
**positive** or **negative**. It is trained on a sample of the
[Amazon Reviews for sentiment analysis](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews)
dataset in fastText format.

## Features

- `train.py` – trains the model and reports test accuracy and a confusion matrix
- `predict.py` – classifies reviews from the command line, a file, stdin or an
  interactive prompt, and prints the probability that each one is positive
- A trained model (`trained_model.h5`) and tokenizer (`tokenizer.pickle`) are
  included, so prediction works without training first
- Training and prediction pad sequences the same way, with shared helpers in
  `common.py` that do not need TensorFlow, so the test suite runs anywhere

## Tech stack

- Python 3.10-3.11, TensorFlow 2.15 / Keras 2, NumPy 1.x, scikit-learn (stratified split)
- pytest, ruff (lint + format), mypy `--strict`, GitHub Actions

## Model

Each review is lower-cased, stripped of punctuation, tokenized (top 10,000
words, unknown words map to `<OOV>`) and padded or cut to 200 tokens. The
network is:

```
Embedding(10000, 16) -> GlobalAveragePooling1D -> Dense(24, relu) -> Dense(1, sigmoid)
```

trained with Adam and binary cross-entropy, holding out 20% of the data for
testing, with early stopping on validation loss.

## Setup

Python 3.10 or 3.11 (TensorFlow 2.15 does not support newer versions).

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow is kept below 2.16 on purpose: 2.16 and later ship Keras 3, which
removed the `Tokenizer` class this project uses and cannot load the bundled
`tokenizer.pickle`.

## Usage

Predict with the bundled model:

```sh
python predict.py "Great sound and arrived early."
python predict.py --file my_reviews.txt          # one review per line
echo "Stopped working after a week" | python predict.py
python predict.py                                # interactive prompt
```

Output is `Positive (0.97)` / `Negative (0.08)` followed by the review.
`--threshold` changes the cut-off (default 0.5).

Train a new model:

```sh
python train.py                          # uses train.ft.txt
python train.py --data path/to/train.ft.txt --epochs 15 --batch-size 64
python train.py --help                   # all options
```

Training overwrites `trained_model.h5` and writes `tokenizer.json` and
`model_meta.json` (the vocabulary size and sequence length used).
`predict.py` uses `tokenizer.json` when it exists and falls back to
`tokenizer.pickle`. Only load pickle files you made yourself: unpickling can
run arbitrary code.

To train on the full dataset, download `train.ft.txt.bz2` from the Kaggle page
above, decompress it and pass it with `--data`.

## Data format

One review per line, starting with its label:

```
__label__2 Great CD: My lovely Pat has one of the GREAT voices ...
__label__1 Batteries died within a year ...
```

`__label__1` is negative (1-2 stars) and `__label__2` is positive (4-5 stars).
The bundled `train.ft.txt` holds 6,459 reviews (3,322 positive, 3,137 negative).

## Development

```sh
python -m pip install --upgrade pip
python -m pip install --group dev   # ruff, mypy, pytest; no TensorFlow needed
make check                          # lint, format check, mypy --strict, tests
```

| Command | What it does |
| --- | --- |
| `make check` | Everything CI runs: ruff lint + format check, mypy `--strict`, pytest |
| `make test` | Run the tests |
| `make cov` | Run the tests with a coverage report |
| `make format` | Apply ruff fixes and formatting |
| `make install` | Install the runtime dependencies (TensorFlow) from `requirements.txt` |
| `make train` / `make predict` | Run `train.py` / `predict.py` with default settings |

## Tests

The tests cover data loading, text cleaning, padding, metrics, the command-line
options of both scripts, and prediction with stand-ins for the Keras model and
tokenizer. They do not need TensorFlow. Two tests are marked
`@pytest.mark.tensorflow` (loading the bundled model, and a one-epoch training
run); they run when TensorFlow is installed and are skipped otherwise.

```sh
python -m pytest
```

CI (GitHub Actions) runs lint, type-checking and the tests on Python 3.10 and
3.11 without installing TensorFlow, to keep it fast. Dependabot checks pip and
GitHub Actions updates weekly, and ignores TensorFlow 2.16+ and NumPy 2, which
the bundled model cannot use.

This project is a pair of command-line scripts, so there is no Dockerfile or
deployment step.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Project structure

```
common.py          Data loading, text cleaning, padding, metrics, saved settings (no TensorFlow)
train.py           Training script
predict.py         Prediction script
tests/             pytest tests (TensorFlow-free, plus two that need TensorFlow)
train.ft.txt       Training data sample (fastText format)
trained_model.h5   Trained model (Keras 2 / TensorFlow 2.15)
tokenizer.pickle   Tokenizer for the bundled model
requirements.txt   Runtime dependencies (pinned for TensorFlow 2.15)
pyproject.toml     Project metadata, dev tools (dependency group) and tool settings
Makefile           Shortcuts for checks, training and prediction
.github/           CI workflow, Dependabot, issue and PR templates
```
