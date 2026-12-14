# Amazon Review Sentiment Classifier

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

Python 3.9-3.11 (TensorFlow 2.15 does not support newer versions).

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

## Tests

The tests cover data loading and helpers and do not need TensorFlow:

```sh
python -m unittest -v
```

## Project structure

```
common.py          Data loading, text cleaning, saved settings (no TensorFlow)
train.py           Training script
predict.py         Prediction script
tests/             unittest tests for common.py
train.ft.txt       Training data sample (fastText format)
trained_model.h5   Trained model (Keras 2 / TensorFlow 2.15)
tokenizer.pickle   Tokenizer for the bundled model
requirements.txt   Python dependencies
```
