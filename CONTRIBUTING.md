# Contributing

## Set up

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install --group dev  # ruff, mypy, pytest (no TensorFlow)
python -m pip install -r requirements.txt   # only needed to train or predict
```

## Before you open a pull request

```bash
make check     # ruff lint + format check, mypy --strict, pytest
make format    # apply ruff formatting
```

- Keep `common.py` free of TensorFlow so the tests run without it.
- Tests that need TensorFlow are marked `@pytest.mark.tensorflow` and skip when it is missing.
- `requirements.txt` and `[project].dependencies` in `pyproject.toml` must list the same packages
  (a test checks this).
- Do not commit large datasets or new model files without saying so in the PR.
