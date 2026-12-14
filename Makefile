.PHONY: install-dev install test cov lint format typecheck check train predict

install-dev:
	python -m pip install --upgrade pip
	python -m pip install --group dev

install:
	python -m pip install -r requirements.txt

test:
	python -m pytest

cov:
	python -m pytest --cov --cov-report=term-missing

lint:
	python -m ruff check .
	python -m ruff format --check .

format:
	python -m ruff check --fix .
	python -m ruff format .

typecheck:
	python -m mypy

check: lint typecheck test

train:
	python train.py

predict:
	python predict.py
