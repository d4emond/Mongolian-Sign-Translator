.PHONY: install dev test lint format typecheck check bench clean

PY ?= .venv/bin/python

install:            ## create .venv and install with dev tools
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"
	./scripts/download_model.sh

dev:                ## run the app (sets everything up on first run)
	bash scripts/dev.sh

test:
	$(PY) -m pytest --cov

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

typecheck:
	$(PY) -m mypy

check: lint typecheck test

bench:
	$(PY) -m handtracker.bench

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov build dist src/*.egg-info
