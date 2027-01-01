# macOS, Linux, or Windows with Git Bash (there: mingw32-make <target>).
.PHONY: install dev test lint format typecheck audit check bench clean

ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
BOOTSTRAP ?= py -3
else
PY ?= .venv/bin/python
BOOTSTRAP ?= python3
endif

install:            ## create .venv and install with dev tools
	$(BOOTSTRAP) -m venv .venv
	$(PY) -m pip install -e ".[dev]"

dev:                ## run the studio (sets everything up on first run)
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

audit:              ## fail if AI is used outside the optional letter reader, or any cloud call is present
	$(PY) scripts/audit_no_ai.py

check: lint typecheck audit test

bench:
	$(PY) -m handtracker.bench

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov build dist src/*.egg-info
