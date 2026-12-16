# isiZulu NER and topic classification: common commands. Run `make help` for the list.

# Load .env (if present) and pass every variable on to Python.
-include .env
export

PY_SRC := src tests

.PHONY: help setup info download profile test lint format clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Install Python 3.12 dependencies and create .env
	uv sync --python 3.12
	@test -f .env || cp .env.example .env

info:  ## Show configured folders and models
	uv run isizulu-nlp info

download:  ## Download MasakhaNER 2.0 and SIB-200 (isiZulu) into data/raw
	uv run isizulu-nlp download

profile:  ## Print split sizes, label balance and attached-prefix share
	uv run isizulu-nlp profile

test:  ## Run the tests (no downloads needed)
	uv run pytest

lint:  ## Lint, format-check and type-check the code
	uv run ruff check $(PY_SRC)
	uv run ruff format --check $(PY_SRC)
	uv run mypy

format:  ## Auto-format the code
	uv run ruff check --fix $(PY_SRC)
	uv run ruff format $(PY_SRC)

clean:  ## Remove caches (keeps downloaded data and trained adapters)
	rm -rf .pytest_cache .mypy_cache .ruff_cache
