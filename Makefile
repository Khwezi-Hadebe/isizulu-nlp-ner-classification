# isiZulu NER and topic classification: common commands. Run `make help` for the list.

# Load .env (if present) and pass every variable on to Python.
-include .env
export

PY_SRC := src tests app
TEXT ?= UMongameli uCyril Ramaphosa uvakashele eThekwini ngoLwesibili.

.PHONY: help setup info download profile smoke train-topic train-ner train report predict app test lint format clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Install Python 3.12 dependencies and create .env
	uv sync --python 3.12
	@test -f .env || cp .env.example .env

info:  ## Show configured folders and models
	uv run isizulu-nlp info

download:  ## Download MasakhaNER 2.0 and SIB-200 (isiZulu) into data/raw
	uv run isizulu-nlp download

profile:  ## Print split sizes, label balance and attached-prefix share
	uv run isizulu-nlp profile

smoke:  ## Tiny end-to-end run (64 sentences, 1 epoch) to check the pipeline works
	ISIZULU_OUTPUT_DIR=outputs/smoke EPOCHS=1 MAX_TRAIN_SAMPLES=64 uv run isizulu-nlp train topic --models xlmr

train-topic:  ## LoRA fine-tune both models on SIB-200 topics (about 30 minutes each on a laptop CPU)
	uv run isizulu-nlp train topic

train-ner:  ## LoRA fine-tune both models on MasakhaNER 2.0 (about 75 minutes each on a laptop CPU)
	uv run isizulu-nlp train ner

train: train-topic train-ner  ## Train everything

report:  ## Collect metrics and error analysis into reports/
	uv run isizulu-nlp report

predict:  ## Tag a sentence from the command line, e.g. make predict TEXT="..."
	uv run isizulu-nlp predict "$(TEXT)"

app:  ## Start the Streamlit demo on http://localhost:8501
	uv run streamlit run app/streamlit_app.py $$(uv run python -m app.theme)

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
