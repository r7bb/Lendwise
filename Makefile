# One command reproduces the trained model:  make train
#
# PYTHON points at the interpreter used to create the virtualenv. The pins in
# requirements.txt were resolved against 3.14.4; override on the command line
# if that is installed elsewhere, e.g. `make setup PYTHON=python3.14`.
PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help setup train test lint clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	$(BIN)/pip install -e .

setup: $(BIN)/python  ## Create the virtualenv and install pinned dependencies

train: setup  ## Train both stages and write models/two_stage_model.joblib
	$(BIN)/python -m lendwise.train

test: setup  ## Run the test suite
	$(BIN)/pip install pytest --quiet
	$(BIN)/python -m pytest

lint: setup  ## Check formatting and lint rules
	$(BIN)/pip install ruff --quiet
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests

clean:  ## Remove trained models and generated reports, keep the raw data
	rm -rf models/*.joblib data/snapshots reports/*.csv reports/metrics.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
