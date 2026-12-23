# Common tasks. `make help` lists them. Every target is a thin wrapper around a
# command documented in docs/getting-started.md, so nothing here is required.

PYTHON  ?= python3.12
VENV    ?= .venv
BIN     := $(VENV)/bin
DATASET ?= flow
# lock.txt is the environment of the reported runs (macOS); Linux has its own lock.
LOCK    ?= $(if $(filter Linux,$(shell uname)),requirements/lock-linux.txt,requirements/lock.txt)

.DEFAULT_GOAL := help
.PHONY: help install models lint test test-fast run dashboard docker clean

help:  ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## Create .venv with the locked environment and install litsynth (editable)
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -r $(LOCK)
	$(BIN)/pip install --no-deps -e .
	@# macOS: Python 3.12 skips .pth files that carry the "hidden" flag; without the
	@# .pth litsynth is not importable. iCloud Drive re-sets the flag on files in dot
	@# folders it syncs, so there keep .venv outside iCloud (docs/getting-started.md).
	@if [ "$$(uname)" = Darwin ]; then chflags nohidden $(VENV)/lib/python3.*/site-packages/*.pth; fi

models:  ## Download the Hugging Face models named in config/
	$(BIN)/litsynth models download

lint:  ## Ruff over src, tests and scripts
	$(BIN)/ruff check src tests scripts

test:  ## Full test suite
	$(BIN)/pytest -q

test-fast:  ## Tests without the BERTopic and RAG suites and the full-corpus bibliometrics run
	$(BIN)/pytest -q --ignore=tests/text_mining/test_bertopic_model.py --ignore=tests/rag \
		--deselect tests/pipeline/test_bibliometrics.py::test_flow_outputs_byte_identical

run:  ## Text-mining pipeline on DATASET (default: flow)
	$(BIN)/litsynth run $(DATASET)

dashboard:  ## Streamlit dashboard on http://localhost:8501
	$(BIN)/litsynth dashboard

docker:  ## Build the container image
	docker build -t litsynth .

clean:  ## Remove caches (never touches data/)
	rm -rf .pytest_cache .ruff_cache lib
	find src tests scripts -name __pycache__ -type d -prune -exec rm -rf {} +
