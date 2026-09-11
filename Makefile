# Wayfinder developer targets. Requires uv (https://docs.astral.sh/uv/) and GNU make.
# On Windows, run from Git Bash or WSL.

UV ?= uv
RUN := $(UV) run
CONFIG ?= configs/default.yaml
EVAL_CONFIG ?= configs/eval.yaml

.DEFAULT_GOAL := help
.PHONY: help setup lint format test ingest prior eval eval-smoke clean

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-11s %s\n", $$1, $$2}'

setup: ## create .venv and install the project plus dev tools from uv.lock
	$(UV) sync

lint: ## ruff lint and format check (no changes)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## apply ruff fixes and formatting
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

test: ## run the test suite
	$(RUN) pytest

ingest: ## validate O*NET in data/raw/onet and cache the IR to data/interim/onet
	$(RUN) wayfinder --config $(CONFIG) ingest

prior: ## ranked skills for a title: make prior TITLE="Associate, Strategy"
	@test -n "$(TITLE)" || { echo 'usage: make prior TITLE="Member of Technical Staff"'; exit 2; }
	$(RUN) wayfinder --config $(CONFIG) prior "$(TITLE)"

eval: ## evaluation on real career data (no dataset chosen yet; see data/README.md)
	$(RUN) python -m eval.run --config $(EVAL_CONFIG)

eval-smoke: ## harness end to end on synthetic data; output is NOT a result
	$(RUN) python -m eval.run --config configs/eval_smoke.yaml

clean: ## remove tool caches and smoke outputs (never touches data/)
	rm -rf .pytest_cache .ruff_cache artifacts/smoke artifacts/eval_smoke
