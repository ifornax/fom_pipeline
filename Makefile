# === path: Makefile ===
# Makefile for per-observation RFI FOM pipeline (robust venv bootstrap)
# Works even if pip isn't pre-installed in the venv yet.

SHELL := /bin/bash
.ONESHELL:

PY ?= python3
VENV ?= .venv
PYTHON := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip
RUFF   := $(VENV)/bin/ruff
BLACK  := $(VENV)/bin/black
MYPY   := $(VENV)/bin/mypy
PYTEST := $(VENV)/bin/pytest
PRECOMMIT := $(VENV)/bin/pre-commit
PKG := fomlib

Y=[33m
G=[32m
C=[36m
N=[0m

.DEFAULT_GOAL := help

help: ## Show this help
	@awk 'BEGIN {FS=":.*##"}; /^[a-zA-Z0-9_-]+:.*##/ {printf "[36m%-18s[0m %s", $$1, $$2}' $(MAKEFILE_LIST)

# Create venv and ensure pip is available
$(PYTHON):
	set -euo pipefail
	if ! command -v $(PY) >/dev/null 2>&1; then
		echo "$(Y)ERROR: $(PY) not found on PATH$(N)"; exit 1; fi
	$(PY) -m venv $(VENV) || true
	# Some distros create venv without pip; ensure it exists
	if [ ! -x "$(PIP)" ]; then \
		$(PY) -m ensurepip || true; \
		$(PYTHON) -m ensurepip || true; \
	fi
	# Upgrade core build tools inside venv
	$(PYTHON) -m pip install -U pip setuptools wheel

# Having $(PIP) as a target guarantees pip exists before installs
$(PIP): $(PYTHON)
	@true

venv: $(PYTHON) ## Ensure venv exists

# install: $(PIP) ## Install runtime dependencies
# 	set -euo pipefail
# 	if [ -f requirements.txt ]; then $(PIP) install -r requirements.txt; fi
# 	@echo "$(G)Installed runtime deps$(N)"
install: venv  ## ensure venv exists first
	set -euo pipefail
	.venv/bin/python -m ensurepip || true
	.venv/bin/python -m pip install -U pip setuptools wheel
	if [ -f requirements.txt ]; then .venv/bin/python -m pip install -r requirements.txt; fi
	@echo "Installed runtime deps"


install-dev: install ## Install dev dependencies (lint, typecheck, tests)
	set -euo pipefail
	if [ -f requirements-dev.txt ]; then $(PIP) install -r requirements-dev.txt; fi
	@echo "$(G)Installed dev deps$(N)"

setup: install-dev pre-commit-install ## Full setup (venv + deps + pre-commit)

lint: ## Ruff lint
	$(RUFF) check .

format: ## Black format
	$(BLACK) .

fix: ## Ruff + Black (auto-fix)
	$(RUFF) check . --fix
	$(BLACK) .

typecheck: ## Run mypy static type checking
	$(MYPY) $(PKG) examples

pytest_opts ?=

test: ## Run unit tests
	$(PYTEST) -q $(pytest_opts)

coverage.xml: ## Run tests with coverage report
	$(PYTEST) --cov=$(PKG) --cov-report=term-missing --cov-report=xml $(pytest_opts)

cov: coverage.xml ## Alias for coverage

run: ## Run example: make run ZARR=/path/obs.zarr KNOWN=known.csv CFG=configs/fom_config.yml
	@if [ -z "$(ZARR)" ] || [ -z "$(KNOWN)" ] || [ -z "$(CFG)" ]; then \
		echo "Usage: make run ZARR=/path/obs.zarr KNOWN=known.csv CFG=configs/fom_config.yml"; \
		exit 2; \
	fi
	$(PYTHON) examples/run_fom_example.py $(ZARR) $(KNOWN) $(CFG)

freeze: ## Export locked dependencies
	$(PIP) freeze > requirements.lock.txt

pre-commit-install: venv ## Install pre-commit hooks
	$(PRECOMMIT) install || true

clean: ## Remove caches and temporary files
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml

realclean distclean: clean ## Also remove venv and lockfiles
	rm -rf $(VENV)
	rm -f requirements.lock.txt

