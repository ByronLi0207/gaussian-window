.DEFAULT_GOAL := all
.NOTPARALLEL:

export UV_CACHE_DIR := $(CURDIR)/.cache/uv
export TMPDIR := $(CURDIR)/.cache/tmp
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export UV_PYTHON_DOWNLOADS := never
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1

RUN := uv run --locked --all-groups --no-sync
PY := $(RUN) python
COMPARATORS ?= --core-only

.PHONY: all all-native deps checks build figures verify-artifacts record-artifacts

all: deps
	$(PY) validation/fetch_weather.py
	$(PY) validation/accuracy.py $(COMPARATORS)
	$(PY) validation/benchmark.py $(COMPARATORS)
	$(PY) validation/inference.py
	$(PY) validation/demo_parity.py --write-assets
	$(MAKE) figures
	$(RUN) pytest -q
	node --test tests/test_browser_kernel.mjs

figures: deps
	$(PY) validation/make_figures.py
	$(PY) validation/plot_numerics.py

all-native: deps
	$(PY) validation/setup_native.py r torch apache
	$(MAKE) all COMPARATORS=--native
	mkdir -p validation/native
	cp validation/accuracy.csv validation/summary.json validation/benchmark.csv \
		validation/benchmark_repetitions.csv validation/benchmark_metadata.json validation/native/

verify-artifacts:
	python3 validation/artifacts.py

record-artifacts:
	python3 validation/artifacts.py --write

deps:
	mkdir -p "$(TMPDIR)" "$(MPLCONFIGDIR)"
	uv sync --locked --python 3.13 --all-groups

checks: deps
	$(RUN) pytest -q
	node --test tests/test_browser_kernel.mjs
	$(RUN) ruff check src tests validation
	$(RUN) ruff format --check src tests
	$(RUN) mypy

build: deps
	$(RUN) python -m build --no-isolation
	$(RUN) twine check --strict dist/*
