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

PYTHON_VERSION ?= 3.13
RUN := uv run --locked --all-groups --no-sync --python "$(PYTHON_VERSION)"
PY := $(RUN) python
COMPARATORS ?= --core-only

.PHONY: all all-native deps test checks build figures

all: deps
	$(PY) validation/fetch_weather.py
	$(PY) validation/accuracy.py $(COMPARATORS)
	$(PY) validation/benchmark.py $(COMPARATORS)
	$(PY) validation/inference.py
	$(PY) validation/demo_parity.py --write-assets
	$(MAKE) figures

figures: deps
	$(PY) validation/make_figures.py
	$(PY) validation/plot_numerics.py

all-native: deps
	$(PY) validation/setup_native.py r torch apache
	$(MAKE) all COMPARATORS=--native
	mkdir -p validation/native
	cp validation/accuracy.csv validation/summary.json validation/benchmark.csv \
		validation/benchmark_repetitions.csv validation/benchmark_metadata.json validation/native/

deps:
	mkdir -p "$(TMPDIR)" "$(MPLCONFIGDIR)"
	uv sync --locked --python "$(PYTHON_VERSION)" --all-groups

test: deps
	$(RUN) pytest -q

checks: test
	node --test tests/test_browser_kernel.mjs
	$(RUN) ruff check src tests validation
	$(RUN) ruff format --check src tests
	$(RUN) mypy

build: deps
	$(RUN) python -m build --no-isolation
	$(RUN) twine check --strict dist/*
