PYTHON ?= .venv/bin/python
CLI ?= .venv/bin/fitness-health

.PHONY: install info sync pipeline demo-db run-core run-all report notebooks test lint clean

install:
	uv venv .venv
	uv pip install --python $(PYTHON) -e ".[deep,notebooks,dev]"

info:
	$(CLI) info

sync:
	$(CLI) sync --days 7

pipeline:
	$(CLI) pipeline --days 7

demo-db:
	$(CLI) demo-db --out demo_health.db --days 180

run-core:
	$(CLI) run --core --workers 4

run-all:
	$(CLI) run --tier core --tier extended --tier snapshot --workers 4

report:
	$(CLI) report

notebooks:
	$(CLI) notebooks

test:
	.venv/bin/pytest

lint:
	.venv/bin/ruff check src tests

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
