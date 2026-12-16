RUN := uv run
CARGO ?= cargo
WORKERS ?= $(shell $(RUN) python -c "import os; print(max(1, (os.cpu_count() or 2) // 2))")

.PHONY: setup lint format test bench smoke laptop figures clean

setup:
	uv sync --locked

lint:
	$(CARGO) fmt --all --check
	$(CARGO) clippy --workspace --all-targets --features certified-circuits-core/faults -- -D warnings
	$(RUN) ruff format --check .
	$(RUN) ruff check .
	$(RUN) mypy

format:
	$(CARGO) fmt --all
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

test:
	$(CARGO) test -p certified-circuits-core --features faults
	$(RUN) pytest -q -n $(WORKERS)

bench:
	$(CARGO) bench -p certified-circuits-core

smoke:
	$(RUN) certified-circuits selfcheck
	$(RUN) certified-circuits sweep --profile smoke --workers $(WORKERS) --models results/smoke-models

laptop:
	$(RUN) certified-circuits sweep --profile laptop --workers $(WORKERS)

figures:
	$(RUN) certified-circuits figures --profile laptop
	$(RUN) certified-circuits readme

clean:
	rm -rf target .pytest_cache .mypy_cache .ruff_cache .hypothesis dist
	find python tests -name __pycache__ -type d -prune -exec rm -rf {} +
