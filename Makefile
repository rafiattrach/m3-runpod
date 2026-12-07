.PHONY: install data ask bench web test lint format

Q ?= How many patients are in the database?

install:
	uv sync

data:
	uv run python scripts/get_data.py

ask:
	uv run m3rp ask "$(Q)"

bench:
	uv run m3rp bench

web:
	uv run m3rp web

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check . --fix
	uv run ruff format .
