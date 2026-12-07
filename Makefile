.PHONY: install format format-check lint test run-api refactor all

install:
	uv sync --locked

format:
	uv run black mylib cli api tests

format-check:
	uv run black --check mylib cli api tests

lint:
	uv run pylint --disable=R,C mylib cli api

test:
	uv run python -m pytest tests -v --cov=mylib --cov=cli --cov=api --cov-fail-under=90

run-api:
	uv run uvicorn api.api:app --reload --port 8000

refactor: format lint

all: install format-check lint test
