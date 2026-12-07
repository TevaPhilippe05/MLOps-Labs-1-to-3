.PHONY: install format format-check lint test run-api run-gui refactor all

install:
	uv sync --locked

format:
	uv run black mylib cli api gui training tests

format-check:
	uv run black --check mylib cli api gui training tests

lint:
	uv run pylint --disable=R,C mylib cli api gui

test:
	uv run python -m pytest tests -v --cov=mylib --cov=cli --cov=api --cov-fail-under=90

run-api:
	uv run uvicorn api.api:app --reload --port 8000

run-gui:
	API_URL=http://localhost:8000 uv run python gui/app.py

refactor: format lint

all: install format-check lint test
