.PHONY: install lint format typecheck test ci dev up down

install:
	uv sync

lint:
	uv run ruff check src evals tests
	uv run ruff format --check src evals tests

format:
	uv run ruff format src evals tests
	uv run ruff check --fix src evals tests

typecheck:
	uv run pyright

test:
	uv run pytest tests/unit -v

ci: lint typecheck test

dev:
	uv run langgraph dev --no-browser

up:
	docker compose up -d

down:
	docker compose down
