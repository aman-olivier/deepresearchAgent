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
	uv run pytest tests/unit tests/integration tests/resilience tests/adversarial -v

sbom:
	uv export --format cyclonedx1.5 -o docs/sbom.cdx.json

audit:
	uv export --format requirements-txt --no-hashes -o .requirements.tmp.txt
	uvx pip-audit -r .requirements.tmp.txt

eval-gate:
	uv run python -m evals.ci_gate --sample-size 12 --min-pass-rate 0.9

ci: lint typecheck test eval-gate

dev:
	uv run langgraph dev --no-browser

up:
	docker compose up -d

down:
	docker compose down
