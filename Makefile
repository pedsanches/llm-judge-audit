.PHONY: data test lint report verify

data:
	uv run eval-audit prepare-data

test:
	uv run pytest -q

lint:
	uv run ruff check src tasks tests

report:
	uv run eval-audit report

verify: lint test
	uv run eval-audit verify-readme
