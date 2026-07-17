.PHONY: install lock run test lint format docker-build docker-run

install:
	uv sync

lock:
	uv lock

run:
	uv run uvicorn main:app --host 0.0.0.0 --port 8000

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

docker-build:
	docker build -t nimyab/word-aligner-v2:latest .

docker-run:
	docker run --rm -p 8000:8000 nimyab/word-aligner-v2:latest
