# Cricket Entropy Analysis — developer entry points

.PHONY: sync ingest snapshots api worker web test lint

sync:            ## install/refresh the Python env and frontend deps
	uv sync --extra video
	cd frontend && npm install

ingest:          ## download + parse Cricsheet IPL data into Parquet/DuckDB
	uv run python -m backend.ingest.cricsheet --competition ipl

snapshots:       ## precompute entropy snapshots for the dashboard
	uv run python -m backend.entropy.snapshots

api:             ## run the FastAPI backend on :8000
	uv run uvicorn backend.app.main:app --reload --port 8000

worker:          ## run the Huey background worker (single consumer)
	uv run huey_consumer backend.worker.tasks.huey -w 1

web:             ## run the Vite dev server on :5173
	cd frontend && npm run dev

test:            ## run backend tests
	uv run pytest -q

lint:
	uv run ruff check backend
