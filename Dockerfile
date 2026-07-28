# Backend image: FastAPI analytics API + Huey worker.
#
# Scope note: this installs the base dependency set only, not the `video` extra.
# The extra pulls in `ocrmac`, which binds Apple's Vision framework and exists
# only on macOS. Scoreboard OCR therefore cannot run in this container; the
# import is lazy (backend/video/segmentation/ocr_state.py), so the API and
# worker start and serve normally — only the OCR stage of video ingestion is
# unavailable. Run that stage on a macOS host with `make api` / `make worker`.

# ---- builder: resolve and install dependencies into a venv ----
FROM python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.9 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install deps in their own layer so code edits don't invalidate the dependency cache.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev

# Now add the project itself.
COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# ---- runtime ----
FROM python:3.12-slim-bookworm AS runtime

# ffmpeg backs clip cutting and the H.264 debug-clip encoder; curl backs the healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app

WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app backend/ ./backend/
COPY --chown=app:app scripts/ ./scripts/
COPY --chown=app:app pyproject.toml README.md ./

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CRICKET_DATA_DIR=/data

# DATA_DIR is a mount point; MODELS_DIR is resolved relative to the package root.
RUN mkdir -p /data /app/models && chown -R app:app /data /app/models

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/meta/summary || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
