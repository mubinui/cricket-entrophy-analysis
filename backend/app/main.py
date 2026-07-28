"""FastAPI app: read-only analytics API over the Parquet/DuckDB store."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api import matchups, meta, players, videos
from backend.app.db import duck
from backend.video.store import VIDEOS_DIR


@asynccontextmanager
async def lifespan(app: FastAPI):
    # one in-memory DuckDB per process; request handlers use cursors off it
    app.state.con = duck.connect()
    yield
    app.state.con.close()


app = FastAPI(title="Cricket Entropy Analysis", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(meta.router, prefix="/api/meta", tags=["meta"])
app.include_router(players.router, prefix="/api/players", tags=["players"])
app.include_router(matchups.router, prefix="/api/matchups", tags=["matchups"])
app.include_router(videos.router, prefix="/api/videos", tags=["videos"])

VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=VIDEOS_DIR), name="media")
