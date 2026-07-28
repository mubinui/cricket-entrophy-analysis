"""Filesystem layout. Everything data-related lives under DATA_DIR (gitignored)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CRICKET_DATA_DIR", ROOT / "data"))
MODELS_DIR = ROOT / "models"

CRICSHEET_RAW = DATA_DIR / "cricsheet" / "raw"
PARQUET_DIR = DATA_DIR / "cricsheet" / "parquet"
DELIVERIES_DIR = PARQUET_DIR / "deliveries"
MATCHES_DIR = PARQUET_DIR / "matches"
PLAYERS_DIR = PARQUET_DIR / "players"
PLAYER_META_PARQUET = PARQUET_DIR / "player_meta.parquet"
SNAPSHOTS_DIR = DATA_DIR / "analytics"
LABELS_DIR = DATA_DIR / "labels"
META_OVERRIDES_CSV = LABELS_DIR / "player_meta_overrides.csv"

CRICSHEET_DOWNLOAD_URL = "https://cricsheet.org/downloads/{slug}_json.zip"


def ensure_dirs() -> None:
    for d in (CRICSHEET_RAW, DELIVERIES_DIR, MATCHES_DIR, PLAYERS_DIR, SNAPSHOTS_DIR, LABELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
