"""Player metadata: batting hand, bowling style, pace/spin classification.

Cricsheet ball-by-ball data carries no player styles, so profiles conditioned
on "pace vs spin" need an external source. Primary source: the `player_meta`
dataset bundled with the cricketdata R package (robjhyndman/cricketdata),
16k+ players keyed by cricsheet_id, originally scraped from ESPNcricinfo.
Manual corrections go in data/labels/player_meta_overrides.csv
(columns: player_id, batting_hand, bowling_style) and always win.

Usage:
    python -m backend.ingest.player_meta
"""

from __future__ import annotations

import csv
import re
import warnings
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from backend import config

PLAYER_META_URL = (
    "https://raw.githubusercontent.com/robjhyndman/cricketdata/master/data/player_meta.rda"
)

META_SCHEMA = pa.schema(
    [
        ("player_id", pa.string()),  # cricsheet id
        ("cricinfo_id", pa.string()),
        ("full_name", pa.string()),
        ("country", pa.string()),
        ("batting_hand", pa.string()),  # R / L
        ("bowling_style", pa.string()),  # normalized lowercase text
        ("bowler_kind", pa.string()),  # pace / spin
        ("playing_role", pa.string()),
    ]
)

SPIN_PAT = re.compile(r"break|spin|orthodox|chinaman|googly|slow", re.IGNORECASE)
PACE_PAT = re.compile(r"fast|medium|seam|pace", re.IGNORECASE)


def normalize_style(style: str | None) -> str | None:
    """Canonical lowercase form: ESPNcricinfo mixes 'Right arm Fast medium'
    and 'Right-arm fast-medium' for the same style; keep only the first of a
    comma-separated multi-style list."""
    if not style:
        return None
    s = style.split(",")[0].lower().replace("-", " ")
    return re.sub(r"\s+", " ", s).strip() or None


def classify_bowler_kind(style: str | None) -> str | None:
    """Coarse pace/spin from a free-text bowling style.

    Spin patterns are checked first: "Right arm Slow" is spin-ish, and mixed
    styles like "Right arm Medium, Right arm Offbreak" are ambiguous — the
    first listed style wins there.
    """
    if not style:
        return None
    first = style.split(",")[0]
    if SPIN_PAT.search(first):
        return "spin"
    if PACE_PAT.search(first):
        return "pace"
    return None


def batting_hand(style: str | None) -> str | None:
    if not style or "bat" not in style.lower():
        return None
    s = style.lower()
    if s.startswith("right"):
        return "R"
    if s.startswith("left"):
        return "L"
    return None


def download_rda(dest: Path) -> Path:
    rda_path = dest / "player_meta.rda"
    if rda_path.exists() and rda_path.stat().st_size > 100_000:
        return rda_path
    print(f"downloading {PLAYER_META_URL} ...")
    resp = httpx.get(PLAYER_META_URL, follow_redirects=True, timeout=60)
    resp.raise_for_status()
    rda_path.write_bytes(resp.content)
    return rda_path


def load_overrides(csv_path: Path) -> dict[str, dict]:
    if not csv_path.exists():
        return {}
    overrides: dict[str, dict] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            overrides[row["player_id"]] = row
    return overrides


def build(rda_path: Path | None = None) -> dict:
    import rdata  # deferred: heavy import chain (xarray/pandas)

    config.ensure_dirs()
    rda_path = rda_path or download_rda(config.CRICSHEET_RAW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = rdata.read_rda(str(rda_path))["player_meta"]

    overrides = load_overrides(config.META_OVERRIDES_CSV)

    rows = []
    seen: set[str] = set()
    for rec in df.to_dict("records"):
        pid = rec.get("cricsheet_id")
        if not isinstance(pid, str) or not pid or pid in seen:
            continue
        seen.add(pid)
        ov = overrides.get(pid, {})
        bowl_style = ov.get("bowling_style") or rec.get("bowling_style")
        if not isinstance(bowl_style, str):
            bowl_style = None
        bowl_style = normalize_style(bowl_style)
        bat = ov.get("batting_hand") or batting_hand(rec.get("batting_style"))
        cricinfo = rec.get("cricinfo_id")
        role = rec.get("playing_role")
        rows.append(
            {
                "player_id": pid,
                "cricinfo_id": str(int(cricinfo)) if cricinfo == cricinfo and cricinfo else None,
                "full_name": rec.get("full_name") if isinstance(rec.get("full_name"), str) else None,
                "country": rec.get("country") if isinstance(rec.get("country"), str) else None,
                "batting_hand": bat if isinstance(bat, str) else None,
                "bowling_style": bowl_style,
                "bowler_kind": classify_bowler_kind(bowl_style),
                "playing_role": role if isinstance(role, str) else None,
            }
        )

    # overrides for players absent from the upstream dataset
    for pid, ov in overrides.items():
        if pid not in seen:
            style = normalize_style(ov.get("bowling_style"))
            rows.append(
                {
                    "player_id": pid,
                    "cricinfo_id": None,
                    "full_name": None,
                    "country": None,
                    "batting_hand": ov.get("batting_hand") or None,
                    "bowling_style": style,
                    "bowler_kind": classify_bowler_kind(style),
                    "playing_role": None,
                }
            )

    pq.write_table(pa.Table.from_pylist(rows, schema=META_SCHEMA), config.PLAYER_META_PARQUET)
    stats = {
        "players": len(rows),
        "with_bowling_style": sum(1 for r in rows if r["bowling_style"]),
        "with_kind": sum(1 for r in rows if r["bowler_kind"]),
    }
    print(f"done: {stats} -> {config.PLAYER_META_PARQUET}")
    return stats


if __name__ == "__main__":
    build()
