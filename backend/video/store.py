"""Video registry: one directory per video under data/videos/<id>/.

Layout:
    source.mp4        original upload (or source.url for URL ingests)
    mezzanine.mp4     normalized 720p/25fps working copy
    status.json       stage-level progress the API polls
    ocr_states.json   scoreboard OCR readings (stage output)
    deliveries.json   aligned per-delivery records (stage output)
    video_events.parquet  same records for DuckDB (video_events view)
    clips/<over>.<ball>.mp4

All state is files — same philosophy as the Parquet store: the API and the
worker never share a database handle.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from backend import config

VIDEOS_DIR = config.DATA_DIR / "videos"

STAGES = ["normalize", "ocr", "align", "clips", "vision"]


def video_dir(video_id: str) -> Path:
    return VIDEOS_DIR / video_id


def new_video_id(seed: bytes | str) -> str:
    if isinstance(seed, str):
        seed = seed.encode()
    return hashlib.sha1(seed + str(time.time()).encode()).hexdigest()[:12]


def register(video_id: str, filename: str, match_id: str | None) -> dict:
    d = video_dir(video_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "clips").mkdir(exist_ok=True)
    status = {
        "video_id": video_id,
        "filename": filename,
        "match_id": match_id,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "state": "queued",
        "current_stage": None,
        "stages": {s: {"state": "pending", "pct": 0, "message": ""} for s in STAGES},
    }
    write_status(video_id, status)
    return status


def read_status(video_id: str) -> dict | None:
    p = video_dir(video_id) / "status.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def write_status(video_id: str, status: dict) -> None:
    p = video_dir(video_id) / "status.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, indent=1))
    tmp.replace(p)  # atomic: the API may read concurrently


def update_stage(video_id: str, stage: str, state: str, pct: int = 0, message: str = "") -> None:
    status = read_status(video_id) or {}
    status["stages"][stage] = {"state": state, "pct": pct, "message": message}
    status["current_stage"] = stage
    if state == "error":
        status["state"] = "error"
    elif stage == STAGES[-1] and state == "done":
        status["state"] = "done"
    else:
        status["state"] = "processing"
    write_status(video_id, status)


def list_videos() -> list[dict]:
    if not VIDEOS_DIR.exists():
        return []
    out = []
    for d in VIDEOS_DIR.iterdir():
        s = read_status(d.name)
        if s:
            out.append(s)
    return sorted(out, key=lambda s: s.get("created", ""), reverse=True)


@dataclass
class DeliveryRecord:
    """One aligned delivery extracted from the video."""

    t_start: float  # seconds in mezzanine where the delivery segment begins
    t_score_change: float  # when the scoreboard advanced (ball completed)
    over: int
    ball: int
    innings: int
    ocr_runs: int  # cumulative runs read off the overlay
    ocr_wkts: int
    delivery_id: str | None = None  # Cricsheet join key once aligned
    batter: str | None = None
    bowler: str | None = None
    runs_total: int | None = None
    outcome_class: str | None = None
    align_conf: float = 0.0
    clip: str | None = None


def write_deliveries(video_id: str, rows: list[dict]) -> None:
    (video_dir(video_id) / "deliveries.json").write_text(json.dumps(rows, indent=1))
    _write_events_parquet(video_id, rows)


def _write_events_parquet(video_id: str, rows: list[dict]) -> None:
    """Parquet twin of deliveries.json for the DuckDB `video_events` view.

    Keyed by (video_id, innings, over, ball_legal) so footage of players who
    are not in Cricsheet still queries like data; delivery_id stays as the
    optional Cricsheet join key. Outcomes carry their provenance
    (outcome_source: cricsheet | ocr).
    """
    if not rows:
        (video_dir(video_id) / "video_events.parquet").unlink(missing_ok=True)
        return
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("video_id", pa.string()),
            ("innings", pa.int32()),
            ("over", pa.int32()),
            ("ball_legal", pa.int32()),
            ("t_score_change", pa.float64()),
            ("delivery_id", pa.string()),
            ("batter", pa.string()),
            ("bowler", pa.string()),
            ("outcome_class", pa.string()),
            ("outcome_source", pa.string()),
            ("align_conf", pa.float64()),
            ("ocr_runs_delta", pa.int32()),
            ("ocr_cum_runs", pa.int32()),
            ("ocr_cum_wkts", pa.int32()),
        ]
    )
    events = [
        {
            "video_id": video_id,
            "innings": r.get("innings", 0),
            "over": r.get("over"),
            "ball_legal": r.get("ball_legal"),
            "t_score_change": r.get("t_score_change"),
            "delivery_id": r.get("delivery_id"),
            "batter": r.get("batter"),
            "bowler": r.get("bowler"),
            "outcome_class": r.get("outcome_class"),
            # rows from before provenance existed can only have come from alignment
            "outcome_source": r.get("outcome_source")
            or ("cricsheet" if r.get("delivery_id") and r.get("outcome_class") else None),
            "align_conf": r.get("align_conf", 0.0),
            "ocr_runs_delta": r.get("ocr_runs_delta"),
            "ocr_cum_runs": r.get("ocr_cum_runs"),
            "ocr_cum_wkts": r.get("ocr_cum_wkts"),
        }
        for r in rows
    ]
    pq.write_table(
        pa.Table.from_pylist(events, schema=schema), video_dir(video_id) / "video_events.parquet"
    )


def read_deliveries(video_id: str) -> list[dict]:
    p = video_dir(video_id) / "deliveries.json"
    if not p.exists():
        return []
    return json.loads(p.read_text())
