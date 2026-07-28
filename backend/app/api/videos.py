from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from backend.app.api.deps import db
from backend.video import store
from backend.worker import tasks

router = APIRouter()

ACCEPTED = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".ts")


@router.post("")
async def upload(
    file: UploadFile = File(...),
    match_id: str | None = Form(None),
) -> dict:
    """Upload a recorded broadcast video. Optionally pin it to a match
    (otherwise alignment tries to auto-identify it from the scoreboard)."""
    name = file.filename or "upload.mp4"
    if not name.lower().endswith(ACCEPTED):
        raise HTTPException(422, f"unsupported file type; use one of {ACCEPTED}")
    video_id = store.new_video_id(name)
    status = store.register(video_id, name, match_id)
    dest = store.video_dir(video_id) / "source.mp4"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    tasks.process_video(video_id)  # enqueue for the worker
    return status


@router.get("")
def list_all() -> list[dict]:
    return store.list_videos()


@router.get("/{video_id}")
def status(video_id: str) -> dict:
    s = store.read_status(video_id)
    if s is None:
        raise HTTPException(404, f"unknown video {video_id}")
    return s


@router.get("/{video_id}/deliveries")
def deliveries(video_id: str) -> list[dict]:
    if store.read_status(video_id) is None:
        raise HTTPException(404, f"unknown video {video_id}")
    return store.read_deliveries(video_id)


@router.post("/{video_id}/reprocess")
def reprocess(video_id: str, match_id: str | None = Form(None)) -> dict:
    """Re-run the pipeline (e.g. after picking the right match). Cached stage
    outputs are reused; alignment and clips are recomputed."""
    s = store.read_status(video_id)
    if s is None:
        raise HTTPException(404, f"unknown video {video_id}")
    if match_id:
        s["match_id"] = match_id
        s.pop("match_id_guessed", None)
    for stage in ("align", "clips"):
        s["stages"][stage] = {"state": "pending", "pct": 0, "message": ""}
    s["state"] = "queued"
    store.write_status(video_id, s)
    (store.video_dir(video_id) / "deliveries.json").unlink(missing_ok=True)
    (store.video_dir(video_id) / "video_events.parquet").unlink(missing_ok=True)
    tasks.process_video(video_id)
    return s


@router.get("/matches/search")
def match_search(q: str = "", con=Depends(db)) -> list[dict]:
    cur = con.execute(
        """
        SELECT match_id, match_date, teams, venue, season, winner
        FROM matches
        WHERE ? = '' OR lower(teams || ' ' || coalesce(venue,'') || ' ' || season)
              LIKE '%' || lower(?) || '%'
        ORDER BY match_date DESC LIMIT 30
        """,
        [q, q],
    )
    cols = [c[0] for c in cur.description]
    return [{**dict(zip(cols, r)), "match_date": str(r[1])} for r in cur.fetchall()]
