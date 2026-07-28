"""Background jobs. One Huey consumer process (`make worker`) serializes all
heavy work — later, that includes MPS-bound video inference, which must never
run twice concurrently on this machine."""

from __future__ import annotations

from huey import SqliteHuey

from backend import config

config.ensure_dirs()
huey = SqliteHuey(filename=str(config.DATA_DIR / "huey.db"))


@huey.task()
def ingest_cricsheet(competition: str = "ipl") -> dict:
    from backend.ingest import cricsheet

    zip_path = cricsheet.download(competition, config.CRICSHEET_RAW)
    stats = cricsheet.ingest_zip(zip_path, competition)
    refresh_snapshots()
    return stats


@huey.task()
def build_player_meta() -> dict:
    from backend.ingest import player_meta

    return player_meta.build()


@huey.task()
def refresh_snapshots() -> dict:
    from backend.entropy import snapshots

    return snapshots.refresh()


@huey.task()
def process_video(video_id: str) -> dict:
    from backend.video import pipeline

    return pipeline.process(video_id)
