"""In-memory DuckDB over the Parquet store.

All state lives in Parquet files; every process opens its own in-memory
DuckDB with views over them, so there is never writer/reader lock contention
between the API, the worker, and ad-hoc notebooks. Refreshing data = new
Parquet files; views pick them up on the next query.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from backend import config

# per-video parquets are written by different code versions over time; views
# over them NULL-fill columns that older files don't have yet
TAG_COLUMNS = {
    "delivery_id": "VARCHAR",
    "video_id": "VARCHAR",
    "innings": "INTEGER",
    "over": "INTEGER",
    "ball_legal": "INTEGER",
    "length_bin": "VARCHAR",
    "line_bin": "VARCHAR",
    "bounce_frac_len": "DOUBLE",
    "bounce_frac_width": "DOUBLE",
    "ball_conf": "DOUBLE",
    "footwork": "VARCHAR",
    "swing": "VARCHAR",
    "pose_conf": "DOUBLE",
    "shot_type": "VARCHAR",
    "shot_conf": "DOUBLE",
}

EVENT_COLUMNS = {
    "video_id": "VARCHAR",
    "innings": "INTEGER",
    "over": "INTEGER",
    "ball_legal": "INTEGER",
    "t_score_change": "DOUBLE",
    "delivery_id": "VARCHAR",
    "batter": "VARCHAR",
    "bowler": "VARCHAR",
    "outcome_class": "VARCHAR",
    "outcome_source": "VARCHAR",
    "align_conf": "DOUBLE",
    "ocr_runs_delta": "INTEGER",
    "ocr_cum_runs": "INTEGER",
    "ocr_cum_wkts": "INTEGER",
}


def _tolerant_cols(con, glob: str, expected: dict[str, str]) -> str:
    present = {
        r[0]
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{glob}', union_by_name = true)"
        ).fetchall()
    }
    return ", ".join(
        name if name in present else f"NULL::{typ} AS {name}" for name, typ in expected.items()
    )


def _empty_view(con, name: str, expected: dict[str, str]) -> None:
    cols = ", ".join(f"NULL::{typ} AS {n}" for n, typ in expected.items())
    con.execute(f"CREATE VIEW {name} AS SELECT {cols} WHERE FALSE")


def create_video_views(con, videos_dir) -> None:
    """Views over the per-video parquets (video_tags / video_events /
    video_deliveries). Separate from connect() so tests can point them at a
    temporary directory.

    Tags are keyed by (video_id, innings, over, ball_legal) with delivery_id
    as the optional Cricsheet join key; when several videos cover the same
    aligned delivery the best ball-tracking confidence wins. Unaligned rows
    (players not in Cricsheet) fall back to the composite key so they never
    collapse into one NULL partition.
    """
    videos_dir = Path(videos_dir)
    if list(videos_dir.glob("*/video_tags.parquet")):
        cols = _tolerant_cols(con, f"{videos_dir}/*/video_tags.parquet", TAG_COLUMNS)
        con.execute(
            f"""
            CREATE VIEW video_tags AS
            SELECT * FROM (
                SELECT {cols}
                FROM read_parquet('{videos_dir}/*/video_tags.parquet', union_by_name = true)
            )
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY COALESCE(
                    delivery_id,
                    video_id || ':' || COALESCE(innings, 0) || ':' || over || '.' || ball_legal)
                ORDER BY ball_conf DESC NULLS LAST
            ) = 1
            """
        )
    else:
        _empty_view(con, "video_tags", TAG_COLUMNS)

    # per-delivery events from processed videos, outcomes included even when
    # no Cricsheet match exists (outcome_source = 'ocr'); the foundation for
    # profiling players who have no recorded ball-by-ball history
    if list(videos_dir.glob("*/video_events.parquet")):
        cols = _tolerant_cols(con, f"{videos_dir}/*/video_events.parquet", EVENT_COLUMNS)
        con.execute(
            f"""
            CREATE VIEW video_events AS
            SELECT {cols}
            FROM read_parquet('{videos_dir}/*/video_events.parquet', union_by_name = true)
            """
        )
    else:
        _empty_view(con, "video_events", EVENT_COLUMNS)

    # video-native analytical view: outcomes fused with vision tags by the
    # composite key — works whether or not the match exists in Cricsheet
    con.execute(
        """
        CREATE VIEW video_deliveries AS
        SELECT e.*, vt.length_bin, vt.line_bin, vt.footwork, vt.swing,
               vt.ball_conf, vt.shot_type, vt.shot_conf
        FROM video_events e
        LEFT JOIN video_tags vt USING (video_id, innings, over, ball_legal)
        """
    )


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()

    con.execute(
        f"""
        CREATE VIEW deliveries_raw AS
        SELECT * FROM read_parquet('{config.DELIVERIES_DIR}/*.parquet')
        """
    )
    con.execute(
        f"""
        CREATE VIEW matches AS
        SELECT * FROM read_parquet('{config.MATCHES_DIR}/*.parquet')
        """
    )

    if config.PLAYER_META_PARQUET.exists():
        con.execute(
            f"""
            CREATE VIEW player_meta AS
            SELECT * FROM read_parquet('{config.PLAYER_META_PARQUET}')
            """
        )
    else:
        con.execute(
            """
            CREATE VIEW player_meta AS
            SELECT NULL::VARCHAR AS player_id, NULL::VARCHAR AS cricinfo_id,
                   NULL::VARCHAR AS full_name, NULL::VARCHAR AS country,
                   NULL::VARCHAR AS batting_hand, NULL::VARCHAR AS bowling_style,
                   NULL::VARCHAR AS bowler_kind, NULL::VARCHAR AS playing_role
            WHERE FALSE
            """
        )

    # one row per player, name from the ingested registry, styles from meta
    con.execute(
        f"""
        CREATE VIEW players AS
        WITH reg AS (
            SELECT player_id, MIN(name) AS name
            FROM read_parquet('{config.PLAYERS_DIR}/*.parquet')
            GROUP BY player_id
        )
        SELECT reg.player_id, reg.name,
               m.full_name, m.country, m.batting_hand,
               m.bowling_style, m.bowler_kind, m.playing_role
        FROM reg LEFT JOIN player_meta m USING (player_id)
        """
    )

    # video-derived views: video_tags, video_events, video_deliveries
    create_video_views(con, config.DATA_DIR / "videos")

    # the fused analytical view: deliveries enriched with both actors' styles
    # and any video-derived tags
    con.execute(
        """
        CREATE VIEW deliveries AS
        SELECT d.*,
               bm.batting_hand AS batter_hand,
               wm.bowling_style AS bowler_style,
               wm.bowler_kind AS bowler_kind,
               vt.length_bin, vt.line_bin, vt.footwork, vt.swing, vt.ball_conf,
               vt.shot_type, vt.shot_conf
        FROM deliveries_raw d
        LEFT JOIN player_meta bm ON d.batter_id = bm.player_id
        LEFT JOIN player_meta wm ON d.bowler_id = wm.player_id
        LEFT JOIN video_tags vt ON d.delivery_id = vt.delivery_id
        """
    )

    for name in ("snapshots_batters", "snapshots_bowlers"):
        path = config.SNAPSHOTS_DIR / f"{name}.parquet"
        if path.exists():
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")

    return con
