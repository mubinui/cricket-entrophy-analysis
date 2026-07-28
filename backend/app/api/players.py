from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.analysis import report
from backend.app.api.deps import db
from backend.entropy import metrics, rolling

router = APIRouter()


@router.get("")
def search(
    q: str = Query("", max_length=80),
    role: str = Query("batter", pattern="^(batter|bowler)$"),
    format: str = Query("T20", pattern="^(T20|ODI|Test)$"),
    country: str = Query("", max_length=40),
    min_balls: int = Query(60, ge=0),
    limit: int = Query(30, ge=1, le=300),
    con=Depends(db),
) -> list[dict]:
    snapshot = "snapshots_batters" if role == "batter" else "snapshots_bowlers"
    try:
        rows = con.execute(
            f"""
            SELECT s.*, p.full_name, p.country, p.batting_hand,
                   p.bowling_style AS style_meta, p.bowler_kind AS kind_meta
            FROM {snapshot} s LEFT JOIN players p USING (player_id)
            WHERE s.format = ? AND s.balls >= ?
              AND (? = '' OR lower(coalesce(p.country, '')) = lower(?))
              AND (? = '' OR
                  lower(s.name) LIKE '%' || lower(?) || '%' OR
                  lower(coalesce(p.full_name, '')) LIKE '%' || lower(?) || '%')
            ORDER BY s.balls DESC LIMIT ?
            """,
            [format, min_balls, country, country, q, q, q, limit],
        )
    except Exception:
        raise HTTPException(503, "snapshots not built yet — run `make snapshots`")
    cols = [c[0] for c in rows.description]
    return [dict(zip(cols, r)) for r in rows.fetchall()]


@router.get("/quadrant")
def quadrant(
    role: str = Query("batter", pattern="^(batter|bowler)$"),
    format: str = Query("T20", pattern="^(T20|ODI|Test)$"),
    min_balls: int = Query(500, ge=60),
    con=Depends(db),
) -> list[dict]:
    """Predictability-vs-effectiveness scatter data from snapshots."""
    snapshot = "snapshots_batters" if role == "batter" else "snapshots_bowlers"
    rows = con.execute(
        f"SELECT * FROM {snapshot} WHERE format = ? AND balls >= ?", [format, min_balls]
    )
    cols = [c[0] for c in rows.description]
    return [dict(zip(cols, r)) for r in rows.fetchall()]


@router.get("/{player_id}/profile")
def profile(player_id: str, con=Depends(db)) -> dict:
    row = con.execute(
        "SELECT player_id, name, full_name, country, batting_hand, bowling_style, "
        "bowler_kind, playing_role FROM players WHERE player_id = ?",
        [player_id],
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"unknown player: {player_id}")
    info = dict(
        zip(
            [
                "player_id",
                "name",
                "full_name",
                "country",
                "batting_hand",
                "bowling_style",
                "bowler_kind",
                "playing_role",
            ],
            row,
        )
    )
    return {
        **info,
        "batting": metrics.batting_summary(con, player_id),
        "bowling": metrics.bowling_summary(con, player_id),
    }


@router.get("/{player_id}/entropy")
def entropy(
    player_id: str,
    role: str = Query("batter", pattern="^(batter|bowler)$"),
    by: str = Query("bowler_kind"),
    con=Depends(db),
) -> dict:
    if by not in metrics.CONTEXTS:
        raise HTTPException(422, f"unknown context {by!r}; one of {list(metrics.CONTEXTS)}")
    return metrics.entropy_profile(con, player_id, role, by)


@router.get("/{player_id}/report")
def strengths_weaknesses(
    player_id: str,
    role: str = Query("batter", pattern="^(batter|bowler)$"),
    con=Depends(db),
) -> dict:
    return report.player_report(con, player_id, role)


@router.get("/{player_id}/timeline")
def timeline(
    player_id: str,
    role: str = Query("batter", pattern="^(batter|bowler)$"),
    window: int = Query(rolling.DEFAULT_WINDOW, ge=30, le=600),
    con=Depends(db),
) -> list[dict]:
    return rolling.rolling_entropy(con, player_id, role, window)
