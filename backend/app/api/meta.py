from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.deps import db

router = APIRouter()


@router.get("/summary")
def summary(con=Depends(db)) -> dict:
    matches, deliveries, first, last = con.execute(
        """
        SELECT COUNT(DISTINCT match_id), COUNT(*), MIN(match_date), MAX(match_date)
        FROM deliveries
        """
    ).fetchone()
    players = con.execute("SELECT COUNT(*) FROM players").fetchone()[0]
    competitions = [
        {"competition": r[0], "matches": r[1]}
        for r in con.execute(
            "SELECT competition, COUNT(*) FROM matches GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    ]
    return {
        "matches": matches,
        "deliveries": deliveries,
        "players": players,
        "first_match": str(first),
        "last_match": str(last),
        "competitions": competitions,
    }
