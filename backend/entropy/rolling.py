"""Rolling form curves: trailing-window entropy stepped per innings.

The window is measured in balls faced/bowled (default 120 ≈ 3-5 T20
innings), evaluated once per innings so the curve steps at match cadence
rather than jittering per ball.
"""

from __future__ import annotations

import numpy as np

from backend.entropy import estimators as est
from backend.entropy.metrics import K, OUTCOME_CLASSES, _role_filter

DEFAULT_WINDOW = 120


def rolling_entropy(
    con,
    player_id: str,
    role: str = "batter",
    window: int = DEFAULT_WINDOW,
    estimator: str = "miller_madow",
) -> list[dict]:
    rows = con.execute(
        f"""
        SELECT match_id, match_date, innings, outcome_class, runs_batter
        FROM deliveries
        WHERE {_role_filter(role)} AND outcome_class IS NOT NULL
        ORDER BY match_date, match_id, innings, over, ball_in_over
        """,
        [player_id],
    ).fetchall()
    if not rows:
        return []

    idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    outcomes = np.array([idx[r[3]] for r in rows], dtype=np.int64)
    runs = np.array([r[4] for r in rows], dtype=np.float64)

    # last delivery index of each innings
    boundaries: list[int] = []
    prev_key = None
    for i, r in enumerate(rows):
        key = (r[0], r[2])
        if prev_key is not None and key != prev_key:
            boundaries.append(i - 1)
        prev_key = key
    boundaries.append(len(rows) - 1)

    points = []
    for b in boundaries:
        lo = max(0, b + 1 - window)
        seg = outcomes[lo : b + 1]
        counts = np.bincount(seg, minlength=K)
        h = est.entropy(counts, estimator)
        points.append(
            {
                "match_id": rows[b][0],
                "date": str(rows[b][1]),
                "n": int(len(seg)),
                "value": h,
                "value_norm": est.normalized(h, K),
                "strike_rate": round(100.0 * float(runs[lo : b + 1].mean()), 1),
            }
        )
    return points
