"""Precompute league-wide entropy snapshots for the dashboard.

Per-player pages compute live (milliseconds), but cross-player views (the
predictability-vs-strike-rate quadrant, search enrichment) need every
player's entropy + bootstrap CI at once — that is worth materializing.

Snapshots are computed PER FORMAT (T20/ODI/Test): mixing formats would blend
different scoring rhythms into one meaningless number.

Usage:
    python -m backend.entropy.snapshots
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backend import config
from backend.app.db import duck
from backend.entropy import estimators as est
from backend.entropy.metrics import K, OUTCOME_CLASSES

MIN_BALLS = 60
N_BOOT = 500

Key = tuple[str, str]  # (player_id, format)


def _pivot_counts(rows) -> dict[Key, np.ndarray]:
    idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    out: dict[Key, np.ndarray] = {}
    for pid, fmt, outcome, n in rows:
        if outcome not in idx:
            continue
        vec = out.setdefault((pid, fmt), np.zeros(K, dtype=np.int64))
        vec[idx[outcome]] = n
    return out


def _mi_by_kind(con, role_col: str) -> dict[Key, float]:
    """I(bowler_kind ; outcome) per player+format, plugin estimator."""
    rows = con.execute(
        f"""
        SELECT {role_col}, format, bowler_kind, outcome_class, COUNT(*)
        FROM deliveries
        WHERE outcome_class IS NOT NULL AND bowler_kind IS NOT NULL
        GROUP BY 1, 2, 3, 4
        """
    ).fetchall()
    idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    kinds = {"pace": 0, "spin": 1}
    tables: dict[Key, np.ndarray] = {}
    for pid, fmt, kind, outcome, n in rows:
        if outcome not in idx or kind not in kinds:
            continue
        t = tables.setdefault((pid, fmt), np.zeros((2, K), dtype=np.int64))
        t[kinds[kind], idx[outcome]] = n
    return {k: est.mutual_information(t, "plugin") for k, t in tables.items()}


def build_batters(con) -> pa.Table:
    counts = _pivot_counts(
        con.execute(
            """
            SELECT batter_id, format, outcome_class, COUNT(*) FROM deliveries
            WHERE outcome_class IS NOT NULL GROUP BY 1, 2, 3
            """
        ).fetchall()
    )
    stats = {
        (r[0], r[1]): r
        for r in con.execute(
            """
            SELECT batter_id, format, SUM(runs_batter),
                   COUNT(*) FILTER (outcome_class = 'W'),
                   COUNT(DISTINCT match_id), MAX(match_date)
            FROM deliveries WHERE outcome_class IS NOT NULL GROUP BY 1, 2
            """
        ).fetchall()
    }
    names = dict(con.execute("SELECT player_id, name FROM players").fetchall())
    mi = _mi_by_kind(con, "batter_id")

    rows = []
    for key, vec in counts.items():
        pid, fmt = key
        n = int(vec.sum())
        if n < MIN_BALLS:
            continue
        _, _, runs, dismissals, matches, last_match = stats[key]
        h = est.entropy(vec, "miller_madow")
        lo, hi = est.bootstrap_ci(vec, "miller_madow", n_boot=N_BOOT)
        rows.append(
            {
                "player_id": pid,
                "format": fmt,
                "name": names.get(pid, pid),
                "balls": n,
                "runs": int(runs or 0),
                "dismissals": int(dismissals),
                "matches": int(matches),
                "last_match": str(last_match),
                "strike_rate": round(100.0 * (runs or 0) / n, 2),
                "average": round((runs or 0) / dismissals, 2) if dismissals else None,
                "entropy": h,
                "entropy_norm": est.normalized(h, K),
                "ci_lo": lo,
                "ci_hi": hi,
                "mi_vs_kind": mi.get(key, 0.0),
            }
        )
    return pa.Table.from_pylist(rows)


def build_bowlers(con) -> pa.Table:
    counts = _pivot_counts(
        con.execute(
            """
            SELECT bowler_id, format, outcome_class, COUNT(*) FROM deliveries
            WHERE outcome_class IS NOT NULL GROUP BY 1, 2, 3
            """
        ).fetchall()
    )
    stats = {
        (r[0], r[1]): r
        for r in con.execute(
            """
            SELECT bowler_id, format,
                   SUM(runs_total),
                   COUNT(*) FILTER (NOT is_wide AND (extras_type IS NULL OR extras_type NOT LIKE '%noballs%')),
                   COUNT(*) FILTER (outcome_class = 'W' AND wicket_kind NOT IN ('run out')),
                   COUNT(DISTINCT match_id)
            FROM deliveries GROUP BY 1, 2
            """
        ).fetchall()
    }
    meta = {
        r[0]: (r[1], r[2], r[3])
        for r in con.execute(
            "SELECT player_id, name, bowling_style, bowler_kind FROM players"
        ).fetchall()
    }

    rows = []
    for key, vec in counts.items():
        pid, fmt = key
        n = int(vec.sum())
        if n < MIN_BALLS:
            continue
        _, _, runs, legal, wickets, matches = stats[key]
        h = est.entropy(vec, "miller_madow")
        lo, hi = est.bootstrap_ci(vec, "miller_madow", n_boot=N_BOOT)
        name, style, kind = meta.get(pid, (pid, None, None))
        overs = (legal or 0) / 6.0
        rows.append(
            {
                "player_id": pid,
                "format": fmt,
                "name": name,
                "bowling_style": style,
                "bowler_kind": kind,
                "balls": n,
                "wickets": int(wickets),
                "matches": int(matches),
                "economy": round((runs or 0) / overs, 2) if overs else None,
                "conceded_entropy": h,
                "conceded_entropy_norm": est.normalized(h, K),
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
    return pa.Table.from_pylist(rows)


def refresh() -> dict:
    config.ensure_dirs()
    con = duck.connect()
    batters = build_batters(con)
    bowlers = build_bowlers(con)
    pq.write_table(batters, config.SNAPSHOTS_DIR / "snapshots_batters.parquet")
    pq.write_table(bowlers, config.SNAPSHOTS_DIR / "snapshots_bowlers.parquet")
    stats = {"batters": batters.num_rows, "bowlers": bowlers.num_rows}
    print(f"done: {stats} -> {config.SNAPSHOTS_DIR}")
    return stats


if __name__ == "__main__":
    refresh()
