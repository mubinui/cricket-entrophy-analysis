from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.app.api.deps import db
from backend.entropy import estimators as est
from backend.entropy import metrics

router = APIRouter()


def _style_cells(con, batter_id: str, source: str, league) -> list[dict]:
    table_name = metrics.resolve_source(source)
    rows = con.execute(
        f"""
        SELECT bowler_style, outcome_class, COUNT(*), SUM(runs_batter), ANY_VALUE(format)
        FROM {table_name}
        WHERE batter_id = ? AND outcome_class IS NOT NULL AND bowler_style IS NOT NULL
        GROUP BY 1, 2
        """,
        [batter_id],
    ).fetchall()
    idx = {c: i for i, c in enumerate(metrics.OUTCOME_CLASSES)}
    counts: dict[str, np.ndarray] = {}
    runs: dict[str, int] = {}
    fmts: dict[str, str] = {}
    for style, outcome, n, r, fmt in rows:
        vec = counts.setdefault(style, np.zeros(metrics.K, dtype=np.int64))
        vec[idx[outcome]] = n
        runs[style] = runs.get(style, 0) + int(r or 0)
        fmts.setdefault(style, fmt)

    cells = []
    for style, vec in sorted(counts.items(), key=lambda kv: -int(kv[1].sum())):
        alpha = None
        if league is not None and fmts.get(style):
            alpha = league.alpha(fmts[style], "batter", "bowler_style", style, source=source)
        c = metrics.cell(vec, alpha)
        n = c["n"]
        dismissals = int(vec[idx["W"]])
        cells.append(
            {
                "context": style,
                **c,
                "strike_rate": round(100.0 * runs[style] / n, 1) if n else None,
                "dismissals": dismissals,
                "average": round(runs[style] / dismissals, 1) if dismissals else None,
            }
        )
    return cells


@router.get("/matrix")
def matrix(
    batter_id: str,
    source: str = Query("cricsheet", pattern="^(cricsheet|video|all)$"),
    request: Request = None,
    con=Depends(db),
) -> dict:
    """Batter vs bowler-style matchup cells + how exploitable the split is.

    `mutual_information_excess` is the number to trust. Bowling styles run to
    ~20 levels, where raw MI reads ~0.09 bits on data with no association at
    all — that phantom signal is what v1 reported and labelled "large".
    """
    league = getattr(request.app.state, "league_priors", None) if request else None
    cells = _style_cells(con, batter_id, source, league)
    if not cells:
        raise HTTPException(404, f"no deliveries for batter {batter_id}")
    table = np.vstack([[c["counts"][cls] for cls in metrics.OUTCOME_CLASSES] for c in cells])
    mi = est.mi_with_null(table, estimator=metrics.PROFILE_ESTIMATOR, n_perm=300)
    return {
        "batter_id": batter_id,
        "source": source,
        "outcome_classes": metrics.OUTCOME_CLASSES,
        "cells": cells,
        "mutual_information": mi["value"],
        "mutual_information_norm": est.normalized(mi["value"], metrics.K),
        "mutual_information_excess": mi["mi_excess"],
        "mutual_information_null": mi["null_mean"],
        "mutual_information_p": mi["p_value"],
        "significant": bool(mi["p_value"] < 0.05 and mi["mi_excess"] > 0.002),
    }


@router.get("/h2h")
def head_to_head(
    batter_id: str,
    bowler_id: str,
    source: str = Query("cricsheet", pattern="^(cricsheet|video|all)$"),
    request: Request = None,
    con=Depends(db),
) -> dict:
    table_name = metrics.resolve_source(source)
    rows = con.execute(
        f"""
        SELECT outcome_class, COUNT(*), SUM(runs_batter), ANY_VALUE(format)
        FROM {table_name}
        WHERE batter_id = ? AND bowler_id = ? AND outcome_class IS NOT NULL
        GROUP BY 1
        """,
        [batter_id, bowler_id],
    ).fetchall()
    if not rows:
        raise HTTPException(404, "these players have not faced each other in the data")
    idx = {c: i for i, c in enumerate(metrics.OUTCOME_CLASSES)}
    vec = np.zeros(metrics.K, dtype=np.int64)
    runs = 0
    fmt = None
    for outcome, n, r, row_fmt in rows:
        vec[idx[outcome]] = n
        runs += int(r or 0)
        fmt = fmt or row_fmt
    # head-to-head cells are tiny by nature, so the league prior matters most here
    league = getattr(request.app.state, "league_priors", None) if request else None
    alpha = league.alpha(fmt, "batter", source=source) if (league and fmt) else None
    c = metrics.cell(vec, alpha)
    matches = con.execute(
        f"SELECT COUNT(DISTINCT match_id) FROM {table_name} WHERE batter_id=? AND bowler_id=?",
        [batter_id, bowler_id],
    ).fetchone()[0]
    return {
        "batter_id": batter_id,
        "bowler_id": bowler_id,
        **c,
        "runs": runs,
        "strike_rate": round(100.0 * runs / c["n"], 1) if c["n"] else None,
        "dismissals": int(vec[idx["W"]]),
        "matches": matches,
    }
