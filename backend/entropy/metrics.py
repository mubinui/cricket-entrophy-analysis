"""Named entropy metrics over a deliveries view.

Bridges DuckDB (count queries) and the estimators (pure functions on count
vectors). Context columns and source tables are whitelisted — they arrive
from API query params and are interpolated into SQL.

v2 changes what a reported cell means:

* the point estimate is a Dirichlet posterior mean under an empirical-Bayes
  **league prior**, not a Jeffreys one, so a 40-ball profile is read as a
  deviation from the league instead of evidence in a vacuum;
* uncertainty is a **credible interval** over the true entropy rather than a
  bootstrap of a biased statistic, and every cell carries `shrinkage` so the
  UI can say how much of the answer came from the league;
* association is reported as `mi_excess` over a permutation null, because raw
  MI over many context levels is mostly bias (see test_calibration.py);
* `value_rao_norm` adds a value-aware companion: Shannon cannot tell a
  dot/six alternator from a 1/2 alternator, and only one of those wins games.
"""

from __future__ import annotations

import numpy as np

from backend.entropy import estimators as est

OUTCOME_CLASSES = ["dot", "1", "2", "3", "4", "6", "W"]
K = len(OUTCOME_CLASSES)

# context column -> role(s) it makes sense for
CONTEXTS = {
    "bowler_kind": "batter",
    "bowler_style": "batter",
    "batter_hand": "bowler",
    "phase": "both",
    "season": "both",
    "format": "both",
    "competition": "both",
    # video-derived (NULL until footage is processed)
    "length_bin": "both",
    "line_bin": "both",
    "footwork": "batter",
    "swing": "batter",
    "shot_type": "batter",
}

# delivery sources. Cricsheet is the default so existing behaviour is
# unchanged; "video" profiles players who appear only in uploaded footage,
# which is the entire point of the coach's-selection pivot.
SOURCES = {
    "cricsheet": "deliveries",
    "video": "video_deliveries",
    "all": "deliveries_all",
}

MIN_RELIABLE_N = 30

# Runs a ball is worth, for the value-aware (Rao) companion metric. The
# wicket cost is negative and roughly the runs a T20 team forfeits by losing
# one wicket; it is what makes dot-vs-six read differently from 1-vs-2.
OUTCOME_VALUES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, -3.5])
OUTCOME_DISTANCE = np.abs(np.subtract.outer(OUTCOME_VALUES, OUTCOME_VALUES))
RAO_MAX = est.rao_max(OUTCOME_DISTANCE)

# Conditional metrics default to the Dirichlet estimator (stable on small
# cells); marginal profile entropy uses Miller-Madow. Kept for the legacy
# `metric_result` path; v2 cells go through the posterior instead.
MARGINAL_ESTIMATOR = "miller_madow"
CONDITIONAL_ESTIMATOR = "dirichlet"

# one estimator for every number shown together, so H - H(.|C) == MI holds
PROFILE_ESTIMATOR = "miller_madow"


def resolve_source(source: str) -> str:
    """Whitelist a delivery source name to a view name."""
    if source not in SOURCES:
        raise ValueError(f"unknown source: {source!r}; one of {list(SOURCES)}")
    return SOURCES[source]


def _role_filter(role: str) -> str:
    if role == "batter":
        return "batter_id = ?"
    if role == "bowler":
        return "bowler_id = ?"
    raise ValueError(f"unknown role: {role!r}")


def _counts_from_pairs(pairs) -> np.ndarray:
    vec = np.zeros(K, dtype=np.int64)
    idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    for outcome, n in pairs:
        if outcome in idx:
            vec[idx[outcome]] = n
    return vec


def outcome_counts(
    con, player_id: str, role: str = "batter", source: str = "cricsheet", fmt: str | None = None
) -> np.ndarray:
    """Marginal outcome count vector for one player."""
    table = resolve_source(source)
    fmt_filter = "AND format = ?" if fmt else ""
    params = [player_id] + ([fmt] if fmt else [])
    rows = con.execute(
        f"""
        SELECT outcome_class, COUNT(*) FROM {table}
        WHERE {_role_filter(role)} AND outcome_class IS NOT NULL {fmt_filter}
        GROUP BY 1
        """,
        params,
    ).fetchall()
    return _counts_from_pairs(rows)


def outcome_counts_by(
    con,
    player_id: str,
    role: str,
    by: str,
    source: str = "cricsheet",
    fmt: str | None = None,
) -> dict[str, np.ndarray]:
    """Outcome count vectors grouped by a whitelisted context column."""
    if by not in CONTEXTS:
        raise ValueError(f"unknown context: {by!r}")
    table = resolve_source(source)
    fmt_filter = "AND format = ?" if fmt else ""
    params = [player_id] + ([fmt] if fmt else [])
    rows = con.execute(
        f"""
        SELECT {by}, outcome_class, COUNT(*) FROM {table}
        WHERE {_role_filter(role)} AND outcome_class IS NOT NULL AND {by} IS NOT NULL
              {fmt_filter}
        GROUP BY 1, 2 ORDER BY 1
        """,
        params,
    ).fetchall()
    groups: dict[str, list] = {}
    for ctx, outcome, n in rows:
        groups.setdefault(str(ctx), []).append((outcome, n))
    return {ctx: _counts_from_pairs(pairs) for ctx, pairs in groups.items()}


def outcome_counts_by_pair(
    con,
    player_id: str,
    role: str,
    by: str,
    given: str,
    source: str = "cricsheet",
    fmt: str | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Counts grouped by (conditioning value, context value).

    Feeds conditional mutual information: I(outcome; bowling type | phase)
    separates "cannot play spin" from "bats when spin is on".
    """
    for col in (by, given):
        if col not in CONTEXTS:
            raise ValueError(f"unknown context: {col!r}")
    table = resolve_source(source)
    fmt_filter = "AND format = ?" if fmt else ""
    params = [player_id] + ([fmt] if fmt else [])
    rows = con.execute(
        f"""
        SELECT {given}, {by}, outcome_class, COUNT(*) FROM {table}
        WHERE {_role_filter(role)} AND outcome_class IS NOT NULL
              AND {by} IS NOT NULL AND {given} IS NOT NULL {fmt_filter}
        GROUP BY 1, 2, 3
        """,
        params,
    ).fetchall()
    groups: dict[tuple[str, str], list] = {}
    for z, ctx, outcome, n in rows:
        groups.setdefault((str(z), str(ctx)), []).append((outcome, n))
    return {key: _counts_from_pairs(pairs) for key, pairs in groups.items()}


def cell(counts: np.ndarray, alpha=None, n_draws: int = 1200, seed: int = 0) -> dict:
    """Reporting bundle for one count vector.

    `alpha` is the Dirichlet prior: pass `priors.LeaguePriors.alpha(...)` to
    get league-informed shrinkage, or leave it None for Jeffreys. The
    returned `shrinkage` says what fraction of the answer the prior supplied,
    and `confidence` is its complement — a continuous replacement for the old
    hard N >= 30 `reliable` cliff, which is kept for compatibility.
    """
    counts = np.asarray(counts)
    alpha = est.DEFAULT_ALPHA if alpha is None else alpha
    post = est.posterior_entropy(counts, alpha=alpha, n_draws=n_draws, seed=seed)
    n = post["n"]
    value = est.clip_to_alphabet(post["mean"], K)
    rao = est.rao_quadratic_entropy(counts, OUTCOME_DISTANCE)
    return {
        "value": value,
        "value_norm": est.normalized(value, K),
        "n": n,
        "k": K,
        "ci_lo": est.clip_to_alphabet(post["ci_lo"], K),
        "ci_hi": est.clip_to_alphabet(post["ci_hi"], K),
        "sd": post["sd"],
        "shrinkage": post["shrinkage"],
        "confidence": 1.0 - post["shrinkage"],
        "value_rao": rao,
        "value_rao_norm": rao / RAO_MAX if RAO_MAX else 0.0,
        "estimator": "posterior",
        "reliable": n >= MIN_RELIABLE_N,
        "counts": {c: int(v) for c, v in zip(OUTCOME_CLASSES, counts.tolist())},
    }


def entropy_profile(
    con,
    player_id: str,
    role: str,
    by: str,
    source: str = "cricsheet",
    fmt: str | None = None,
    league=None,
    given: str | None = None,
    n_perm: int = 300,
) -> dict:
    """Marginal entropy, per-context cells, and the context's real effect.

    Every entropy number here comes from one estimator, so
    `marginal - conditional_entropy == mutual_information` holds exactly;
    v1 mixed plugin and Dirichlet and the three disagreed.

    The headline association is `mutual_information_excess` — MI above what
    a table of this shape and size produces on independent data. Raw MI is
    still returned, clearly labelled, because it is what v1 reported.
    """
    marginal_counts = outcome_counts(con, player_id, role, source, fmt)
    by_ctx = outcome_counts_by(con, player_id, role, by, source, fmt)

    def alpha_for(context_value: str | None = None):
        if league is None or fmt is None:
            return None
        if context_value is None:
            return league.alpha(fmt, role, source=source)
        return league.alpha(fmt, role, by, context_value, source=source)

    table = np.vstack(list(by_ctx.values())) if by_ctx else np.zeros((1, K))
    h_marginal, h_cond = est.mixture_entropy_pair(table, PROFILE_ESTIMATOR)
    mi = est.mi_with_null(table, estimator=PROFILE_ESTIMATOR, n_perm=n_perm)

    result = {
        "player_id": player_id,
        "role": role,
        "by": by,
        "source": source,
        "format": fmt,
        "marginal": cell(marginal_counts, alpha_for()),
        "cells": {ctx: cell(v, alpha_for(ctx)) for ctx, v in by_ctx.items()},
        "conditional_entropy": est.clip_to_alphabet(h_cond, K),
        "context_free_entropy": est.clip_to_alphabet(h_marginal, K),
        "mutual_information": mi["value"],
        "mutual_information_norm": est.normalized(mi["value"], K),
        "mutual_information_excess": mi["mi_excess"],
        "mutual_information_null": mi["null_mean"],
        "mutual_information_p": mi["p_value"],
        "significant": bool(mi["p_value"] < 0.05 and mi["mi_excess"] > 0.002),
        "estimator": PROFILE_ESTIMATOR,
    }

    if given:
        pairs = outcome_counts_by_pair(con, player_id, role, by, given, source, fmt)
        z_values = sorted({z for z, _ in pairs})
        ctx_values = sorted({c for _, c in pairs})
        cube = np.zeros((len(z_values), len(ctx_values), K))
        for (z, c), vec in pairs.items():
            cube[z_values.index(z), ctx_values.index(c)] = vec
        result["given"] = given
        result["conditional_mutual_information"] = est.conditional_mutual_information(
            cube, PROFILE_ESTIMATOR
        )
    return result


def batting_summary(con, player_id: str, source: str = "cricsheet") -> dict | None:
    row = con.execute(
        f"""
        SELECT COUNT(*) FILTER (outcome_class IS NOT NULL) AS balls,
               SUM(runs_batter) AS runs,
               COUNT(*) FILTER (outcome_class = 'W') AS dismissals,
               COUNT(DISTINCT match_id) AS matches,
               MIN(match_date) AS first_match, MAX(match_date) AS last_match
        FROM {resolve_source(source)} WHERE batter_id = ?
        """,
        [player_id],
    ).fetchone()
    balls, runs, dismissals, matches, first, last = row
    if not balls:
        return None
    return {
        "balls": balls,
        "runs": int(runs or 0),
        "dismissals": dismissals,
        "matches": matches,
        "strike_rate": round(100.0 * (runs or 0) / balls, 2),
        "average": round((runs or 0) / dismissals, 2) if dismissals else None,
        "first_match": str(first),
        "last_match": str(last),
    }


def bowling_summary(con, player_id: str, source: str = "cricsheet") -> dict | None:
    row = con.execute(
        f"""
        SELECT COUNT(*) FILTER (NOT is_wide AND (extras_type IS NULL OR extras_type NOT LIKE '%noballs%')) AS legal_balls,
               COUNT(*) AS deliveries,
               SUM(runs_total) AS runs_conceded,
               COUNT(*) FILTER (outcome_class = 'W' AND wicket_kind NOT IN ('run out')) AS wickets,
               COUNT(DISTINCT match_id) AS matches
        FROM {resolve_source(source)} WHERE bowler_id = ?
        """,
        [player_id],
    ).fetchone()
    legal_balls, deliveries, runs, wickets, matches = row
    if not deliveries or deliveries < 1:
        return None
    overs = (legal_balls or 0) / 6.0
    return {
        "balls": legal_balls,
        "deliveries": deliveries,
        "runs_conceded": int(runs or 0),
        "wickets": wickets,
        "matches": matches,
        "economy": round((runs or 0) / overs, 2) if overs else None,
        "bowling_strike_rate": round((legal_balls or 0) / wickets, 1) if wickets else None,
    }
