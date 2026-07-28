"""Empirical-Bayes league priors for small-sample entropy.

A Jeffreys prior (alpha=0.5 per class) says "before seeing a ball, all seven
outcomes are equally likely". That is false and expensively so: for a young
player with 40 balls of footage it drags the estimate toward uniform, which
reads as *maximum unpredictability* — precisely the wrong direction, and
precisely the players this app now exists to judge.

The fix is to make the prior the league itself. alpha = m * p_league puts m
pseudo-balls of "what a typical player does in this situation" behind every
cell, so a 40-ball profile is read as a deviation from the league norm rather
than as evidence in a vacuum. Reported alongside it is `shrinkage` =
m / (m + N): the share of the answer that came from the prior, so the UI can
say "mostly league average" instead of pretending to certainty.

Priors are per (source, format, role, context, context_value) and are built
once into Parquet, so the API, the worker and the snapshot job all read the
same numbers instead of each recomputing league aggregates per request.

Usage:
    python -m backend.entropy.priors
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backend import config
from backend.entropy.metrics import CONTEXTS, K, OUTCOME_CLASSES

# pseudo-balls of league evidence behind every cell. 30 is deliberately close
# to the old MIN_RELIABLE_N gate: at N=30 the estimate is half league / half
# player, which is about where a human analyst starts trusting a split.
DEFAULT_STRENGTH = 30.0

# context value used for the overall (context-free) prior for a role+format
MARGINAL_KEY = "__all__"

PRIORS_PARQUET = config.SNAPSHOTS_DIR / "league_priors.parquet"

SCHEMA_COLUMNS = ["source", "format", "role", "context", "context_value", "balls", *OUTCOME_CLASSES]


def prior_alpha(p_league, strength: float = DEFAULT_STRENGTH) -> np.ndarray:
    """Turn a league outcome distribution into Dirichlet pseudo-counts.

    Guards against zero-probability classes: a league cell that has never
    produced a 3 must not make a 3 impossible for this player, so every class
    keeps a floor of `strength / (100 * K)` pseudo-balls.
    """
    p = np.asarray(p_league, dtype=np.float64)
    total = p.sum()
    p = p / total if total > 0 else np.full(p.size, 1.0 / p.size)
    floor = strength / (100.0 * p.size)
    return np.maximum(strength * p, floor)


def shrinkage(n: float, strength: float = DEFAULT_STRENGTH) -> float:
    """Share of the posterior that came from the league rather than the player."""
    return float(strength / (strength + n)) if (strength + n) > 0 else 1.0


def _counts_sql(table: str, actor: str, context: str | None) -> str:
    """League-wide outcome counts, optionally split by a context column."""
    group = "format" if context is None else f"format, {context}"
    ctx_select = f"'{MARGINAL_KEY}'" if context is None else context
    ctx_filter = "" if context is None else f"AND {context} IS NOT NULL"
    return f"""
        SELECT format, {ctx_select} AS context_value, outcome_class, COUNT(*) AS n
        FROM {table}
        WHERE outcome_class IS NOT NULL AND {actor} IS NOT NULL {ctx_filter}
        GROUP BY {group}, outcome_class
    """


def _pivot(rows) -> dict[tuple[str, str], np.ndarray]:
    idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    out: dict[tuple[str, str], np.ndarray] = {}
    for fmt, ctx_value, outcome, n in rows:
        if outcome not in idx or fmt is None:
            continue
        vec = out.setdefault((str(fmt), str(ctx_value)), np.zeros(K, dtype=np.int64))
        vec[idx[outcome]] += n
    return out


def build(con, source: str = "cricsheet", table: str = "deliveries") -> pa.Table:
    """Build the league prior table for one delivery source."""
    rows: list[dict] = []
    for role, actor in (("batter", "batter_id"), ("bowler", "bowler_id")):
        contexts = [None] + [c for c, r in CONTEXTS.items() if r in (role, "both")]
        for context in contexts:
            try:
                fetched = con.execute(_counts_sql(table, actor, context)).fetchall()
            except Exception:
                # context column may not exist for this source yet (e.g. no
                # video processed, so no length_bin) -- skip, don't fail the build
                continue
            for (fmt, ctx_value), vec in _pivot(fetched).items():
                rows.append(
                    {
                        "source": source,
                        "format": fmt,
                        "role": role,
                        "context": context or MARGINAL_KEY,
                        "context_value": ctx_value,
                        "balls": int(vec.sum()),
                        **{c: int(v) for c, v in zip(OUTCOME_CLASSES, vec.tolist())},
                    }
                )
    return pa.Table.from_pylist(rows) if rows else pa.table({c: [] for c in SCHEMA_COLUMNS})


class LeaguePriors:
    """Loaded priors with lookup + graceful fallback up the specificity chain.

    Ask for (format, role, context, value); if that exact cell was never built
    or is too thin to be worth trusting, fall back to the role+format marginal,
    then to a uniform prior. A missing prior must never be an error — the
    video-native path starts with no league at all.
    """

    MIN_LEAGUE_BALLS = 500

    def __init__(self, table: pa.Table | None, built_at: str | None = None):
        self.built_at = built_at
        self._cells: dict[tuple[str, str, str, str, str], np.ndarray] = {}
        if table is None or table.num_rows == 0:
            return
        cols = table.to_pydict()
        counts = np.column_stack([np.asarray(cols[c], dtype=np.float64) for c in OUTCOME_CLASSES])
        for i in range(table.num_rows):
            if cols["balls"][i] < self.MIN_LEAGUE_BALLS:
                continue
            key = (
                cols["source"][i],
                cols["format"][i],
                cols["role"][i],
                cols["context"][i],
                cols["context_value"][i],
            )
            self._cells[key] = counts[i]

    @classmethod
    def load(cls, path: Path | None = None) -> LeaguePriors:
        path = Path(path or PRIORS_PARQUET)
        if not path.exists():
            return cls(None)
        built_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        return cls(pq.read_table(path), built_at=built_at)

    @property
    def available(self) -> bool:
        return bool(self._cells)

    def counts(
        self,
        fmt: str,
        role: str,
        context: str = MARGINAL_KEY,
        context_value: str = MARGINAL_KEY,
        source: str = "cricsheet",
    ) -> np.ndarray | None:
        """League counts for the most specific cell available, or None."""
        for key in (
            (source, fmt, role, context, context_value),
            (source, fmt, role, MARGINAL_KEY, MARGINAL_KEY),
        ):
            if key in self._cells:
                return self._cells[key]
        return None

    def alpha(
        self,
        fmt: str,
        role: str,
        context: str = MARGINAL_KEY,
        context_value: str = MARGINAL_KEY,
        source: str = "cricsheet",
        strength: float = DEFAULT_STRENGTH,
    ) -> np.ndarray:
        """Dirichlet pseudo-counts for a cell; Jeffreys if no league is known."""
        counts = self.counts(fmt, role, context, context_value, source)
        if counts is None:
            return np.full(K, 0.5)
        return prior_alpha(counts, strength)


def refresh() -> dict:
    """Rebuild league priors from every available delivery source."""
    from backend.app.db import duck

    config.ensure_dirs()
    con = duck.connect()
    tables = []
    for source, table in (("cricsheet", "deliveries"), ("video", "video_deliveries")):
        try:
            built = build(con, source=source, table=table)
        except Exception as exc:  # a source may not exist in this deployment
            print(f"  skipped {source}: {exc}")
            continue
        if built.num_rows:
            tables.append(built)
        print(f"  {source}: {built.num_rows} prior cells")

    combined = pa.concat_tables(tables) if tables else pa.table({c: [] for c in SCHEMA_COLUMNS})
    pq.write_table(combined, PRIORS_PARQUET)
    print(f"done: {combined.num_rows} cells -> {PRIORS_PARQUET}")
    return {"cells": combined.num_rows}


if __name__ == "__main__":
    refresh()
