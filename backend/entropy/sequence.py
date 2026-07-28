"""Order-aware predictability: what the marginal entropy cannot see.

Marginal entropy is invariant to shuffling. A batter who plays
dot-dot-dot-four-dot-dot-dot-four scores identically to one whose outcomes
arrive in random order, yet only one of them can be bowled to with a plan.
Sequence structure is the thing an opposition analyst actually exploits, and
v1 measured none of it (`markov_entropy_rate` existed but nothing called it).

Two numbers come out of here:

  entropy_rate         H(ball | previous ball) -- residual uncertainty once
                       you know what just happened. Low = patterned.
  predictability_gain  H(ball) - H(ball | previous ball) = I(ball; previous),
                       i.e. how many bits the last ball tells you about the
                       next one.

`predictability_gain` is a mutual information over a 7x7 transition table, so
it carries the same upward bias that made v1's matchup numbers meaningless
(~26/N bits of pure noise). It is therefore reported through the permutation
null in `estimators.mi_with_null`, never raw.

**Segmentation matters.** Balls are only consecutive if the same player was
involved with nothing in between: for a batter that means consecutive balls
faced within one innings, for a bowler consecutive balls within one of their
overs. Pairing across an innings break, or across the other bowler's over,
manufactures transitions that never happened.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from backend.entropy import estimators as est
from backend.entropy.metrics import K, OUTCOME_CLASSES, _role_filter

# below this many adjacent pairs, a transition matrix over 49 cells is noise
MIN_PAIRS = 120

# marginal H and the conditional rate are reported side by side, so they share
# one estimator; `dirichlet` also lets the league prior reach the thin rows of
# a transition matrix. The bias-corrected gap is `predictability_gain`, which
# comes from the permutation null instead of subtracting these two.
SEQ_ESTIMATOR = "dirichlet"


def transition_counts(segments: Sequence[Sequence[int]], k: int = K) -> np.ndarray:
    """(k, k) counts of previous-outcome -> next-outcome within each segment.

    Segments are independent runs of genuinely consecutive balls; no pair is
    formed across a segment boundary.
    """
    t = np.zeros((k, k), dtype=np.int64)
    for seg in segments:
        arr = np.asarray(seg, dtype=np.int64)
        if arr.size < 2:
            continue
        np.add.at(t, (arr[:-1], arr[1:]), 1)
    return t


def n_pairs(segments: Sequence[Sequence[int]]) -> int:
    return sum(max(0, len(s) - 1) for s in segments)


def repeat_rate(segments: Sequence[Sequence[int]]) -> float | None:
    """P(this ball ends the same way as the last one). Plain-language companion
    to the entropy rate, for the coach who does not want bits."""
    t = transition_counts(segments)
    total = t.sum()
    return float(np.trace(t) / total) if total else None


def dot_run_entropy(segments: Sequence[Sequence[int]], dot_index: int = 0) -> dict:
    """Entropy of how long this player's dot-ball runs last.

    A batter who always breaks a squeeze on exactly the third dot is
    exploitable in a way no marginal statistic reveals. Run lengths are
    bucketed 1, 2, 3, 4, 5, 6+ so the alphabet stays fixed across players.
    """
    buckets = np.zeros(6, dtype=np.int64)
    for seg in segments:
        run = 0
        for outcome in list(seg) + [None]:  # sentinel closes a trailing run
            if outcome == dot_index:
                run += 1
                continue
            if run:
                buckets[min(run, 6) - 1] += 1
            run = 0

    total = int(buckets.sum())
    if total == 0:
        return {"value": None, "value_norm": None, "n_runs": 0, "counts": buckets.tolist()}
    h = est.clip_to_alphabet(est.entropy(buckets, "grassberger"), buckets.size)
    return {
        "value": h,
        "value_norm": est.normalized(h, buckets.size),
        "n_runs": total,
        "mean_run": float((np.arange(1, 7) @ buckets) / total),
        "counts": buckets.tolist(),
    }


def sequence_metrics(
    segments: Sequence[Sequence[int]],
    alpha=est.DEFAULT_ALPHA,
    n_perm: int = 300,
    seed: int = 0,
) -> dict:
    """Full order-aware bundle for one player's segmented outcome stream."""
    pairs = n_pairs(segments)
    flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in segments]) if segments else None
    marginal = np.bincount(flat, minlength=K) if flat is not None and flat.size else np.zeros(K)

    base = {
        "n_balls": int(marginal.sum()),
        "n_pairs": pairs,
        "n_segments": sum(1 for s in segments if len(s) >= 2),
        "marginal_entropy": None,
        "entropy_rate": None,
        "entropy_rate_norm": None,
        "predictability_gain": None,
        "predictability_p_value": None,
        "patterned": None,
        "repeat_rate": repeat_rate(segments),
        "dot_runs": dot_run_entropy(segments),
        "note": None,
    }
    if pairs < MIN_PAIRS:
        base["note"] = (
            f"only {pairs} back-to-back balls on record — "
            f"{MIN_PAIRS} needed before sequence patterns mean anything"
        )
        return base

    t = transition_counts(segments)
    # one call for both, so H(ball) >= H(ball | previous) always holds
    h_marginal, rate = est.mixture_entropy_pair(t, SEQ_ESTIMATOR, alpha)
    h_marginal, rate = est.clip_to_alphabet(h_marginal, K), est.clip_to_alphabet(rate, K)
    mi = est.mi_with_null(t, estimator="miller_madow", n_perm=n_perm, seed=seed)

    base.update(
        {
            "marginal_entropy": h_marginal,
            "marginal_entropy_norm": est.normalized(h_marginal, K),
            "entropy_rate": rate,
            "entropy_rate_norm": est.normalized(rate, K),
            # excess over the permutation null, so table size can't fake structure
            "predictability_gain": mi["mi_excess"],
            "predictability_p_value": mi["p_value"],
            "patterned": bool(mi["p_value"] < 0.05 and mi["mi_excess"] > 0.005),
            "transitions": t.tolist(),
            "outcome_classes": list(OUTCOME_CLASSES),
        }
    )
    return base


# ---------------------------------------------------------------------------
# DuckDB bridge
# ---------------------------------------------------------------------------

def segments_from_rows(rows, role: str) -> list[list[int]]:
    """Group ordered (match_id, innings, over, outcome_class) rows into runs of
    genuinely consecutive balls for this player.

    Batter: one segment per innings. Bowler: one segment per over, because the
    balls between their overs were not theirs.
    """
    idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    segments: list[list[int]] = []
    current: list[int] = []
    prev_key = None
    for match_id, innings, over, outcome in rows:
        if outcome not in idx:
            continue
        key = (match_id, innings) if role == "batter" else (match_id, innings, over)
        if key != prev_key:
            if len(current) >= 2:
                segments.append(current)
            current = []
            prev_key = key
        current.append(idx[outcome])
    if len(current) >= 2:
        segments.append(current)
    return segments


def player_sequence(
    con,
    player_id: str,
    role: str = "batter",
    table: str = "deliveries",
    alpha=est.DEFAULT_ALPHA,
    n_perm: int = 300,
) -> dict:
    """Sequence metrics for one player, straight off a deliveries view."""
    rows = con.execute(
        f"""
        SELECT match_id, innings, over, outcome_class
        FROM {table}
        WHERE {_role_filter(role)} AND outcome_class IS NOT NULL
        ORDER BY match_date, match_id, innings, over, ball_in_over
        """,
        [player_id],
    ).fetchall()
    result = sequence_metrics(segments_from_rows(rows, role), alpha=alpha, n_perm=n_perm)
    return {"player_id": player_id, "role": role, **result}
