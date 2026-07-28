"""Strengths & weaknesses generator, league-normalized.

For each context (bowling kind/style, innings phase — plus video-derived
ball length/line and footwork once footage is processed) the player's strike
rate and dismissal rate are compared against the LEAGUE norm for that same
situation and format. Comparing "death overs" against the death-overs norm —
not against the player's own average — is what stops "scores fast but gets
out sometimes at the death" from being mislabeled a weakness: every claim
means "unusually good/bad *for that situation*".

Only the player's dominant format is analyzed (T20 and ODI rhythms differ
too much to pool), and only cells with >= MIN_N balls are considered, with a
sqrt(N) shrink so a 40-ball fluke can't outrank a 900-ball pattern.
"""

from __future__ import annotations

import math

MIN_N = 30
MIN_EFFECT = 0.10

BATTER_CONTEXTS = [
    "bowler_kind",
    "bowler_style",
    "phase",
    "length_bin",
    "line_bin",
    "footwork",
    "shot_type",
]
BOWLER_CONTEXTS = ["batter_hand", "phase", "length_bin", "line_bin"]

CONTEXT_PHRASES = {
    "bowler_kind": {"pace": "against fast bowling", "spin": "against spin"},
    "phase": {
        "powerplay": "in the powerplay (overs 1–6)",
        "middle": "in the middle overs",
        "death": "at the death (final overs)",
        "new_ball": "with the new ball",
        "old_ball": "with the old ball",
    },
    "batter_hand": {"R": "to right-handers", "L": "to left-handers"},
    "length_bin": {
        "yorker": "against yorkers",
        "full": "against full balls",
        "good": "on a good length",
        "short": "against short balls",
    },
    "line_bin": {
        "wide_off": "wide outside off stump",
        "off": "on the off-stump line",
        "middle": "on middle stump",
        "leg": "on the leg-stump line",
        "wide_leg": "down the leg side",
    },
    "footwork": {
        "front": "on the front foot",
        "back": "on the back foot",
        "advance": "coming down the pitch",
        "static": "when stuck on the crease",
    },
}

# per-process cache of league norms: (role, format, context) -> {ctx_value: (sr, out_rate)}
_league_cache: dict[tuple, dict] = {}


def _phrase(context: str, value: str) -> str:
    if context == "bowler_style":
        return f"against {value} bowling"
    if context == "shot_type":
        return f"playing the {value}"
    return CONTEXT_PHRASES.get(context, {}).get(value, f"{value} ({context.replace('_', ' ')})")


def _cells_sql(role: str, context: str, player_filter: bool) -> str:
    actor = "batter_id" if role == "batter" else "bowler_id"
    runs = "runs_batter" if role == "batter" else "runs_total"
    outs = (
        "COUNT(*) FILTER (outcome_class = 'W')"
        if role == "batter"
        else "COUNT(*) FILTER (outcome_class = 'W' AND wicket_kind NOT IN ('run out'))"
    )
    where_player = f"AND {actor} = ?" if player_filter else ""
    return f"""
        SELECT {context} AS ctx, COUNT(*) AS balls, SUM({runs}) AS runs, {outs} AS outs
        FROM deliveries
        WHERE outcome_class IS NOT NULL AND format = ? AND {context} IS NOT NULL {where_player}
        GROUP BY 1
    """


def _league_norms(con, role: str, fmt: str, context: str) -> dict[str, tuple[float, float]]:
    key = (role, fmt, context)
    if key not in _league_cache:
        rows = con.execute(_cells_sql(role, context, player_filter=False), [fmt]).fetchall()
        _league_cache[key] = {
            str(r[0]): (100.0 * (r[2] or 0) / r[1], 100.0 * r[3] / r[1])
            for r in rows
            if r[1] >= 500
        }
    return _league_cache[key]


def dominant_format(con, player_id: str, role: str) -> str | None:
    actor = "batter_id" if role == "batter" else "bowler_id"
    row = con.execute(
        f"""
        SELECT format FROM deliveries
        WHERE {actor} = ? AND outcome_class IS NOT NULL
        GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1
        """,
        [player_id],
    ).fetchone()
    return row[0] if row else None


def player_report(con, player_id: str, role: str, top: int = 4, fmt: str | None = None) -> dict:
    fmt = fmt or dominant_format(con, player_id, role)
    if fmt is None:
        return {"player_id": player_id, "role": role, "strengths": [], "weaknesses": [], "format": None}

    scored: list[dict] = []
    for context in BATTER_CONTEXTS if role == "batter" else BOWLER_CONTEXTS:
        try:
            cells = con.execute(
                _cells_sql(role, context, player_filter=True), [fmt, player_id]
            ).fetchall()
            norms = _league_norms(con, role, fmt, context)
        except Exception:
            continue  # context column may not exist yet (no video processed)
        for ctx, balls, runs, outs in cells:
            if balls < MIN_N or str(ctx) not in norms:
                continue
            league_sr, league_out = norms[str(ctx)]
            sr = 100.0 * (runs or 0) / balls
            out_rate = 100.0 * outs / balls
            sr_rel = sr / league_sr - 1.0 if league_sr else 0.0
            out_rel = out_rate / league_out - 1.0 if league_out else 0.0
            # batter: faster scoring good, more dismissals bad; bowler inverted
            raw = (sr_rel - 0.8 * out_rel) if role == "batter" else (-sr_rel + 0.8 * out_rel)
            if abs(raw) < MIN_EFFECT:
                continue
            shrink = math.sqrt(balls / (balls + 200.0))
            scored.append(
                {
                    "context": context,
                    "ctx": str(ctx),
                    "balls": balls,
                    "strike_rate": round(sr, 1),
                    "dismissal_rate": round(out_rate, 2),
                    "league_strike_rate": round(league_sr, 1),
                    "league_dismissal_rate": round(league_out, 2),
                    "sr_rel": sr_rel,
                    "out_rel": out_rel,
                    "score": raw * shrink,
                }
            )

    scored.sort(key=lambda c: c["score"], reverse=True)

    def balls_per_out(rate: float) -> str:
        return str(round(100 / rate)) if rate > 0 else "—"

    def sentence(c: dict, strength: bool) -> str:
        where = _phrase(c["context"], c["ctx"])
        sr_txt = f"{c['strike_rate']} runs per 100 balls (typical here: {c['league_strike_rate']})"
        out_txt = (
            f"out every {balls_per_out(c['dismissal_rate'])} balls "
            f"(typical: {balls_per_out(c['league_dismissal_rate'])})"
        )
        if role == "batter":
            driver_sr = abs(c["sr_rel"]) >= abs(c["out_rel"]) * 0.8
            if strength:
                verb = "Scores unusually fast" if driver_sr else "Hard to dismiss"
            else:
                verb = "Scores slowly" if driver_sr else "Falls too often"
        else:
            driver_sr = abs(c["sr_rel"]) >= abs(c["out_rel"]) * 0.8
            if strength:
                verb = "Squeezes the scoring" if driver_sr else "Takes wickets"
            else:
                verb = "Leaks runs" if driver_sr else "Rarely threatens"
        return f"{verb} {where} — {sr_txt}, {out_txt}. Based on {c['balls']:,} balls."

    strengths = [{**c, "sentence": sentence(c, True)} for c in scored[:top] if c["score"] > 0]
    weaknesses = [
        {**c, "sentence": sentence(c, False)} for c in reversed(scored[-top:]) if c["score"] < 0
    ]
    video_based = any(
        c["context"] in ("length_bin", "line_bin", "footwork") for c in strengths + weaknesses
    )
    return {
        "player_id": player_id,
        "role": role,
        "format": fmt,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "includes_video_evidence": video_based,
    }
