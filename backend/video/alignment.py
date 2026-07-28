"""Align scoreboard-OCR delivery events with Cricsheet ball-by-ball records.

The join key is the legal-ball number within an innings (the overlay counter
counts legal balls, exactly like Cricsheet minus wides/no-balls). Every match
is then validated delivery-by-delivery: the OCR cumulative score must equal
Cricsheet's cumulative innings score at that ball. `align_conf` is the
fraction of surrounding checks that pass — downstream entropy queries can
filter on it, and the review UI sorts the doubtful ones first.
"""

from __future__ import annotations

from backend.video.segmentation.ocr_state import DeliveryEvent


def ocr_outcome_class(runs_delta: int, wkt_delta: int) -> str:
    """Outcome from the scoreboard alone — the fallback when footage has no
    Cricsheet match (age-group / domestic games are mostly not covered).

    Same alphabet as cricsheet.outcome_class {dot,1,2,3,4,6,W}, same folding
    of rare values (5 -> "4", 7+ -> "6"). Two approximations are inherent and
    unavoidable at the scoreboard level: the score delta includes byes and
    leg-byes (Cricsheet uses batter runs), and a non-striker run out cannot
    be told apart from the striker's wicket. Rows carrying these outcomes are
    marked outcome_source="ocr" so downstream consumers can weigh them.
    """
    if wkt_delta > 0:
        return "W"
    if runs_delta in (0, 1, 2, 3, 4, 6):
        return "dot" if runs_delta == 0 else str(runs_delta)
    return "4" if runs_delta == 5 else "6"


def infer_innings(events: list[DeliveryEvent]) -> list[int]:
    """Innings number per event when no Cricsheet match is identified.

    A new innings shows on the overlay as a hard reset: cumulative runs and
    the legal-ball counter both drop. Same heuristic as
    ocr_state.split_innings, which operates on raw readings instead.
    """
    out: list[int] = []
    innings = 1
    prev: DeliveryEvent | None = None
    for e in events:
        if (
            prev is not None
            and e.cum_runs < prev.cum_runs - 5
            and e.over * 6 + e.ball_legal < prev.over * 6 + prev.ball_legal - 5
        ):
            innings += 1
        out.append(innings)
        prev = e
    return out


def build_timeline(rows: list[dict]) -> list[dict]:
    """Add cumulative score and legal-ball index to ordered delivery dicts.

    Works on rows from DuckDB or directly from the Cricsheet parser — each
    row needs runs_total, is_wide, extras_type, is_wicket.
    """
    out = []
    cum_runs = cum_wkts = legal = 0
    for rec in rows:
        rec = dict(rec)
        rec["is_noball"] = bool(rec.get("extras_type") and "noballs" in rec["extras_type"])
        cum_runs += rec["runs_total"]
        cum_wkts += 1 if rec["is_wicket"] else 0
        if not rec["is_wide"] and not rec["is_noball"]:
            legal += 1
        rec.update(cum_runs=cum_runs, cum_wkts=cum_wkts, legal_after=legal)
        out.append(rec)
    return out


def innings_timeline(con, match_id: str, innings: int) -> list[dict]:
    """Cricsheet deliveries with cumulative score and legal-ball index."""
    cur = con.execute(
        """
        SELECT delivery_id, over, ball_in_over, batter_id, bowler_id,
               runs_total, runs_batter, is_wide, extras_type,
               is_wicket, outcome_class,
               bp.name AS batter, bw.name AS bowler
        FROM deliveries d
        LEFT JOIN players bp ON d.batter_id = bp.player_id
        LEFT JOIN players bw ON d.bowler_id = bw.player_id
        WHERE match_id = ? AND innings = ?
        ORDER BY over, ball_in_over
        """,
        [match_id, innings],
    )
    cols = [c[0] for c in cur.description]
    return build_timeline([dict(zip(cols, r)) for r in cur.fetchall()])


def align_innings(events: list[DeliveryEvent], timeline: list[dict]) -> list[dict]:
    """Match OCR events to the Cricsheet timeline by legal-ball index."""
    by_legal: dict[int, dict] = {}
    for rec in timeline:
        if not rec["is_wide"] and not rec["is_noball"]:
            by_legal[rec["legal_after"]] = rec

    aligned: list[dict] = []
    legal_events = [e for e in events if not e.is_extra_only]
    for e in legal_events:
        n = e.over * 6 + e.ball_legal
        rec = by_legal.get(n)
        row = {
            "t_score_change": e.t,
            "over": e.over,
            "ball_legal": e.ball_legal,
            "ocr_runs_delta": e.runs_delta,
            "ocr_cum_runs": e.cum_runs,
            "ocr_cum_wkts": e.cum_wkts,
            "delivery_id": None,
            "batter": None,
            "bowler": None,
            "outcome_class": ocr_outcome_class(e.runs_delta, e.wkt_delta),
            "outcome_source": "ocr",
            "runs_total": None,
            "align_conf": 0.0,
        }
        if rec is not None:
            checks = [
                e.cum_runs == rec["cum_runs"],
                e.cum_wkts == rec["cum_wkts"],
                # >= tolerates a preceding wide/no-ball folded into this event
                e.runs_delta >= rec["runs_total"],
            ]
            conf = sum(checks) / len(checks)
            row.update(
                delivery_id=rec["delivery_id"],
                batter=rec.get("batter") or rec.get("batter_id"),
                bowler=rec.get("bowler") or rec.get("bowler_id"),
                outcome_class=rec["outcome_class"],
                outcome_source="cricsheet",
                runs_total=rec["runs_total"],
                align_conf=round(conf, 3),
            )
        aligned.append(row)
    return aligned


def best_innings_alignment(con, match_id: str, events: list[DeliveryEvent]) -> tuple[int, list[dict]]:
    """Try both innings, keep whichever validates better."""
    best: tuple[int, list[dict], float] = (1, [], -1.0)
    for innings in (1, 2):
        timeline = innings_timeline(con, match_id, innings)
        if not timeline:
            continue
        aligned = align_innings(events, timeline)
        if not aligned:
            continue
        score = sum(a["align_conf"] for a in aligned) / len(aligned)
        if score > best[2]:
            best = (innings, aligned, score)
    return best[0], best[1]


def align_mixed(con, match_id: str, events: list[DeliveryEvent]) -> list[dict]:
    """Per-event innings resolution for highlights that span both innings.

    A highlights reel interleaves innings; over.ball alone is ambiguous
    (each innings has its own 5.3), but the cumulative score is not. Each
    event is checked against both innings' timelines and assigned to the one
    where its score validates best.
    """
    timelines = {inn: innings_timeline(con, match_id, inn) for inn in (1, 2)}
    per_innings = {
        inn: align_innings(events, tl) for inn, tl in timelines.items() if tl
    }
    if not per_innings:
        return []
    innings_list = sorted(per_innings)
    merged: list[dict] = []
    for idx in range(len(next(iter(per_innings.values())))):
        candidates = [
            {**per_innings[inn][idx], "innings": inn} for inn in innings_list
        ]
        merged.append(max(candidates, key=lambda c: c["align_conf"]))
    return merged


def guess_match(con, events: list[DeliveryEvent], competition: str | None = None) -> str | None:
    """If the user didn't pick a match, find the one whose innings timeline
    matches the OCR (cum_runs at legal-ball) best. Cheap: compare at up to 20
    sampled events against every candidate innings."""
    legal = [e for e in events if not e.is_extra_only]
    if len(legal) < 6:
        return None
    sample = legal[:: max(1, len(legal) // 20)][:20]
    where = "TRUE" if not competition else "competition = ?"
    params = [] if not competition else [competition]
    rows = con.execute(
        f"""
        WITH cum AS (
          SELECT match_id, innings,
                 SUM(runs_total) OVER w AS cum_runs,
                 SUM(CASE WHEN NOT is_wide AND (extras_type IS NULL OR extras_type NOT LIKE '%noballs%')
                     THEN 1 ELSE 0 END) OVER w AS legal_after
          FROM deliveries WHERE {where}
          WINDOW w AS (PARTITION BY match_id, innings ORDER BY over, ball_in_over
                       ROWS UNBOUNDED PRECEDING)
        )
        SELECT match_id, legal_after, cum_runs FROM cum
        """,
        params,
    ).fetchall()
    lookup: dict[tuple[str, int], set[int]] = {}
    for match_id, legal_after, cum_runs in rows:
        lookup.setdefault((match_id, legal_after), set()).add(cum_runs)

    scores: dict[str, int] = {}
    match_ids = {m for m, _ in lookup}
    for m in match_ids:
        scores[m] = sum(
            1 for e in sample if e.cum_runs in lookup.get((m, e.over * 6 + e.ball_legal), set())
        )
    if not scores:
        return None
    best = max(scores, key=lambda m: scores[m])
    return best if scores[best] >= max(4, len(sample) // 2) else None
