"""Per-video processing pipeline: normalize -> OCR -> align -> clips.

Each stage checkpoints its output as a file in the video directory and is
skipped on re-run if the output already exists, so a failed run resumes where
it stopped. Stage progress lands in status.json, which the API polls.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.db import duck
from backend.video import ingest, store
from backend.video.segmentation import ocr_state
from backend.video import alignment

CLIP_BEFORE = 10.0  # scoreboard updates AFTER the ball; clip reaches back to the delivery
CLIP_AFTER = 3.0


def _stage_normalize(video_id: str, d: Path) -> Path:
    mezz = d / "mezzanine.mp4"
    if mezz.exists():
        store.update_stage(video_id, "normalize", "done", 100, "cached")
        return mezz
    src = d / "source.mp4"
    store.update_stage(video_id, "normalize", "running", 0)
    ingest.normalize(
        src, mezz, progress=lambda p: store.update_stage(video_id, "normalize", "running", p)
    )
    store.update_stage(video_id, "normalize", "done", 100)
    return mezz


def _stage_ocr(video_id: str, d: Path, mezz: Path) -> list[ocr_state.DeliveryEvent]:
    out = d / "ocr_states.json"
    if out.exists():
        events = [ocr_state.DeliveryEvent(**e) for e in json.loads(out.read_text())]
        store.update_stage(video_id, "ocr", "done", 100, f"cached: {len(events)} deliveries")
        return events
    store.update_stage(video_id, "ocr", "running", 0, "reading scoreboard")
    readings = ocr_state.sample_readings(
        mezz, progress=lambda p: store.update_stage(video_id, "ocr", "running", p, "reading scoreboard")
    )
    stable = ocr_state.debounce(readings)
    events = ocr_state.delivery_events(stable)
    out.write_text(json.dumps(ocr_state.events_to_json(events), indent=1))
    store.update_stage(
        video_id, "ocr", "done", 100, f"{len(readings)} readings -> {len(events)} deliveries"
    )
    return events


def _stage_align(video_id: str, events: list[ocr_state.DeliveryEvent]) -> list[dict]:
    status = store.read_status(video_id) or {}
    store.update_stage(video_id, "align", "running", 10)
    con = duck.connect()
    match_id = status.get("match_id")
    if not match_id:
        match_id = alignment.guess_match(con, events)
        if match_id:
            status["match_id"] = match_id
            status["match_id_guessed"] = True
            store.write_status(video_id, status)
    if not match_id:
        # video-native path: age-group/domestic footage is mostly not in
        # Cricsheet, so outcomes come from the scoreboard itself
        legal = [e for e in events if not e.is_extra_only]
        innings = alignment.infer_innings(legal)
        store.update_stage(
            video_id, "align", "done", 100,
            f"no Cricsheet match — {len(legal)} deliveries kept with scoreboard outcomes "
            "(pick a match and re-run to link players)",
        )
        return [
            {
                "t_score_change": e.t,
                "innings": inn,
                "over": e.over,
                "ball_legal": e.ball_legal,
                "ocr_runs_delta": e.runs_delta,
                "ocr_cum_runs": e.cum_runs,
                "ocr_cum_wkts": e.cum_wkts,
                "delivery_id": None,
                "batter": None,
                "bowler": None,
                "outcome_class": alignment.ocr_outcome_class(e.runs_delta, e.wkt_delta),
                "outcome_source": "ocr",
                "runs_total": None,
                "align_conf": 0.0,
            }
            for e, inn in zip(legal, innings)
        ]
    aligned = alignment.align_mixed(con, match_id, events)
    ok = sum(1 for a in aligned if a["align_conf"] >= 1.0)
    inns = sorted({a.get("innings") for a in aligned if a["align_conf"] >= 1.0})
    store.update_stage(
        video_id, "align", "done", 100,
        f"match {match_id}, innings {inns or '?'}: {ok}/{len(aligned)} fully validated",
    )
    return aligned


def _stage_clips(video_id: str, d: Path, mezz: Path, aligned: list[dict]) -> list[dict]:
    store.update_stage(video_id, "clips", "running", 0)
    clips_dir = d / "clips"
    for i, a in enumerate(aligned):
        name = f"i{a.get('innings', 0)}-{a['over']}.{a['ball_legal']}.mp4"
        dest = clips_dir / name
        if not dest.exists():
            ingest.cut_clip(mezz, dest, a["t_score_change"] - CLIP_BEFORE, a["t_score_change"] + CLIP_AFTER)
        a["clip"] = f"clips/{name}"
        store.update_stage(video_id, "clips", "running", int((i + 1) / len(aligned) * 100))
    store.update_stage(video_id, "clips", "done", 100, f"{len(aligned)} clips")
    return aligned


def _stage_vision(video_id: str, d: Path, mezz: Path, aligned: list[dict]) -> list[dict]:
    """Ball tracking + pitch map + batter pose + VLM shot naming per delivery."""
    from backend.video import debug_clip, pose_tags, shot_vlm, vision

    store.update_stage(video_id, "vision", "running", 0, "loading models")
    vlm_model = shot_vlm.pick_model()

    hands: dict[str, str] = {}
    ids = [a["delivery_id"] for a in aligned if a.get("delivery_id")]
    if ids:
        con = duck.connect()
        rows = con.execute(
            f"SELECT delivery_id, batter_hand FROM deliveries WHERE delivery_id IN ({','.join('?' * len(ids))})",
            ids,
        ).fetchall()
        hands = {r[0]: r[1] for r in rows if r[1]}

    tag_rows: list[dict] = []
    n_tagged = 0
    for i, a in enumerate(aligned):
        # wide search window: in highlights the bowling view can sit well
        # before the scoreboard updates
        t_end = a["t_score_change"] - 1.0
        t_start = t_end - 11.5
        hand = hands.get(a.get("delivery_id") or "")

        # find the actual bowling-camera frame instead of trusting the midpoint;
        # dense sampling catches transient bowling views in highlight cuts
        view = vision.find_bowling_view(mezz, t_start, t_end, step=0.5)
        if view is not None:
            t_view, _frame, cap_box = view
            ball_t0 = max(t_start, t_view - 0.5)
            ball_t1 = min(t_end + 1.0, t_view + 6.0)
        else:
            t_view, cap_box = (t_start + t_end) / 2, None
            ball_t0, ball_t1 = t_start, t_end

        ball = vision.analyze_delivery(mezz, ball_t0, ball_t1, batter_hand=hand)

        # shot naming works best on a tight window around ball contact; the
        # wide ball-search window buries the shot among run-up/replay frames
        shot_type, shot_conf = (None, 0.0)
        if vlm_model and view is not None:
            shot_type, shot_conf = shot_vlm.classify_shot(mezz, t_view + 0.2, t_view + 2.8, model=vlm_model)

        # annotated VIDEO of the delivery: pose tracked frame-by-frame, the
        # same track the footwork/swing sentence is derived from. Only emit one
        # when a genuine bowling view was located — never a replay/celebration.
        pose = pose_tags.PoseTag(None, None, 0.0)
        debug_rel = None
        identity = (
            f"{a['over']}.{a['ball_legal']} {a.get('batter') or '?'} vs "
            f"{a.get('bowler') or '?'} -> {a.get('outcome_class') or '?'}"
        )
        if view is not None:
            try:
                dest = d / "debug" / f"i{a.get('innings', 0)}-{a['over']}.{a['ball_legal']}.mp4"
                pose = debug_clip.render_debug_clip(
                    mezz, max(t_start, t_view - 1.0), t_view + 2.5, dest,
                    pitch_box=ball.pitch_box or cap_box,
                    ball=ball, identity=identity,
                    shot_type=shot_type, shot_conf=shot_conf,
                )
                if dest.exists():
                    debug_rel = f"debug/{dest.name}"
            except Exception:
                pass

        a.update(
            debug=debug_rel,
            pose_sentence=pose.sentence(),
            length_bin=ball.length_bin,
            line_bin=ball.line_bin,
            ball_conf=ball.confidence,
            footwork=pose.footwork,
            swing=pose.swing,
            pose_conf=pose.confidence,
            shot_type=shot_type,
            shot_conf=shot_conf,
        )
        # keyed by (video_id, innings, over, ball_legal) so unaligned footage
        # (players not in Cricsheet) keeps its tags; delivery_id is the
        # optional Cricsheet join key on top
        if ball.length_bin or pose.footwork or shot_type:
            n_tagged += 1
            tag_rows.append(
                {
                    "delivery_id": a.get("delivery_id"),
                    "video_id": video_id,
                    "innings": a.get("innings", 0),
                    "over": a["over"],
                    "ball_legal": a["ball_legal"],
                    "length_bin": ball.length_bin,
                    "line_bin": ball.line_bin,
                    "bounce_frac_len": ball.bounce_frac_len,
                    "bounce_frac_width": ball.bounce_frac_width,
                    "ball_conf": ball.confidence,
                    "footwork": pose.footwork,
                    "swing": pose.swing,
                    "pose_conf": pose.confidence,
                    "shot_type": shot_type,
                    "shot_conf": shot_conf,
                }
            )
        store.update_stage(
            video_id, "vision", "running", int((i + 1) / len(aligned) * 100),
            f"ball flight + batter movement{' + shot naming' if vlm_model else ''}: {i + 1}/{len(aligned)}",
        )

    if tag_rows:
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pa.schema(
            [
                ("delivery_id", pa.string()),
                ("video_id", pa.string()),
                ("innings", pa.int32()),
                ("over", pa.int32()),
                ("ball_legal", pa.int32()),
                ("length_bin", pa.string()),
                ("line_bin", pa.string()),
                ("bounce_frac_len", pa.float64()),
                ("bounce_frac_width", pa.float64()),
                ("ball_conf", pa.float64()),
                ("footwork", pa.string()),
                ("swing", pa.string()),
                ("pose_conf", pa.float64()),
                ("shot_type", pa.string()),
                ("shot_conf", pa.float64()),
            ]
        )
        pq.write_table(pa.Table.from_pylist(tag_rows, schema=schema), d / "video_tags.parquet")
    store.update_stage(video_id, "vision", "done", 100, f"{n_tagged}/{len(aligned)} deliveries tagged")
    return aligned


def process(video_id: str) -> dict:
    d = store.video_dir(video_id)
    try:
        mezz = _stage_normalize(video_id, d)
        events = _stage_ocr(video_id, d, mezz)
        aligned = _stage_align(video_id, events)
        if aligned:
            aligned = _stage_clips(video_id, d, mezz, aligned)
            aligned = _stage_vision(video_id, d, mezz, aligned)
        else:
            store.update_stage(video_id, "clips", "done", 100, "no deliveries detected")
            store.update_stage(video_id, "vision", "done", 100, "nothing to analyze")
        store.write_deliveries(video_id, aligned)
        return {"video_id": video_id, "deliveries": len(aligned)}
    except Exception as e:
        status = store.read_status(video_id) or {}
        stage = status.get("current_stage") or "normalize"
        store.update_stage(video_id, stage, "error", 0, str(e)[:300])
        raise
