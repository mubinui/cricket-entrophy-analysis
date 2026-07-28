"""Scoreboard OCR state machine — the load-bearing element of the pipeline.

Broadcast overlays always show cumulative score and the over counter. Reading
them at ~2 fps and watching for transitions gives delivery boundaries that are
far more robust than pure-vision segmentation, and each transition carries its
own identity (over.ball) and outcome (score delta) — which is what makes the
Cricsheet alignment self-validating.

Key insight for extras: the displayed ball counter counts LEGAL balls only, so
a score change *without* a ball-counter advance is a wide/no-ball.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from PIL import Image

SAMPLE_FPS = 2.0
STRIP_FRACTION = 0.24  # OCR the bottom strip where overlays live

# lookarounds instead of \b: overlays often glue text together ("Ov1.1", "KKR186/3")
SCORE_PAT = re.compile(r"(?<![\d.])(\d{1,3})\s*[-/]\s*(\d{1,3})(?![\d.])")
OVERS_PAT = re.compile(r"(?<![\d.])(\d{1,2})\.([0-6])(?!\d)")


@dataclass
class Reading:
    t: float
    runs: int
    wkts: int
    over: int  # completed-over count as displayed (14.2 -> 14)
    ball: int  # legal balls bowled in the current over (14.2 -> 2)

    @property
    def legal_balls(self) -> int:
        return self.over * 6 + self.ball


@dataclass
class DeliveryEvent:
    """A scoreboard transition = one delivery completed."""

    t: float  # time of the transition (ball completed shortly before)
    over: int  # 0-based over of the delivery that just completed
    ball_legal: int  # 1-based legal ball within that over
    runs_delta: int
    wkt_delta: int
    cum_runs: int
    cum_wkts: int
    is_extra_only: bool  # score moved but ball counter did not (wide/no-ball)


def parse_reading(texts: list[str], t: float) -> Reading | None:
    """Extract (score, overs) from OCR'd overlay text fragments."""
    joined = " ".join(texts)
    score = SCORE_PAT.search(joined)
    overs = OVERS_PAT.search(joined)
    if not score or not overs:
        return None
    a, b = int(score.group(1)), int(score.group(2))
    # some broadcasters print wickets-runs; wickets can never exceed 10
    if min(a, b) > 10:
        return None
    runs, wkts = (a, b) if b <= 10 else (b, a)
    over, ball = int(overs.group(1)), int(overs.group(2))
    return Reading(t=t, runs=runs, wkts=wkts, over=over, ball=ball)


def _ocr_image(img: Image.Image) -> list[str]:
    from ocrmac import ocrmac  # deferred: pyobjc import is slow

    return [a[0] for a in ocrmac.OCR(img, recognition_level="accurate").recognize()]


def sample_readings(mezzanine: Path, progress=None) -> list[Reading]:
    """OCR the bottom strip of the video at SAMPLE_FPS; keep parseable frames."""
    cap = cv2.VideoCapture(str(mezzanine))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / SAMPLE_FPS))
    readings: list[Reading] = []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h = frame.shape[0]
            strip = frame[int(h * (1 - STRIP_FRACTION)) :, :, ::-1]  # BGR->RGB
            texts = _ocr_image(Image.fromarray(strip))
            r = parse_reading(texts, t=idx / fps)
            if r:
                readings.append(r)
            if progress and n_frames:
                progress(min(99, int(idx / n_frames * 100)))
        idx += 1
    cap.release()
    if progress:
        progress(100)
    return readings


def debounce(readings: list[Reading]) -> list[Reading]:
    """Keep only states confirmed by two consecutive identical samples,
    collapsing runs of the same state to its first occurrence."""
    stable: list[Reading] = []
    for prev, cur in zip(readings, readings[1:]):
        same = (prev.runs, prev.wkts, prev.over, prev.ball) == (
            cur.runs,
            cur.wkts,
            cur.over,
            cur.ball,
        )
        if same:
            last = stable[-1] if stable else None
            if not last or (last.runs, last.wkts, last.over, last.ball) != (
                cur.runs,
                cur.wkts,
                cur.over,
                cur.ball,
            ):
                stable.append(prev)
    return stable


def delivery_events(states: list[Reading]) -> list[DeliveryEvent]:
    """Turn stable scoreboard states into per-delivery events.

    Only monotonic, plausible transitions are accepted; replays freeze the
    counter so they produce no transitions by construction.
    """
    events: list[DeliveryEvent] = []
    for prev, cur in zip(states, states[1:]):
        d_balls = cur.legal_balls - prev.legal_balls
        d_runs = cur.runs - prev.runs
        d_wkts = cur.wkts - prev.wkts
        if d_runs < 0 or d_wkts < 0:  # innings change or misread: no event
            continue
        if d_balls == 0 and (d_runs > 0 or d_wkts > 0):
            # wide/no-ball (or misread): score moved, ball counter didn't
            events.append(
                DeliveryEvent(
                    t=cur.t,
                    over=prev.over,
                    ball_legal=prev.ball,
                    runs_delta=d_runs,
                    wkt_delta=d_wkts,
                    cum_runs=cur.runs,
                    cum_wkts=cur.wkts,
                    is_extra_only=True,
                )
            )
        elif d_balls == 1 and d_runs <= 8 and d_wkts <= 1:
            # over.ball of the completed delivery: the *new* counter value
            over = cur.over if cur.ball > 0 else cur.over - 1
            ball = cur.ball if cur.ball > 0 else 6
            events.append(
                DeliveryEvent(
                    t=cur.t,
                    over=over,
                    ball_legal=ball,
                    runs_delta=d_runs,
                    wkt_delta=d_wkts,
                    cum_runs=cur.runs,
                    cum_wkts=cur.wkts,
                    is_extra_only=False,
                )
            )
        # d_balls > 1: OCR gap (missed frames) — skip; alignment tolerates holes
    return events


def split_innings(states: list[Reading]) -> list[list[Reading]]:
    """A hard reset of runs+overs marks a new innings."""
    groups: list[list[Reading]] = [[]]
    for prev, cur in zip([None, *states], states):
        if (
            prev is not None
            and cur.runs < prev.runs - 5
            and cur.legal_balls < prev.legal_balls - 5
        ):
            groups.append([])
        groups[-1].append(cur)
    return [g for g in groups if g]


def events_to_json(events: list[DeliveryEvent]) -> list[dict]:
    return [asdict(e) for e in events]
