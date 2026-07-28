"""Ball tracking and pitch mapping from the bowling-camera view.

Strategy (works without any cricket-specific training):
1. The pitch strip is color-segmented (tan/brown vs the green outfield) to
   get a pitch bounding box in frame coordinates.
2. Ball candidates come from two sources, merged: frame differencing (small
   fast-moving blob — the classic small-object approach) and YOLO26
   "sports ball" detections when the model is available.
3. Candidates are linked into the longest velocity-consistent trajectory.
4. The bounce is the point of maximum direction change along the trajectory.
5. The bounce position within the pitch box maps to length bins (distance
   from the batter's end) and line bins (across the pitch, oriented by the
   batter's hand — a right-hander's off side is the left of the screen).

Every result carries a confidence; downstream consumers filter on it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backend import config

# Hue guard for the pitch strip (tan -> yellow-green). Absolute S/V bounds do
# not generalize across broadcasts — the reliable signal is RELATIVE: the
# pitch is brighter and less saturated than the grass around it, so
# segmentation thresholds adapt to each frame's medians.
PITCH_HUE_RANGE = (5, 70)
PITCH_S_MARGIN = 8  # below frame median saturation
PITCH_V_MARGIN = 8  # above frame median brightness

BALL_AREA_RANGE = (3, 250)  # px^2 on 720p
MIN_TRAJECTORY = 6  # candidates needed to trust a trajectory

LENGTH_BINS = [  # fraction of pitch length from the batter's end
    (0.12, "yorker"),
    (0.30, "full"),
    (0.55, "good"),
    (1.01, "short"),
]
LINE_BINS_RHB = ["wide_off", "off", "middle", "leg", "wide_leg"]  # left -> right on screen

_yolo_ball = None
_yolo_seg = None


def _load_yolo():
    global _yolo_ball
    if _yolo_ball is None:
        try:
            from ultralytics import YOLO

            weights = config.MODELS_DIR / "yolo26n.pt"
            _yolo_ball = YOLO(str(weights) if weights.exists() else "yolo26n.pt")
        except Exception:
            _yolo_ball = False
    return _yolo_ball or None


def _load_seg():
    global _yolo_seg
    if _yolo_seg is None:
        try:
            from ultralytics import YOLO

            weights = config.MODELS_DIR / "yolo26n-seg.pt"
            _yolo_seg = YOLO(str(weights) if weights.exists() else "yolo26n-seg.pt")
        except Exception:
            _yolo_seg = False
    return _yolo_seg or None


def semantic_scene(frame: np.ndarray, box: tuple[int, int, int, int] | None) -> dict:
    """Scene understanding via YOLO26-seg: player masks + striker location.

    Returns {person_mask, striker_box, n_players_on_pitch}. The combined
    person mask lets ball tracking ignore motion caused by moving players;
    the striker box (person nearest the top of the pitch) feeds pose
    analysis a clean crop.
    """
    out = {"person_mask": None, "striker_box": None, "n_players_on_pitch": 0}
    model = _load_seg()
    if model is None:
        return out
    try:
        res = model.predict(frame, classes=[0], conf=0.25, verbose=False)[0]  # 0 = person
    except Exception:
        return out
    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        return out

    h, w = frame.shape[:2]
    combined = np.zeros((h, w), dtype=np.uint8)
    for m in res.masks.data.cpu().numpy():
        combined |= cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    out["person_mask"] = cv2.dilate(combined, np.ones((13, 13), np.uint8))

    boxes = res.boxes.xyxy.cpu().numpy()
    if box is not None:
        x, y, bw, bh = box
        target = (x + bw / 2.0, y)  # striker stands at the top of the pitch strip
        on_pitch = [
            b for b in boxes if x - bw * 0.5 <= (b[0] + b[2]) / 2 <= x + bw * 1.5
        ]
        out["n_players_on_pitch"] = len(on_pitch)
        if on_pitch:
            best = min(
                on_pitch,
                key=lambda b: ((b[0] + b[2]) / 2 - target[0]) ** 2 + ((b[1] + b[3]) / 2 - target[1]) ** 2,
            )
            out["striker_box"] = tuple(float(v) for v in best)
    return out


@dataclass
class BallTag:
    length_bin: str | None
    line_bin: str | None
    bounce_frac_len: float | None  # 0 = batter's stumps, 1 = bowler's end
    bounce_frac_width: float | None
    confidence: float
    n_track_points: int
    # debug/evidence fields
    points: list | None = None  # [(x, y), ...] tracked trajectory
    bounce_xy: tuple | None = None
    pitch_box: tuple | None = None


def pitch_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (x, y, w, h) of the pitch strip, or None.

    Adaptive: pitch pixels are less saturated and brighter than the frame
    median (which the outfield dominates in a bowling view), within a broad
    tan/yellow hue guard.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hch, sch, vch = cv2.split(hsv)
    s_med = float(np.median(sch))
    v_med = float(np.median(vch))
    mask = (
        (sch < s_med - PITCH_S_MARGIN)
        & (vch > v_med + PITCH_V_MARGIN)
        & (hch > PITCH_HUE_RANGE[0])
        & (hch < PITCH_HUE_RANGE[1])
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    h, w = frame.shape[:2]
    best, best_area = None, 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        cx = x + bw / 2
        # the pitch is a large, roughly central, portrait-ish region
        if (
            area > best_area
            and area > 0.02 * w * h
            and abs(cx - w / 2) < w * 0.3
            and bh > bw * 0.8
        ):
            best, best_area = (int(x), int(y), int(bw), int(bh)), area
    return best


def find_bowling_view(
    mezzanine: Path, t_start: float, t_end: float, step: float = 1.0
) -> tuple[float, np.ndarray, tuple[int, int, int, int]] | None:
    """Scan the window for the best bowling-camera frame.

    Highlights packages cut between angles, so the midpoint of a delivery
    window is often a replay or celebration. Sampling at `step` seconds and
    keeping the frame with the largest detected pitch box finds the actual
    bowling view. Returns (t, frame, pitch_box) or None.
    """
    cap = cv2.VideoCapture(str(mezzanine))
    best: tuple[float, np.ndarray, tuple[int, int, int, int]] | None = None
    best_area = 0
    t = t_start
    while t <= t_end:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t) * 1000)
        ok, frame = cap.read()
        if ok:
            box = pitch_box(frame)
            if box is not None and box[2] * box[3] > best_area:
                best_area = box[2] * box[3]
                best = (t, frame, box)
        t += step
    cap.release()
    return best


def diff_candidates(prev: np.ndarray, cur: np.ndarray) -> list[tuple[float, float]]:
    """Small moving blobs between two consecutive grayscale frames."""
    d = cv2.absdiff(cur, prev)
    _, th = cv2.threshold(d, 25, 255, cv2.THRESH_BINARY)
    th = cv2.dilate(th, np.ones((3, 3), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(th, 8)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if BALL_AREA_RANGE[0] <= area <= BALL_AREA_RANGE[1]:
            out.append((float(centroids[i][0]), float(centroids[i][1])))
    return out


def yolo_candidates(frame: np.ndarray) -> list[tuple[float, float]]:
    model = _load_yolo()
    if model is None:
        return []
    try:
        res = model.predict(frame, classes=[32], conf=0.12, verbose=False)  # 32 = sports ball
        out = []
        for r in res:
            for b in r.boxes.xywh.cpu().numpy():
                out.append((float(b[0]), float(b[1])))
        return out
    except Exception:
        return []


def link_trajectory(per_frame: list[list[tuple[float, float]]], max_jump: float = 90.0) -> list[tuple[int, float, float]]:
    """Greedy nearest-neighbour linking into the longest consistent chain.

    Returns [(frame_idx, x, y), ...].
    """
    best: list[tuple[int, float, float]] = []
    for start_frame in range(len(per_frame)):
        for seed in per_frame[start_frame]:
            chain = [(start_frame, seed[0], seed[1])]
            last = seed
            vel = None
            for f in range(start_frame + 1, len(per_frame)):
                cands = per_frame[f]
                if not cands:
                    continue
                pred = (last[0] + vel[0], last[1] + vel[1]) if vel else last
                d, nearest = min(
                    (math.dist(pred, c), c) for c in cands
                )
                if d > max_jump:
                    continue
                vel = (nearest[0] - last[0], nearest[1] - last[1])
                chain.append((f, nearest[0], nearest[1]))
                last = nearest
            if len(chain) > len(best):
                best = chain
    return best


def _line_residual(pts: np.ndarray) -> float:
    """Sum of squared perpendicular residuals of a least-squares line fit."""
    if len(pts) < 2:
        return 0.0
    centered = pts - pts.mean(axis=0)
    # smallest singular value^2 = residual power orthogonal to the best line
    s = np.linalg.svd(centered, compute_uv=False)
    return float(s[-1] ** 2) if len(s) > 1 else 0.0


def bounce_point(traj: list[tuple[int, float, float]]) -> tuple[float, float] | None:
    """Bounce = the split that best explains the path as two straight lines.

    A ball's screen path is near-linear before and after pitching, with a
    direction change at the bounce. Fitting every candidate split and
    requiring a clear improvement over a single line is far more robust to
    per-point jitter than local turning angles.
    """
    if len(traj) < 7:
        return None
    pts = np.array([(x, y) for _, x, y in traj])
    single = _line_residual(pts)
    if single < 1e-9:
        return None  # perfectly straight: no bounce visible
    best_i, best_res = None, np.inf
    for i in range(3, len(pts) - 3):
        res = _line_residual(pts[: i + 1]) + _line_residual(pts[i:])
        if res < best_res:
            best_res, best_i = res, i
    if best_i is None or best_res > 0.6 * single:
        return None  # split doesn't explain the path meaningfully better
    return float(pts[best_i][0]), float(pts[best_i][1])


def _looks_like_delivery(traj: list[tuple[int, float, float]], box: tuple[int, int, int, int]) -> bool:
    """Reject 'trajectories' that are really crowd/camera-pan noise.

    A real delivery travels down the pitch corridor, predominantly along the
    pitch's long (vertical) axis, over a short burst of frames. The classic
    failure on broadcast footage is a sprawling web of linked motion blobs
    across the crowd and outfield reported with high confidence — it fails
    all three geometric checks below.
    """
    pts = np.array([(x, y) for _, x, y in traj], dtype=float)
    if len(pts) < MIN_TRAJECTORY or len(pts) > 100:
        return False  # 100+ points over one delivery = linked noise, not a ball
    x, y, w, h = box
    in_band = float(np.mean((pts[:, 0] >= x - 0.25 * w) & (pts[:, 0] <= x + 1.25 * w)))
    if in_band < 0.6:  # ball wanders off the pitch corridor
        return False
    xspan = float(pts[:, 0].max() - pts[:, 0].min())
    yspan = float(pts[:, 1].max() - pts[:, 1].min())
    if yspan < 0.30 * h:  # a delivery travels most of the pitch's length
        return False
    if xspan > 1.4 * yspan:  # flight is down the pitch, not sideways across the frame
        return False
    return True


def bins_from_bounce(
    bounce: tuple[float, float],
    box: tuple[int, int, int, int],
    batter_hand: str | None,
) -> tuple[str | None, str | None, float, float]:
    """Map a bounce point inside the pitch box to (length_bin, line_bin).

    The batter is at the FAR end of the pitch in the bowling-camera view,
    i.e. the TOP of the pitch box.
    """
    x, y, w, h = box
    frac_len = (bounce[1] - y) / h  # 0 = batter end (top), 1 = bowler end
    frac_wid = (bounce[0] - x) / w
    frac_len = float(np.clip(frac_len, 0.0, 1.0))
    frac_wid = float(np.clip(frac_wid, 0.0, 1.0))

    length_bin = next(name for limit, name in LENGTH_BINS if frac_len <= limit)
    idx = min(4, int(frac_wid * 5))
    if batter_hand == "L":
        idx = 4 - idx
    line_bin = LINE_BINS_RHB[idx]
    return length_bin, line_bin, frac_len, frac_wid


def analyze_delivery(
    mezzanine: Path,
    t_start: float,
    t_end: float,
    batter_hand: str | None = None,
    use_yolo: bool = True,
    yolo_every: int = 5,
) -> BallTag:
    """Track the ball in [t_start, t_end] of the mezzanine; tag line/length."""
    cap = cv2.VideoCapture(str(mezzanine))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t_start) * 1000)

    frames: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    n_frames = int((t_end - t_start) * fps)
    for _ in range(max(1, n_frames)):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames) < 8:
        return BallTag(None, None, None, None, 0.0, 0)

    box = pitch_box(frames[len(frames) // 2])
    if box is None:
        return BallTag(None, None, None, None, 0.0, 0)

    # semantic layer: player masks so their movement can't masquerade as the ball
    person_mask = None
    if use_yolo:
        scene = semantic_scene(frames[len(frames) // 2], box)
        person_mask = scene["person_mask"]

    per_frame: list[list[tuple[float, float]]] = [[]]
    for i in range(1, len(grays)):
        cands = diff_candidates(grays[i - 1], grays[i])
        if use_yolo and i % yolo_every == 0:
            cands.extend(yolo_candidates(frames[i]))
        # keep only candidates on/near the pitch strip, outside player bodies
        x, y, w, h = box
        cands = [
            c
            for c in cands
            if x - w * 0.5 <= c[0] <= x + w * 1.5
            and y - 40 <= c[1] <= y + h + 40
            and (
                person_mask is None
                or not (0 <= int(c[1]) < person_mask.shape[0] and 0 <= int(c[0]) < person_mask.shape[1])
                or not person_mask[int(c[1]), int(c[0])]
            )
        ]
        per_frame.append(cands)

    traj = link_trajectory(per_frame)
    traj_pts = [(x, y) for _, x, y in traj]
    if len(traj) < MIN_TRAJECTORY:
        return BallTag(None, None, None, None, 0.0, len(traj), points=traj_pts, pitch_box=box)

    # only tag deliveries whose path is physically a ball down the pitch — a
    # noise web spanning the crowd is discarded rather than confidently mislabelled
    if not _looks_like_delivery(traj, box):
        return BallTag(None, None, None, None, 0.0, len(traj), points=traj_pts, pitch_box=box)

    bounce = bounce_point(traj)
    if bounce is None:
        return BallTag(None, None, None, None, 0.15, len(traj), points=traj_pts, pitch_box=box)

    length_bin, line_bin, fl, fw = bins_from_bounce(bounce, box, batter_hand)
    conf = min(1.0, len(traj) / 20.0) * (0.7 if batter_hand is None else 1.0)
    return BallTag(
        length_bin, line_bin, fl, fw, round(conf, 3), len(traj),
        points=traj_pts, bounce_xy=bounce, pitch_box=box,
    )
