"""Batter pose analysis: footwork and swing aggression, via YOLO26-pose.

In the bowling-camera view the striker is the person standing at the far
(top) end of the pitch, facing the camera. We track their keypoints over the
delivery window and derive:

- footwork: front / back / advance / static, from ankle movement along the
  pitch axis relative to torso height (scale-invariant)
- swing: defensive / rotating / attacking, from peak wrist speed relative to
  torso height per frame

COCO keypoints: 5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles, 9/10 wrists.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backend import config

_pose_model = None

ADVANCE_THRESH = 0.9  # ankle travel in torso-heights
STRIDE_THRESH = 0.18
SWING_ATTACK = 0.55  # peak wrist speed in torso-heights/frame
SWING_ROTATE = 0.22
MIN_STRIKER_PX = 70  # a striker whose torso is smaller than this is too far to read reliably


def _load_pose():
    global _pose_model
    if _pose_model is None:
        try:
            from ultralytics import YOLO

            weights = config.MODELS_DIR / "yolo26n-pose.pt"
            _pose_model = YOLO(str(weights) if weights.exists() else "yolo26n-pose.pt")
        except Exception:
            _pose_model = False
    return _pose_model or None


@dataclass
class PoseTag:
    footwork: str | None
    swing: str | None
    confidence: float
    # debug/evidence fields — how the labels were derived
    ankle_travel: float | None = None  # torso-heights toward the bowler (+) / stumps (-)
    peak_wrist_speed: float | None = None  # torso-heights per sample
    keypoints: list | None = None  # mid-sequence 17x2 keypoints, full-frame coords
    n_samples: int = 0
    note: str | None = None  # why no labels, when the striker was seen but unreadable

    def sentence(self) -> str | None:
        """Plain-language explanation of how the labels were derived."""
        if self.footwork is None and self.swing is None:
            return self.note
        parts = []
        if self.footwork is not None and self.ankle_travel is not None:
            desc = {
                "advance": "charged down the pitch",
                "front": "strode onto the front foot",
                "back": "moved onto the back foot",
                "static": "stayed on the crease",
            }[self.footwork]
            parts.append(f"{desc} (ankles moved {self.ankle_travel:+.2f} torso-heights toward the bowler)")
        if self.swing is not None and self.peak_wrist_speed is not None:
            desc = {
                "attacking": "an attacking swing",
                "rotating": "a controlled working shot",
                "defensive": "a defensive push",
            }[self.swing]
            parts.append(f"{desc} (peak wrist speed {self.peak_wrist_speed:.2f})")
        return "Batter " + " with ".join(parts) + f" — from {self.n_samples} pose samples."


def _torso_height(k) -> float | None:
    """Shoulder-to-hip distance x2; None when those keypoints are missing
    (a collapsed scale silently turns pixel speeds into nonsense)."""
    if (k[[5, 6, 11, 12]] <= 0).any():
        return None
    sh = k[[5, 6]].mean(axis=0)
    hip = k[[11, 12]].mean(axis=0)
    t = float(np.linalg.norm(sh - hip)) * 2.0
    return t if t > 8.0 else None


def derive_tags(seq: list[np.ndarray], min_px: float = MIN_STRIKER_PX) -> PoseTag:
    """Footwork + swing from a sequence of the striker's 17x2 keypoints.

    Shared by both the still-frame and video paths so the sentence in the UI
    is derived from exactly the pose that was drawn. Guards against the two
    ways this produces nonsense on real footage:
      - a distant striker (< ~70px torso) whose keypoints are too coarse to
        measure movement — reported as unreadable, not guessed;
      - single-frame keypoint spikes — the peak wrist speed uses the 2nd
        highest sample and discards physically impossible (>3 torso-heights)
        jumps.
    """
    n = len(seq)
    if n < 4:
        return PoseTag(None, None, 0.0, n_samples=n)
    arr = np.stack(seq).astype(float)  # (t, 17, 2)

    raw_scales = [_torso_height(k) for k in arr]
    valid_scales = [s for s in raw_scales if s is not None]
    if not valid_scales:
        return PoseTag(None, None, 0.0, n_samples=n)
    med_scale = float(np.median(valid_scales))
    if med_scale < min_px:
        return PoseTag(
            None, None, round(min(1.0, n / 15.0), 3), n_samples=n,
            note=f"Striker was tracked but too far from camera to read footwork/swing reliably "
                 f"({int(med_scale)}px tall).",
        )
    scales = np.array([s if s is not None else med_scale for s in raw_scales])

    # footwork: ankle movement along the pitch axis (image y), start -> end
    travel, footwork = None, None
    ankles = arr[:, [15, 16], 1]
    ankles_y = np.where(ankles > 0, ankles, np.nan)
    ay = np.nanmean(ankles_y, axis=1)
    good = ~np.isnan(ay)
    if good.sum() >= 3:
        ys, sc = ay[good], scales[good]
        travel = float((ys[-1] - ys[0]) / sc.mean())
        footwork = (
            "advance" if travel > ADVANCE_THRESH
            else "front" if travel > STRIDE_THRESH
            else "back" if travel < -STRIDE_THRESH
            else "static"
        )

    # swing: wrist speed between consecutive samples, robust to a lone spike
    wrists = arr[:, [9, 10], :]  # (t, 2, 2)
    speeds = []
    for i in range(1, n):
        for j in (0, 1):
            a, b = wrists[i - 1, j], wrists[i, j]
            if a[0] > 0 and b[0] > 0:
                s = float(np.linalg.norm(b - a)) / scales[i]
                if s <= 3.0:
                    speeds.append(s)
    peak, swing = None, None
    if speeds:
        speeds.sort()
        peak = speeds[-2] if len(speeds) >= 3 else speeds[-1]
        swing = "attacking" if peak > SWING_ATTACK else "rotating" if peak > SWING_ROTATE else "defensive"

    conf = min(1.0, n / 15.0)
    return PoseTag(
        footwork, swing, round(conf, 3),
        ankle_travel=round(travel, 3) if travel is not None else None,
        peak_wrist_speed=round(peak, 3) if peak is not None else None,
        n_samples=n,
    )


def _striker_keypoints(result, pitch_top: tuple[float, float]) -> np.ndarray | None:
    """Pick the detected person nearest the striker's crease (top of pitch)."""
    if result.keypoints is None or len(result.keypoints) == 0:
        return None
    best, best_d = None, 1e18
    kps = result.keypoints.xy.cpu().numpy()  # (n, 17, 2)
    boxes = result.boxes.xywh.cpu().numpy() if result.boxes is not None else None
    for i in range(kps.shape[0]):
        if boxes is not None:
            cx, cy = boxes[i][0], boxes[i][1]
        else:
            valid = kps[i][kps[i][:, 0] > 0]
            if len(valid) == 0:
                continue
            cx, cy = valid.mean(axis=0)
        d = (cx - pitch_top[0]) ** 2 + (cy - pitch_top[1]) ** 2
        if d < best_d:
            best, best_d = kps[i], d
    return best


def analyze_striker(
    mezzanine: Path,
    t_start: float,
    t_end: float,
    pitch_box: tuple[int, int, int, int] | None,
    striker_box: tuple[float, float, float, float] | None = None,
    sample_fps: float = 12.5,
) -> PoseTag:
    """Pose the striker over the delivery window.

    When YOLO26-seg has located the striker (`striker_box`, xyxy), pose runs
    on an expanded crop around them — faster, and immune to picking up the
    keeper or umpire.
    """
    model = _load_pose()
    if model is None or pitch_box is None:
        return PoseTag(None, None, 0.0)

    x, y, w, h = pitch_box
    striker_zone = (x + w / 2.0, y)  # top-center of the pitch strip

    crop = None
    if striker_box is not None:
        bx0, by0, bx1, by1 = striker_box
        cw, ch = bx1 - bx0, by1 - by0
        crop = (
            max(0, int(bx0 - cw * 0.8)),
            max(0, int(by0 - ch * 0.4)),
            int(bx1 + cw * 0.8),
            int(by1 + ch * 0.4),
        )
        striker_zone = ((bx0 + bx1) / 2 - crop[0], (by0 + by1) / 2 - crop[1])

    cap = cv2.VideoCapture(str(mezzanine))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / sample_fps))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t_start) * 1000)

    seq: list[np.ndarray] = []
    idx = 0
    n_frames = int((t_end - t_start) * fps)
    last_center = striker_zone  # track identity: follow the SAME person across frames
    while idx < n_frames:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if crop is not None:
                frame = frame[crop[1] : crop[3], crop[0] : crop[2]]
                if frame.size == 0:
                    break
            try:
                res = model.predict(frame, conf=0.25, verbose=False)[0]
            except Exception:
                break
            kp = _striker_keypoints(res, last_center)
            if kp is not None:
                valid = kp[kp[:, 0] > 0]
                if len(valid):
                    center = tuple(valid.mean(axis=0))
                    # reject identity jumps (keeper/umpire stealing the track)
                    jump = ((center[0] - last_center[0]) ** 2 + (center[1] - last_center[1]) ** 2) ** 0.5
                    limit = (frame.shape[1] if crop is not None else 400) * 0.35
                    if not seq or jump < limit:
                        seq.append(kp)
                        last_center = center
        idx += 1
    cap.release()

    if len(seq) < 4:
        return PoseTag(None, None, 0.0)

    arr = np.stack(seq)  # (t, 17, 2)
    # mid-sequence keypoints in FULL-frame coordinates for debug overlays
    mid = arr[len(arr) // 2].copy()
    if crop is not None:
        mid[:, 0] += crop[0]
        mid[:, 1] += crop[1]

    tag = derive_tags(seq)
    tag.keypoints = mid.tolist()
    return tag
