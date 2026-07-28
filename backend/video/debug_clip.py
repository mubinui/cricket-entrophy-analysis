"""Render an annotated debug VIDEO for a delivery.

A single still frame cannot show whether detection actually tracks the players
through the ball — a frozen skeleton on a moving batter looks the same whether
it is right or wrong. This runs YOLO26-pose on every frame of a short window
around the bowling view, follows the striker across frames, and draws the
skeleton, player boxes, pitch corridor and (only when a real down-the-pitch
ball path was found) the trajectory. What you watch is exactly what the model
produced, frame by frame — and the same tracked pose is what the footwork /
swing sentence is derived from.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from backend.video import debug_viz, pose_tags, vision

GRAY = (150, 150, 150)


def _pick_striker(
    boxes: np.ndarray,
    pitch_box: tuple[int, int, int, int],
    prev_center: np.ndarray | None,
) -> int | None:
    """Index of the person who is the striker: a batter standing near the far
    (top) end of the pitch corridor. Once locked on, identity is kept by
    continuity so the keeper/umpire cannot steal the track."""
    x, y, w, h = pitch_box
    band_lo, band_hi = x - 0.15 * w, x + 1.15 * w
    target = np.array([x + w / 2.0, y + h * 0.12])

    cands: list[tuple[int, np.ndarray, float]] = []
    for i in range(len(boxes)):
        bx0, by0, bx1, by1 = boxes[i]
        bcx = (bx0 + bx1) / 2.0
        if not (band_lo <= bcx <= band_hi):
            continue
        if by1 > y + 0.78 * h:  # feet must sit in the upper part of the pitch (far end)
            continue
        cands.append((i, np.array([bcx, (by0 + by1) / 2.0]), float(by1 - by0)))
    if not cands:
        return None
    if prev_center is not None:
        # keep tracking the same person
        return min(cands, key=lambda c: np.linalg.norm(c[1] - prev_center))[0]
    # first lock: the striker is nearer/larger than the keeper behind them,
    # and close to the far crease — prefer big boxes close to the target
    return max(cands, key=lambda c: c[2] - 0.6 * np.linalg.norm(c[1] - target))[0]


def render_debug_clip(
    mezz: Path,
    t0: float,
    t1: float,
    out_path: Path,
    *,
    pitch_box: tuple[int, int, int, int] | None,
    ball=None,
    identity: str = "",
    shot_type: str | None = None,
    shot_conf: float | None = None,
    det_stride: int = 2,
    max_seconds: float = 3.5,
) -> pose_tags.PoseTag:
    """Write an annotated H.264 clip of [t0, t1]; return the striker PoseTag."""
    model = pose_tags._load_pose()
    cap = cv2.VideoCapture(str(mezz))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    t1 = min(t1, t0 + max_seconds)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t0) * 1000)
    n_frames = int((t1 - t0) * fps)

    # only draw the ball path when it validated as a real delivery — never the
    # rejected noise web
    tracked = ball is not None and ball.length_bin is not None
    traj = ball.points if (tracked and ball.points) else None
    bounce = ball.bounce_xy if tracked else None

    seq: list[np.ndarray] = []          # striker keypoints across the clip -> tags
    prev_center: np.ndarray | None = None
    out_frames: list[np.ndarray] = []
    last_pitch = pitch_box              # last frame that actually showed a pitch (for gating)
    last_kp: np.ndarray | None = None
    last_sbox: np.ndarray | None = None
    last_boxes: np.ndarray | None = None

    idx = 0
    while idx < max(1, n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        # detect the pitch on THIS frame — overlays only exist while it is on
        # screen, so nothing floats over a replay/close-up cut
        cur_pitch = vision.pitch_box(frame)
        gate_pitch = cur_pitch or last_pitch
        if cur_pitch is not None:
            last_pitch = cur_pitch

        if model is not None and idx % det_stride == 0:
            last_kp = last_sbox = last_boxes = None
            if cur_pitch is not None:  # only look for the striker in a bowling view
                try:
                    res = model.predict(frame, classes=[0], conf=0.25, verbose=False)[0]
                except Exception:
                    res = None
                if res is not None and res.keypoints is not None and len(res.keypoints):
                    kps = res.keypoints.xy.cpu().numpy()
                    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None
                    last_boxes = boxes
                    if boxes is not None and gate_pitch is not None:
                        si = _pick_striker(boxes, gate_pitch, prev_center)
                        if si is not None:
                            last_kp = kps[si]
                            last_sbox = boxes[si]
                            bx0, by0, bx1, by1 = boxes[si]
                            prev_center = np.array([(bx0 + bx1) / 2.0, (by0 + by1) / 2.0])
                            valid = last_kp[last_kp[:, 0] > 0]
                            if len(valid) >= 6:
                                seq.append(last_kp)

        if cur_pitch is not None:
            out_frames.append(_draw(frame, cur_pitch, last_boxes, last_sbox, last_kp, traj, bounce))
        else:
            # camera cut away from the pitch — show the raw frame, no stale overlay
            out_frames.append(frame.copy())
        idx += 1
    cap.release()

    tag = pose_tags.derive_tags(seq)

    caption = [identity] if identity else []
    if ball is not None and ball.length_bin:
        caption.append(
            f"BALL: pitched {ball.length_bin} / {ball.line_bin} "
            f"({ball.n_track_points} track points, conf {ball.confidence})"
        )
    else:
        caption.append("BALL: not tracked (no clean down-the-pitch path — normal for broadcast)")
    caption.append("POSE: " + (tag.sentence() or "no striker pose detected"))
    if shot_type:
        caption.append(f"SHOT (Gemma): {shot_type} (conf {shot_conf})")

    if out_frames:
        out_frames = [_with_caption(f, caption) for f in out_frames]
        _encode(out_frames, out_path, fps=min(fps, 20.0))
    return tag


def _draw(frame, pitch_box, boxes, sbox, kp, traj, bounce) -> np.ndarray:
    img = frame.copy()
    if pitch_box is not None:
        x, y, w, h = [int(v) for v in pitch_box]
        cv2.rectangle(img, (x, y), (x + w, y + h), debug_viz.YELLOW, 2)
        cv2.putText(img, "pitch corridor", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, debug_viz.YELLOW, 1)
    if boxes is not None:
        for b in boxes:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GRAY, 1)
    if traj:
        pts = np.array(traj, dtype=np.int32)
        cv2.polylines(img, [pts], False, debug_viz.RED, 1)
        for x_, y_ in traj:
            cv2.circle(img, (int(x_), int(y_)), 2, debug_viz.RED, -1)
    if bounce is not None:
        cv2.drawMarker(img, (int(bounce[0]), int(bounce[1])), debug_viz.RED, cv2.MARKER_TILTED_CROSS, 18, 3)
    if sbox is not None:
        cv2.rectangle(img, (int(sbox[0]), int(sbox[1])), (int(sbox[2]), int(sbox[3])), debug_viz.BLUE, 2)
        cv2.putText(img, "striker", (int(sbox[0]), max(12, int(sbox[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, debug_viz.BLUE, 2)
    if kp is not None:
        for a, b in debug_viz.SKELETON:
            if kp[a][0] > 0 and kp[b][0] > 0:
                cv2.line(img, (int(kp[a][0]), int(kp[a][1])), (int(kp[b][0]), int(kp[b][1])), debug_viz.CYAN, 2)
        for x_, y_ in kp:
            if x_ > 0:
                cv2.circle(img, (int(x_), int(y_)), 3, debug_viz.MAGENTA, -1)
    return img


def _with_caption(img: np.ndarray, lines: list[str]) -> np.ndarray:
    pad, lh = 8, 20
    strip_h = pad * 2 + lh * len(lines)
    strip = np.full((strip_h, img.shape[1], 3), 24, dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(strip, line[:180], (10, pad + lh * (i + 1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, debug_viz.WHITE, 1, cv2.LINE_AA)
    return np.vstack([img, strip])


def _encode(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
    h, w = frames[0].shape[:2]
    if h % 2:  # yuv420p needs even dimensions
        frames = [np.vstack([f, f[-1:]]) for f in frames]
        h += 1
    if w % 2:
        frames = [np.hstack([f, f[:, -1:]]) for f in frames]
        w += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.2f}", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-loglevel", "error", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    proc.wait()
