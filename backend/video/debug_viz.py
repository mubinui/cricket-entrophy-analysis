"""Debug overlays: draw what the vision models saw onto a frame.

One annotated image per delivery answers "is this actually working?" —
segmentation masks (green tint), striker box (blue), pose skeleton (cyan
bones, magenta joints), pitch box (yellow), ball trajectory (red dots) with
the detected bounce (red cross), and a caption strip with every derived tag
and the measurements behind it.
"""

from __future__ import annotations

import numpy as np
import cv2

# COCO keypoint skeleton (pairs of keypoint indices)
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (5, 6), (5, 11), (6, 12), (11, 12),  # torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
    (0, 5), (0, 6),  # head-shoulders
]

GREEN = (80, 200, 80)
YELLOW = (0, 210, 240)
BLUE = (240, 140, 40)
CYAN = (220, 220, 40)
MAGENTA = (200, 60, 220)
RED = (60, 60, 230)
WHITE = (245, 245, 245)


def render_overlay(
    frame: np.ndarray,
    pitch_box: tuple | None = None,
    person_mask: np.ndarray | None = None,
    striker_box: tuple | None = None,
    keypoints: list | None = None,
    trajectory: list | None = None,
    bounce_xy: tuple | None = None,
    caption_lines: list[str] | None = None,
) -> np.ndarray:
    img = frame.copy()

    if person_mask is not None:
        tint = img.copy()
        tint[person_mask > 0] = GREEN
        img = cv2.addWeighted(tint, 0.35, img, 0.65, 0)

    if pitch_box is not None:
        x, y, w, h = [int(v) for v in pitch_box]
        cv2.rectangle(img, (x, y), (x + w, y + h), YELLOW, 2)
        cv2.putText(img, "pitch", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1)

    if striker_box is not None:
        x0, y0, x1, y1 = [int(v) for v in striker_box]
        cv2.rectangle(img, (x0, y0), (x1, y1), BLUE, 2)
        cv2.putText(img, "striker", (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 1)

    if trajectory:
        for x, y in trajectory:
            cv2.circle(img, (int(x), int(y)), 3, RED, -1)
        if len(trajectory) >= 2:
            pts = np.array(trajectory, dtype=np.int32)
            cv2.polylines(img, [pts], False, RED, 1)

    if bounce_xy is not None:
        bx, by = int(bounce_xy[0]), int(bounce_xy[1])
        cv2.drawMarker(img, (bx, by), RED, cv2.MARKER_TILTED_CROSS, 18, 3)
        cv2.putText(img, "bounce", (bx + 10, by - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2)

    if keypoints:
        kp = np.array(keypoints)
        for a, b in SKELETON:
            if kp[a][0] > 0 and kp[b][0] > 0:
                cv2.line(img, (int(kp[a][0]), int(kp[a][1])), (int(kp[b][0]), int(kp[b][1])), CYAN, 2)
        for x, y in kp:
            if x > 0:
                cv2.circle(img, (int(x), int(y)), 3, MAGENTA, -1)

    if caption_lines:
        pad, lh = 8, 20
        strip_h = pad * 2 + lh * len(caption_lines)
        strip = np.zeros((strip_h, img.shape[1], 3), dtype=np.uint8)
        strip[:] = (24, 24, 24)
        for i, line in enumerate(caption_lines):
            cv2.putText(
                strip, line[:170], (10, pad + lh * (i + 1) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv2.LINE_AA,
            )
        img = np.vstack([img, strip])

    return img


def caption_for(ball=None, pose=None, shot_type=None, shot_conf=None, identity: str = "") -> list[str]:
    lines = []
    if identity:
        lines.append(identity)
    if ball is not None and ball.length_bin:
        lines.append(
            f"BALL: pitched {ball.length_bin} / {ball.line_bin} "
            f"(len frac {ball.bounce_frac_len:.2f}, width frac {ball.bounce_frac_width:.2f}, "
            f"{ball.n_track_points} track points, conf {ball.confidence})"
        )
    elif ball is not None:
        lines.append(f"BALL: not tracked confidently ({ball.n_track_points} track points)")
    if pose is not None:
        s = pose.sentence()
        lines.append("POSE: " + (s if s else "no striker pose detected"))
    if shot_type:
        lines.append(f"SHOT (Gemma): {shot_type} (conf {shot_conf})")
    return lines
