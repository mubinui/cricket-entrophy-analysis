"""Render a vision-debug overlay for any image or video window.

Shows exactly what the models see: YOLO26-seg person masks, the striker box,
YOLO26-pose skeleton, the color-segmented pitch box, and (for video) the ball
trajectory + bounce with the derived tags and sentence.

Usage:
    uv run python scripts/vision_debug.py photo.jpg out.jpg
    uv run python scripts/vision_debug.py match.mp4 out.jpg --t-start 12 --t-end 19
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from backend.video import debug_viz, pose_tags, vision


def overlay_image(src: Path, out: Path) -> None:
    frame = cv2.imread(str(src))
    if frame is None:
        raise SystemExit(f"cannot read {src}")
    box = vision.pitch_box(frame)
    scene = vision.semantic_scene(frame, box) if box else vision.semantic_scene(
        frame, (0, 0, frame.shape[1], frame.shape[0])
    )

    # single-image pose: run the pose model directly, pick the striker-ish person
    keypoints = None
    model = pose_tags._load_pose()
    if model is not None:
        try:
            res = model.predict(frame, conf=0.25, verbose=False)[0]
            target = (
                ((scene["striker_box"][0] + scene["striker_box"][2]) / 2,
                 (scene["striker_box"][1] + scene["striker_box"][3]) / 2)
                if scene.get("striker_box")
                else (frame.shape[1] / 2, frame.shape[0] / 2)
            )
            kp = pose_tags._striker_keypoints(res, target)
            if kp is not None:
                keypoints = kp.tolist()
        except Exception:
            pass

    caption = [
        f"pitch box: {'found' if box else 'not found (not a bowling-camera view)'}",
        f"players segmented: {scene.get('n_players_on_pitch', 0)} on pitch corridor"
        + (", striker located" if scene.get("striker_box") else ""),
        "pose skeleton: " + ("drawn (cyan bones / magenta joints)" if keypoints else "no person detected"),
        "footwork/swing sentences need a VIDEO window (movement over time), not a still.",
    ]
    img = debug_viz.render_overlay(
        frame,
        pitch_box=box,
        person_mask=scene.get("person_mask"),
        striker_box=scene.get("striker_box"),
        keypoints=keypoints,
        caption_lines=caption,
    )
    cv2.imwrite(str(out), img)
    print(f"wrote {out}")


def overlay_video(src: Path, out: Path, t_start: float, t_end: float) -> None:
    ball = vision.analyze_delivery(src, t_start, t_end)
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_MSEC, (t_start + t_end) / 2 * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("cannot read frame")
    box = ball.pitch_box or vision.pitch_box(frame)
    scene = vision.semantic_scene(frame, box) if box else {"striker_box": None, "person_mask": None}
    pose = pose_tags.analyze_striker(src, t_start, t_end, box, striker_box=scene.get("striker_box"))
    img = debug_viz.render_overlay(
        frame,
        pitch_box=box,
        person_mask=scene.get("person_mask"),
        striker_box=scene.get("striker_box"),
        keypoints=pose.keypoints,
        trajectory=ball.points,
        bounce_xy=ball.bounce_xy,
        caption_lines=debug_viz.caption_for(ball, pose),
    )
    cv2.imwrite(str(out), img)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--t-start", type=float, default=None)
    ap.add_argument("--t-end", type=float, default=None)
    args = ap.parse_args()
    if args.src.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        overlay_image(args.src, args.out)
    else:
        overlay_video(args.src, args.out, args.t_start or 0.0, args.t_end or 8.0)
