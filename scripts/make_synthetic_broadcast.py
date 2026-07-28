"""Render a synthetic broadcast video from a Cricsheet-format match JSON.

Produces a small mp4 with a realistic scoreboard overlay (score, wickets,
over.ball) that advances delivery by delivery — enough to exercise the whole
OCR -> delivery-event -> alignment pipeline without copyrighted footage.

Usage:
    uv run python scripts/make_synthetic_broadcast.py \
        backend/tests/fixtures/mini_match.json /tmp/synthetic.mp4 --seconds-per-ball 3
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import orjson
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 25  # native mezzanine size; broadcast overlays are legible
FONT_PATHS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)  # type: ignore[return-value]


def scoreboard_states(match: dict) -> list[dict]:
    """State shown BEFORE each delivery + the final state, innings 1 only."""
    innings = match["innings"][0]
    team = innings["team"].upper()[:14]
    states = []
    runs = wkts = legal = 0
    for over_obj in innings["overs"]:
        for dl in over_obj["deliveries"]:
            states.append({"team": team, "runs": runs, "wkts": wkts, "legal": legal})
            runs += dl["runs"]["total"]
            wkts += 1 if dl.get("wickets") else 0
            extras = dl.get("extras", {})
            if "wides" not in extras and "noballs" not in extras:
                legal += 1
    states.append({"team": team, "runs": runs, "wkts": wkts, "legal": legal})
    return states


PITCH_BOX = (460, 80, 820, 600)  # x0, y0, x1, y1 in the rendered frame


def draw_frame(state: dict, font, small, ball_xy: tuple[float, float] | None = None) -> Image.Image:
    img = Image.new("RGB", (W, H), (34, 102, 51))  # pitch green
    d = ImageDraw.Draw(img)
    d.rectangle(list(PITCH_BOX), fill=(150, 130, 90))  # the pitch
    if ball_xy is not None:
        x, y = ball_xy
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(235, 235, 235), outline=(120, 30, 30))
    # scoreboard bar
    d.rectangle([0, H - 90, W, H], fill=(12, 12, 24))
    over, ball = divmod(state["legal"], 6)
    d.text((30, H - 72), state["team"], font=small, fill=(255, 210, 60))
    d.text((420, H - 78), f"{state['runs']}/{state['wkts']}", font=font, fill="white")
    d.text((700, H - 78), f"Ov {over}.{ball}", font=font, fill="white")
    return img


def ball_path(frame_in_state: int, n_frames: int, bounce_frac: float) -> tuple[float, float] | None:
    """Animate one delivery inside a state's frame budget.

    The ball travels up-screen from the bowler's end (bottom of the pitch)
    to the batter's end (top), kinking sideways at the bounce so the
    trajectory has a detectable direction change at `bounce_frac` of the
    pitch length measured from the batter's end.
    """
    flight_start, flight_len = int(n_frames * 0.25), int(n_frames * 0.4)
    i = frame_in_state - flight_start
    if i < 0 or i >= flight_len:
        return None
    x0, y0, x1, y1 = PITCH_BOX
    release = ((x0 + x1) / 2 - 60, y1 - 10)
    bounce_y = y0 + bounce_frac * (y1 - y0)
    bounce = ((x0 + x1) / 2 - 10, bounce_y)
    arrive = ((x0 + x1) / 2 + 70, y0 + 12)
    p = i / (flight_len - 1)
    pre = (bounce[1] - release[1]) / ((arrive[1] - release[1]))  # fraction of flight before bounce
    if p <= pre:
        q = p / pre
        return (release[0] + q * (bounce[0] - release[0]), release[1] + q * (bounce[1] - release[1]))
    q = (p - pre) / (1 - pre)
    return (bounce[0] + q * (arrive[0] - bounce[0]), bounce[1] + q * (arrive[1] - bounce[1]))


def render(
    match_json: Path,
    out: Path,
    seconds_per_ball: float = 3.0,
    animate_ball: bool = False,
    bounce_frac: float = 0.45,
) -> Path:
    match = orjson.loads(match_json.read_bytes())
    states = scoreboard_states(match)
    font, small = load_font(56), load_font(36)

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-loglevel", "error", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    frames_per_state = int(seconds_per_ball * FPS)
    for state in states:
        if animate_ball:
            for f in range(frames_per_state):
                xy = ball_path(f, frames_per_state, bounce_frac)
                proc.stdin.write(draw_frame(state, font, small, xy).tobytes())
        else:
            frame = draw_frame(state, font, small).tobytes()
            for _ in range(frames_per_state):
                proc.stdin.write(frame)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg render failed")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("match_json", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds-per-ball", type=float, default=3.0)
    ap.add_argument("--animate-ball", action="store_true")
    ap.add_argument("--bounce-frac", type=float, default=0.45)
    args = ap.parse_args()
    render(args.match_json, args.out, args.seconds_per_ball, args.animate_ball, args.bounce_frac)
    print(f"wrote {args.out}")
