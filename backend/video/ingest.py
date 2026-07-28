"""Video normalization: whatever arrives becomes a 720p/25fps H.264 mezzanine.

A fixed frame rate makes every downstream timestamp calculation trivial, and
720p is plenty for scoreboard OCR while keeping decode fast on this machine.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

MEZZANINE_HEIGHT = 720
MEZZANINE_FPS = 25


def ffprobe(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def duration_seconds(path: Path) -> float:
    return float(ffprobe(path)["format"]["duration"])


def normalize(src: Path, dest: Path, progress=None) -> Path:
    """Transcode to the mezzanine spec. `progress(pct)` is called if given."""
    total = duration_seconds(src)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"scale=-2:{MEZZANINE_HEIGHT},fps={MEZZANINE_FPS}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-an",
        "-progress",
        "pipe:1",
        "-loglevel",
        "error",
        str(dest),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        if progress and line.startswith("out_time_ms=") and line.strip() != "out_time_ms=N/A":
            us = int(line.split("=")[1])
            progress(min(99, int(us / 1e6 / total * 100)))
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg normalize failed for {src}")
    if progress:
        progress(100)
    return dest


def cut_clip(mezzanine: Path, dest: Path, t_start: float, t_end: float) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0, t_start):.2f}",
            "-i",
            str(mezzanine),
            "-t",
            f"{max(0.5, t_end - t_start):.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-an",
            "-loglevel",
            "error",
            str(dest),
        ],
        check=True,
    )
    return dest
