"""Named shot classification via a local vision-language model (Ollama).

A multimodal Gemma running locally answers "what shot did the batter play?"
zero-shot from keyframes of the delivery — no training dataset required.
This replaces the CricShot10-training caveat with a model the machine
already runs; everything stays on-device.

Model preference: $CRICKET_VLM_MODEL > gemma4:12b > gemma4:e4b > any gemma
with vision. If Ollama is unreachable the classifier degrades to None tags —
it never blocks the pipeline.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import cv2
import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
PREFERRED_MODELS = ["gemma4:12b", "gemma4:e4b", "gemma3:12b", "gemma3:4b"]

SHOT_CLASSES = [
    "defensive block",
    "leave",
    "straight drive",
    "cover drive",
    "on drive",
    "square cut",
    "pull",
    "hook",
    "sweep",
    "reverse sweep",
    "flick",
    "lofted drive",
    "slog",
    "no shot visible",
]

PROMPT = (
    "These frames show one cricket delivery from the bowler's-end camera, in time order. "
    "Watch the striker (the batter facing the bowling). Classify the shot they play.\n"
    f"Choose exactly one label from this list: {', '.join(SHOT_CLASSES)}.\n"
    'Reply with JSON only: {"shot": "<label>", "confidence": <0.0-1.0>}. '
    'If you cannot see a batter playing a shot, use "no shot visible" with low confidence.'
)

_model_cache: str | None | bool = None


def pick_model() -> str | None:
    """Best available vision model on the local Ollama, cached per process."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache or None
    override = os.environ.get("CRICKET_VLM_MODEL")
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()
        available = {m["name"] for m in tags.get("models", [])}
        # names may appear with or without :latest
        available |= {n.split(":latest")[0] for n in available}
    except Exception:
        _model_cache = False
        return None
    if override:
        _model_cache = override
        return override
    for m in PREFERRED_MODELS:
        if m in available:
            _model_cache = m
            return m
    _model_cache = False
    return None


def keyframes(mezzanine: Path, t_start: float, t_end: float, n: int = 4) -> list[bytes]:
    """JPEG keyframes spread across the delivery window."""
    cap = cv2.VideoCapture(str(mezzanine))
    frames: list[bytes] = []
    for i in range(n):
        t = t_start + (i + 0.5) * (t_end - t_start) / n
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t) * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            frames.append(buf.tobytes())
    cap.release()
    return frames


def classify_shot(
    mezzanine: Path,
    t_start: float,
    t_end: float,
    model: str | None = None,
    timeout: float = 90.0,
    n_frames: int = 6,
) -> tuple[str | None, float]:
    """Returns (shot_type, confidence); (None, 0.0) when unavailable/unsure."""
    model = model or pick_model()
    if model is None:
        return None, 0.0
    frames = keyframes(mezzanine, t_start, t_end, n=n_frames)
    if not frames:
        return None, 0.0
    try:
        resp = httpx.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model,
                "prompt": PROMPT,
                "images": [base64.b64encode(f).decode() for f in frames],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        parsed = json.loads(resp.json().get("response", "{}"))
    except Exception:
        return None, 0.0
    shot = str(parsed.get("shot", "")).strip().lower()
    conf = float(parsed.get("confidence", 0.0) or 0.0)
    if shot not in SHOT_CLASSES or shot == "no shot visible":
        return None, 0.0
    return shot, round(min(1.0, max(0.0, conf)), 3)
