"""VLM shot-classifier tests: graceful degradation always; live classification
only when a local Ollama with a vision Gemma is running."""

import shutil
from pathlib import Path

import httpx
import pytest

from backend.video import shot_vlm

FIXTURES = Path(__file__).parent / "fixtures"


def ollama_up() -> bool:
    try:
        httpx.get(f"{shot_vlm.OLLAMA_URL}/api/tags", timeout=2)
        return True
    except Exception:
        return False


class TestDegradation:
    def test_no_ollama_returns_none(self, monkeypatch):
        monkeypatch.setattr(shot_vlm, "OLLAMA_URL", "http://localhost:1")
        monkeypatch.setattr(shot_vlm, "_model_cache", None)
        assert shot_vlm.pick_model() is None
        shot, conf = shot_vlm.classify_shot(Path("/nonexistent.mp4"), 0, 1)
        assert shot is None and conf == 0.0

    def test_bad_video_returns_none(self):
        shot, conf = shot_vlm.classify_shot(Path("/nonexistent.mp4"), 0, 1, model="whatever")
        assert shot is None and conf == 0.0


@pytest.mark.skipif(
    not ollama_up() or shutil.which("ffmpeg") is None,
    reason="needs local Ollama + ffmpeg",
)
class TestLive:
    def test_model_pick(self, monkeypatch):
        monkeypatch.setattr(shot_vlm, "_model_cache", None)
        model = shot_vlm.pick_model()
        assert model is None or "gemma" in model

    def test_synthetic_has_no_shot(self, tmp_path, monkeypatch):
        """No batter in the synthetic frames -> the model must not invent a shot."""
        import sys

        sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
        from make_synthetic_broadcast import render

        monkeypatch.setattr(shot_vlm, "_model_cache", None)
        if shot_vlm.pick_model() is None:
            pytest.skip("no vision model available")
        clip = tmp_path / "synth.mp4"
        render(FIXTURES / "mini_match.json", clip, seconds_per_ball=1.0, animate_ball=True)
        shot, conf = shot_vlm.classify_shot(clip, 0.0, 2.0)
        # correct behaviours: refuse ("no shot visible" -> None) or very low confidence
        assert shot is None or conf <= 0.5
