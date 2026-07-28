"""Vision-layer tests on synthetic footage with a drawn, animated ball.

The synthetic renderer draws the pitch strip and animates a ball with a
direction kink at a controlled bounce fraction, so ball tracking, bounce
detection, and length binning can be asserted against ground truth without
any broadcast footage.
"""

import shutil
import sys
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="needs ffmpeg to render synthetic footage"
)

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


@pytest.fixture(scope="module")
def clip_factory(tmp_path_factory):
    from make_synthetic_broadcast import render

    d = tmp_path_factory.mktemp("vision")

    def make(bounce_frac: float) -> Path:
        out = d / f"clip_{int(bounce_frac * 100)}.mp4"
        if not out.exists():
            render(
                FIXTURES / "mini_match.json",
                out,
                seconds_per_ball=2.0,
                animate_ball=True,
                bounce_frac=bounce_frac,
            )
        return out

    return make


class TestPitchDetection:
    def test_pitch_box_found(self, clip_factory):
        import cv2

        from backend.video import vision

        cap = cv2.VideoCapture(str(clip_factory(0.45)))
        ok, frame = cap.read()
        cap.release()
        assert ok
        box = vision.pitch_box(frame)
        assert box is not None
        x, y, w, h = box
        # renderer draws the pitch at (460, 80) - (820, 600)
        assert abs(x - 460) < 30 and abs(y - 80) < 30
        assert abs((x + w) - 820) < 30 and abs((y + h) - 600) < 40


class TestBallTracking:
    @pytest.mark.parametrize(
        "bounce_frac,expected_bin",
        [(0.20, "full"), (0.45, "good"), (0.75, "short")],
    )
    def test_length_bin_recovered(self, clip_factory, bounce_frac, expected_bin):
        from backend.video import vision

        clip = clip_factory(bounce_frac)
        # each state lasts 2s; analyze the first delivery's window
        tag = vision.analyze_delivery(clip, 0.0, 2.0, batter_hand="R", use_yolo=False)
        assert tag.n_track_points >= vision.MIN_TRAJECTORY, "ball not tracked"
        assert tag.length_bin == expected_bin, (
            f"bounce at {bounce_frac} classified {tag.length_bin} "
            f"(frac_len={tag.bounce_frac_len})"
        )
        assert tag.confidence > 0.2

    def test_no_ball_no_tag(self, tmp_path):
        from make_synthetic_broadcast import render

        from backend.video import vision

        clip = tmp_path / "static.mp4"
        render(FIXTURES / "mini_match.json", clip, seconds_per_ball=1.0, animate_ball=False)
        tag = vision.analyze_delivery(clip, 0.0, 1.0, use_yolo=False)
        assert tag.length_bin is None
