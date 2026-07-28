"""Video pipeline tests.

Unit layer: OCR text parsing, the state machine, and alignment against the
mini-match timeline — no video, no OCR engine.

Integration layer (synthetic-video): renders a fake broadcast from
mini_match.json, then runs the real ocrmac OCR + state machine + alignment.
Requires macOS Vision + ffmpeg; skipped if unavailable.
"""

import shutil
import sys
from pathlib import Path

import pytest

from backend.ingest.cricsheet import parse_match
from backend.video import alignment
from backend.video.segmentation import ocr_state

FIXTURES = Path(__file__).parent / "fixtures"


def mini_rows():
    rows, _, _ = parse_match("mini_match", (FIXTURES / "mini_match.json").read_bytes())
    return rows


class TestParseReading:
    def test_standard_overlay(self):
        r = ocr_state.parse_reading(["KKR 186/3", "Ov 14.2"], t=10.0)
        assert (r.runs, r.wkts, r.over, r.ball) == (186, 3, 14, 2)
        assert r.legal_balls == 86

    def test_wickets_first_order(self):
        r = ocr_state.parse_reading(["3-186", "14.2"], t=0)
        assert (r.runs, r.wkts) == (186, 3)

    def test_rejects_garbage(self):
        assert ocr_state.parse_reading(["LIVE", "REPLAY"], t=0) is None
        assert ocr_state.parse_reading(["186/3"], t=0) is None  # no overs -> None


class TestStateMachine:
    def _reading(self, t, runs, wkts, over, ball):
        return ocr_state.Reading(t=t, runs=runs, wkts=wkts, over=over, ball=ball)

    def test_debounce_requires_two_samples(self):
        rs = [
            self._reading(0.0, 0, 0, 0, 0),
            self._reading(0.5, 0, 0, 0, 0),
            self._reading(1.0, 99, 9, 9, 3),  # single-frame misread
            self._reading(1.5, 0, 0, 0, 1),
            self._reading(2.0, 0, 0, 0, 1),
        ]
        stable = ocr_state.debounce(rs)
        assert [(s.runs, s.ball) for s in stable] == [(0, 0), (0, 1)]

    def test_legal_delivery_event(self):
        states = [self._reading(0, 0, 0, 0, 0), self._reading(5, 4, 0, 0, 1)]
        (e,) = ocr_state.delivery_events(states)
        assert (e.over, e.ball_legal, e.runs_delta, e.is_extra_only) == (0, 1, 4, False)

    def test_over_rollover(self):
        states = [self._reading(0, 10, 1, 0, 5), self._reading(5, 11, 1, 1, 0)]
        (e,) = ocr_state.delivery_events(states)
        assert (e.over, e.ball_legal) == (0, 6)

    def test_wide_is_extra_only_event(self):
        states = [self._reading(0, 10, 0, 2, 3), self._reading(5, 11, 0, 2, 3)]
        (e,) = ocr_state.delivery_events(states)
        assert e.is_extra_only

    def test_replay_frozen_counter_no_event(self):
        states = [self._reading(0, 10, 0, 2, 3), self._reading(5, 10, 0, 2, 3)]
        assert ocr_state.delivery_events(states) == []


class TestOcrOutcomes:
    """Video-native outcomes: footage with no Cricsheet match (age-group /
    domestic games) still yields the {dot,1,2,3,4,6,W} alphabet from the
    scoreboard deltas alone."""

    def test_outcome_mapping(self):
        f = alignment.ocr_outcome_class
        assert f(0, 0) == "dot"
        assert [f(n, 0) for n in (1, 2, 3, 4, 6)] == ["1", "2", "3", "4", "6"]
        assert f(5, 0) == "4"  # same folding as cricsheet.outcome_class
        assert f(7, 0) == "6"
        assert f(4, 1) == "W"  # wicket wins over runs

    def _event(self, t, over, ball, runs_delta, wkt_delta, cum_runs, cum_wkts):
        return ocr_state.DeliveryEvent(
            t=t, over=over, ball_legal=ball, runs_delta=runs_delta,
            wkt_delta=wkt_delta, cum_runs=cum_runs, cum_wkts=cum_wkts,
            is_extra_only=False,
        )

    def test_unmatched_events_keep_ocr_outcomes(self):
        events = [
            self._event(3.0, 0, 1, 4, 0, 4, 0),
            self._event(6.0, 0, 2, 0, 1, 4, 1),
        ]
        rows = alignment.align_innings(events, timeline=[])
        assert [r["outcome_class"] for r in rows] == ["4", "W"]
        assert all(r["outcome_source"] == "ocr" for r in rows)
        assert all(r["delivery_id"] is None for r in rows)

    def test_aligned_events_prefer_cricsheet(self):
        timeline = alignment.build_timeline(mini_rows())
        events = []
        for rec in timeline:
            if rec["is_wide"] or rec["is_noball"]:
                continue
            events.append(
                self._event(
                    rec["legal_after"] * 3.0,
                    (rec["legal_after"] - 1) // 6,
                    (rec["legal_after"] - 1) % 6 + 1,
                    rec["runs_total"],
                    1 if rec["is_wicket"] else 0,
                    rec["cum_runs"],
                    rec["cum_wkts"],
                )
            )
        rows = alignment.align_innings(events, timeline)
        assert all(r["outcome_source"] == "cricsheet" for r in rows if r["delivery_id"])

    def test_infer_innings_scoreboard_reset(self):
        events = [
            self._event(3.0, 18, 5, 1, 0, 160, 4),
            self._event(6.0, 18, 6, 4, 0, 164, 4),
            self._event(200.0, 0, 1, 0, 0, 0, 0),  # hard reset: 2nd innings
            self._event(203.0, 0, 2, 6, 0, 6, 0),
        ]
        assert alignment.infer_innings(events) == [1, 1, 2, 2]


class TestAlignment:
    def test_mini_match_full_alignment(self):
        timeline = alignment.build_timeline(mini_rows())
        # perfect OCR: one event per legal delivery with exact cumulative score
        events = []
        for rec in timeline:
            if rec["is_wide"] or rec["is_noball"]:
                continue
            events.append(
                ocr_state.DeliveryEvent(
                    t=rec["legal_after"] * 3.0,
                    over=(rec["legal_after"] - 1) // 6,
                    ball_legal=(rec["legal_after"] - 1) % 6 + 1,
                    runs_delta=rec["runs_total"],
                    wkt_delta=1 if rec["is_wicket"] else 0,
                    cum_runs=rec["cum_runs"],
                    cum_wkts=rec["cum_wkts"],
                    is_extra_only=False,
                )
            )
        aligned = alignment.align_innings(events, timeline)
        assert len(aligned) == 24  # legal deliveries in the fixture
        # the wide/no-ball rows shift cumulative runs; every legal ball still validates
        full = [a for a in aligned if a["align_conf"] == 1.0]
        assert len(full) >= 22
        assert all(a["delivery_id"] for a in aligned)
        w = [a for a in aligned if a["outcome_class"] == "W"]
        assert len(w) == 1 and w[0]["over"] == 3

    def test_misread_gets_low_confidence(self):
        timeline = alignment.build_timeline(mini_rows())
        bad = ocr_state.DeliveryEvent(
            t=3.0, over=0, ball_legal=1, runs_delta=0,
            cum_runs=55, cum_wkts=5, wkt_delta=0, is_extra_only=False,
        )
        (row,) = alignment.align_innings([bad], timeline)
        assert row["align_conf"] < 1.0


class TestVideoEventsStore:
    def test_write_deliveries_emits_parquet_twin(self, tmp_path, monkeypatch):
        import pyarrow.parquet as pq

        from backend.video import store

        monkeypatch.setattr(store, "VIDEOS_DIR", tmp_path)
        (tmp_path / "vid1").mkdir()
        rows = [
            {
                "t_score_change": 12.5, "innings": 1, "over": 0, "ball_legal": 1,
                "ocr_runs_delta": 4, "ocr_cum_runs": 4, "ocr_cum_wkts": 0,
                "delivery_id": None, "batter": None, "bowler": None,
                "outcome_class": "4", "outcome_source": "ocr", "align_conf": 0.0,
            }
        ]
        store.write_deliveries("vid1", rows)
        t = pq.read_table(tmp_path / "vid1" / "video_events.parquet")
        assert t.num_rows == 1
        rec = t.to_pylist()[0]
        assert rec["video_id"] == "vid1"
        assert (rec["outcome_class"], rec["outcome_source"]) == ("4", "ocr")
        assert rec["delivery_id"] is None

        # an empty rerun must not leave a stale parquet behind
        store.write_deliveries("vid1", [])
        assert not (tmp_path / "vid1" / "video_events.parquet").exists()


class TestVideoViews:
    """DuckDB views over the per-video parquets: unaligned rows must survive
    dedupe on their composite key, old tag files (pre-composite-key) must not
    crash, and video_deliveries must fuse outcomes with vision tags."""

    @pytest.fixture()
    def videos_dir(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        # old-style tags (before innings/over/ball_legal existed): aligned only
        old = tmp_path / "oldvid"
        old.mkdir()
        pq.write_table(
            pa.Table.from_pylist(
                [{"delivery_id": "m1-1-0-1", "video_id": "oldvid",
                  "length_bin": "full", "ball_conf": 0.9}]
            ),
            old / "video_tags.parquet",
        )

        # new-style: two unaligned deliveries (delivery_id NULL) + events
        new = tmp_path / "newvid"
        new.mkdir()
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"delivery_id": None, "video_id": "newvid", "innings": 1,
                     "over": 0, "ball_legal": 1, "footwork": "front", "ball_conf": 0.5},
                    {"delivery_id": None, "video_id": "newvid", "innings": 1,
                     "over": 0, "ball_legal": 2, "footwork": "back", "ball_conf": 0.5},
                ]
            ),
            new / "video_tags.parquet",
        )
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"video_id": "newvid", "innings": 1, "over": 0, "ball_legal": 1,
                     "outcome_class": "4", "outcome_source": "ocr", "align_conf": 0.0},
                    {"video_id": "newvid", "innings": 1, "over": 0, "ball_legal": 2,
                     "outcome_class": "W", "outcome_source": "ocr", "align_conf": 0.0},
                ]
            ),
            new / "video_events.parquet",
        )
        return tmp_path

    def test_unaligned_tags_survive_dedupe(self, videos_dir):
        import duckdb

        from backend.app.db import duck

        con = duckdb.connect()
        duck.create_video_views(con, videos_dir)
        # the NULL delivery_ids must not collapse into one partition
        assert con.execute(
            "SELECT COUNT(*) FROM video_tags WHERE video_id = 'newvid'"
        ).fetchone()[0] == 2
        # old-style file still readable, NULL-filled composite key columns
        assert con.execute(
            "SELECT length_bin, innings FROM video_tags WHERE video_id = 'oldvid'"
        ).fetchone() == ("full", None)

    def test_video_deliveries_fuses_outcomes_and_tags(self, videos_dir):
        import duckdb

        from backend.app.db import duck

        con = duckdb.connect()
        duck.create_video_views(con, videos_dir)
        rows = con.execute(
            """
            SELECT ball_legal, outcome_class, footwork FROM video_deliveries
            WHERE video_id = 'newvid' ORDER BY ball_legal
            """
        ).fetchall()
        assert rows == [(1, "4", "front"), (2, "W", "back")]

    def test_empty_dir_yields_empty_views(self, tmp_path):
        import duckdb

        from backend.app.db import duck

        con = duckdb.connect()
        duck.create_video_views(con, tmp_path)
        assert con.execute("SELECT COUNT(*) FROM video_deliveries").fetchone()[0] == 0


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("ffmpeg") is None,
    reason="needs macOS Vision OCR + ffmpeg",
)
class TestSyntheticVideoEndToEnd:
    @pytest.fixture(scope="class")
    def synthetic(self, tmp_path_factory):
        sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
        from make_synthetic_broadcast import render

        out = tmp_path_factory.mktemp("video") / "synthetic.mp4"
        render(FIXTURES / "mini_match.json", out, seconds_per_ball=2.0)
        return out

    def test_ocr_to_alignment(self, synthetic):
        readings = ocr_state.sample_readings(synthetic)
        assert len(readings) > 20, "OCR failed to read the synthetic overlay"
        stable = ocr_state.debounce(readings)
        events = ocr_state.delivery_events(stable)
        legal = [e for e in events if not e.is_extra_only]
        assert len(legal) >= 22  # 24 legal balls; tolerate <=2 boundary misses

        timeline = alignment.build_timeline(mini_rows())
        aligned = alignment.align_innings(events, timeline)
        matched = [a for a in aligned if a["delivery_id"]]
        assert len(matched) >= 22
        validated = [a for a in matched if a["align_conf"] == 1.0]
        assert len(validated) / len(matched) >= 0.85
