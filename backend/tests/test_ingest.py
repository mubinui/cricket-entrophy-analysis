"""End-to-end parser test: mini_match.json -> delivery rows -> entropy values.

The fixture match is designed so the batter's outcome counts vs each bowler
match the hand-computed vectors in entropy_expected.yaml exactly.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from backend.entropy import estimators as est
from backend.ingest.cricsheet import OUTCOME_CLASSES, outcome_class, parse_match

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = yaml.safe_load((FIXTURES / "entropy_expected.yaml").read_text())["mini_match"]


@pytest.fixture(scope="module")
def parsed():
    raw = (FIXTURES / "mini_match.json").read_bytes()
    return parse_match("mini_match", raw)


def counts_vector(rows, batter_id, bowler_id=None) -> np.ndarray:
    c = Counter(
        r["outcome_class"]
        for r in rows
        if r["batter_id"] == batter_id
        and r["outcome_class"] is not None
        and (bowler_id is None or r["bowler_id"] == bowler_id)
    )
    return np.array([c.get(cls, 0) for cls in OUTCOME_CLASSES])


class TestParsing:
    def test_row_count_and_ids(self, parsed):
        rows, match_row, players = parsed
        assert len(rows) == 26  # 24 legal + 1 wide + 1 no-ball
        assert match_row["match_id"] == "mini_match"
        assert match_row["format"] == "T20"
        assert players["alice01"] == "Alice Aggarwal"
        assert rows[0]["delivery_id"] == "mini_match:1:0.1"

    def test_scorecard_reconciliation(self, parsed):
        rows, _, _ = parsed
        assert sum(r["runs_total"] for r in rows) == 46
        assert sum(r["runs_batter"] for r in rows) == 44
        assert sum(r["is_wicket"] for r in rows) == 1
        alice_balls = [r for r in rows if r["batter_id"] == "alice01" and not r["is_wide"]]
        assert len(alice_balls) == EXPECTED["balls_faced"]

    def test_wide_excluded_noball_included(self, parsed):
        rows, _, _ = parsed
        wides = [r for r in rows if r["is_wide"]]
        assert len(wides) == 1 and wides[0]["outcome_class"] is None
        noballs = [r for r in rows if r["extras_type"] == "noballs"]
        assert len(noballs) == 1 and noballs[0]["outcome_class"] == "dot"

    def test_phase_and_balls_faced(self, parsed):
        rows, _, _ = parsed
        assert all(r["phase"] == "powerplay" for r in rows)  # overs 0-3 in a T20
        first = rows[0]
        assert first["balls_faced_so_far"] == 0
        last_legal = [r for r in rows if not r["is_wide"]][-1]
        assert last_legal["balls_faced_so_far"] == 24  # 25th ball faced

    def test_wicket_mapping(self, parsed):
        rows, _, _ = parsed
        w = [r for r in rows if r["is_wicket"]][0]
        assert w["outcome_class"] == "W"
        assert w["wicket_kind"] == "bowled"
        assert w["dismissed_id"] == "alice01"


class TestOutcomeClass:
    def test_mapping_table(self):
        assert outcome_class(0, False, False) == "dot"
        assert outcome_class(1, False, False) == "1"
        assert outcome_class(6, False, False) == "6"
        assert outcome_class(0, False, True) == "W"
        assert outcome_class(4, True, False) is None  # wide never an outcome
        assert outcome_class(5, False, False) == "4"
        assert outcome_class(7, False, False) == "6"


class TestEntropyEndToEnd:
    def test_counts_match_fixture(self, parsed):
        rows, _, _ = parsed
        np.testing.assert_array_equal(
            counts_vector(rows, "alice01", "paul01"), EXPECTED["counts_vs_paul01"]
        )
        np.testing.assert_array_equal(
            counts_vector(rows, "alice01", "sam01"), EXPECTED["counts_vs_sam01"]
        )

    def test_entropy_values(self, parsed):
        rows, _, _ = parsed
        vs_paul = counts_vector(rows, "alice01", "paul01")
        vs_sam = counts_vector(rows, "alice01", "sam01")
        overall = counts_vector(rows, "alice01")
        table = np.vstack([vs_paul, vs_sam])

        assert est.entropy(vs_paul, "plugin") == pytest.approx(
            EXPECTED["plugin_vs_paul01"], abs=1e-8
        )
        assert est.entropy(vs_sam, "plugin") == pytest.approx(
            EXPECTED["plugin_vs_sam01"], abs=1e-8
        )
        assert est.entropy(overall, "plugin") == pytest.approx(
            EXPECTED["plugin_overall"], abs=1e-8
        )
        assert est.conditional_entropy(table, "plugin") == pytest.approx(
            EXPECTED["plugin_conditional_on_bowler"], abs=1e-8
        )
        assert est.mutual_information(table, "plugin") == pytest.approx(
            EXPECTED["plugin_mutual_information"], abs=1e-8
        )
