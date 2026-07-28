"""Tests for order-aware predictability.

The two things that can silently go wrong here are (a) pairing balls that
were never actually consecutive, which manufactures structure, and (b)
reporting the raw transition-table MI, which manufactures structure too.
"""

import numpy as np
import pytest

from backend.entropy import sequence
from backend.entropy.metrics import K, OUTCOME_CLASSES

DOT, ONE, TWO, FOUR, SIX = 0, 1, 2, 4, 5


def _alternating(n: int) -> list[int]:
    return [DOT if i % 2 == 0 else FOUR for i in range(n)]


def _iid(n: int, seed: int = 0) -> list[int]:
    p = np.array([0.36, 0.36, 0.06, 0.01, 0.13, 0.05, 0.03])
    return list(np.random.default_rng(seed).choice(K, size=n, p=p / p.sum()))


class TestTransitionCounts:
    def test_counts_adjacent_pairs(self):
        t = sequence.transition_counts([[DOT, ONE, DOT]])
        assert t[DOT, ONE] == 1 and t[ONE, DOT] == 1 and t.sum() == 2

    def test_never_pairs_across_segments(self):
        """The last ball of one innings does not precede the first of the next."""
        split = sequence.transition_counts([[DOT, ONE], [FOUR, SIX]])
        joined = sequence.transition_counts([[DOT, ONE, FOUR, SIX]])
        assert split.sum() == 2
        assert joined.sum() == 3
        assert split[ONE, FOUR] == 0 and joined[ONE, FOUR] == 1

    def test_single_ball_segments_contribute_nothing(self):
        assert sequence.transition_counts([[DOT], [FOUR], [SIX]]).sum() == 0

    def test_no_segments(self):
        assert sequence.transition_counts([]).sum() == 0
        assert sequence.n_pairs([]) == 0


class TestSequenceMetrics:
    def test_perfect_alternation_is_fully_predictable(self):
        r = sequence.sequence_metrics([_alternating(600)], n_perm=200)
        # not exactly 0: a Jeffreys prior on each transition row declines to
        # call any outcome impossible, leaving ~0.1 bits of residual on 300
        # observations. That floor is the prior being honest, not a bug.
        assert r["entropy_rate"] < 0.15
        # ~1 bit for two equally likely outcomes, plus a little from the same
        # prior spreading a sliver of mass over the five unseen classes
        assert 0.95 < r["marginal_entropy"] < 1.15
        assert r["predictability_gain"] > 0.9
        assert r["patterned"] is True
        assert r["repeat_rate"] == pytest.approx(0.0, abs=1e-9)

    def test_independent_balls_show_no_structure(self):
        """The regression guard: a memoryless stream must not look patterned."""
        r = sequence.sequence_metrics([_iid(3000, seed=1)], n_perm=300)
        assert r["predictability_gain"] < 0.01
        assert r["predictability_p_value"] > 0.05
        assert r["patterned"] is False

    def test_raw_transition_mi_is_biased_where_the_null_is_not(self):
        """Why `predictability_gain` is not just marginal - rate.

        49 transition cells over ~600 pairs leaves visible plugin bias; the
        permutation null removes it.
        """
        from backend.entropy import estimators as est

        segments = [_iid(600, seed=7)]
        t = sequence.transition_counts(segments)
        raw = est.mutual_information(t, "plugin")
        corrected = est.mi_with_null(t, n_perm=300, seed=0)["mi_excess"]
        assert raw > 0.02
        assert corrected < raw / 2

    def test_marginal_never_below_the_conditional_rate(self):
        """Both must use one estimator, else the pair reads as negative info."""
        for seed in range(5):
            r = sequence.sequence_metrics([_iid(2000, seed=seed)], n_perm=100)
            assert r["marginal_entropy"] >= r["entropy_rate"] - 1e-9

    def test_thin_data_declines_to_answer(self):
        r = sequence.sequence_metrics([_iid(30, seed=0)], n_perm=50)
        assert r["entropy_rate"] is None
        assert r["predictability_gain"] is None
        assert "back-to-back" in r["note"]

    def test_repeat_rate_matches_the_transitions(self):
        r = sequence.sequence_metrics([[DOT, DOT, DOT, FOUR]], n_perm=10)
        assert r["repeat_rate"] == pytest.approx(2 / 3)

    def test_empty_input(self):
        r = sequence.sequence_metrics([], n_perm=10)
        assert r["n_balls"] == 0 and r["n_pairs"] == 0 and r["entropy_rate"] is None


class TestDotRuns:
    def test_counts_run_lengths(self):
        # runs of 1, 3 and 2 dots, the last one closed by the sentinel
        r = sequence.dot_run_entropy([[DOT, FOUR, DOT, DOT, DOT, ONE, DOT, DOT]])
        assert r["n_runs"] == 3
        assert r["counts"] == [1, 1, 1, 0, 0, 0]

    def test_buckets_long_runs_together(self):
        r = sequence.dot_run_entropy([[DOT] * 9 + [FOUR]])
        assert r["counts"] == [0, 0, 0, 0, 0, 1]

    def test_constant_run_length_is_zero_entropy(self):
        """Always breaking the squeeze on the third dot = fully exploitable."""
        r = sequence.dot_run_entropy([[DOT, DOT, DOT, FOUR] * 20])
        assert r["value"] == pytest.approx(0.0, abs=1e-9)
        assert r["mean_run"] == pytest.approx(3.0)

    def test_no_dots_at_all(self):
        r = sequence.dot_run_entropy([[FOUR, SIX, FOUR]])
        assert r["n_runs"] == 0 and r["value"] is None


class TestSegmentation:
    ROWS = [
        # match, innings, over, outcome
        ("m1", 1, 0, "dot"), ("m1", 1, 0, "1"), ("m1", 1, 1, "4"),
        ("m1", 2, 0, "dot"), ("m1", 2, 0, "6"),
        ("m2", 1, 0, "dot"), ("m2", 1, 0, "dot"),
    ]

    def test_batter_segments_by_innings(self):
        segs = sequence.segments_from_rows(self.ROWS, "batter")
        assert [len(s) for s in segs] == [3, 2, 2]

    def test_bowler_segments_by_over(self):
        """Balls between a bowler's overs were somebody else's."""
        segs = sequence.segments_from_rows(self.ROWS, "bowler")
        assert [len(s) for s in segs] == [2, 2, 2]  # the lone over-1 ball is dropped

    def test_unknown_outcomes_are_skipped(self):
        rows = [("m1", 1, 0, "dot"), ("m1", 1, 0, "wide"), ("m1", 1, 0, "1")]
        assert sequence.segments_from_rows(rows, "batter") == [[0, 1]]

    def test_outcomes_map_to_alphabet_positions(self):
        rows = [("m", 1, 0, c) for c in OUTCOME_CLASSES]
        assert sequence.segments_from_rows(rows, "batter") == [list(range(K))]
