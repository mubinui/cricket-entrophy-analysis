"""Tests for the empirical-Bayes league priors.

The point of these priors is that a small sample should be read as a
deviation from the league, not as evidence in a vacuum, and that the report
should say how much of the answer came from the league.
"""

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest

from backend.entropy import estimators as est
from backend.entropy import priors
from backend.entropy.metrics import K, OUTCOME_CLASSES

# a league where dots and singles dominate -- nothing like uniform
LEAGUE_MIX = {"dot": 400, "1": 350, "2": 70, "3": 5, "4": 100, "6": 40, "W": 55}


@pytest.fixture
def con():
    """In-memory `deliveries` table shaped like the real view."""
    c = duckdb.connect()
    c.execute(
        """
        CREATE TABLE deliveries (
            batter_id VARCHAR, bowler_id VARCHAR, format VARCHAR,
            phase VARCHAR, bowler_kind VARCHAR, batter_hand VARCHAR,
            outcome_class VARCHAR
        )
        """
    )
    rows = []
    for outcome, n in LEAGUE_MIX.items():
        for i in range(n):
            rows.append(
                (f"bat{i % 40}", f"bwl{i % 20}", "T20",
                 "powerplay" if i % 2 else "death",
                 "pace" if i % 3 else "spin", "R", outcome)
            )
    c.executemany("INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return c


class TestPriorAlpha:
    def test_scales_to_requested_strength(self):
        a = priors.prior_alpha([400, 350, 70, 5, 100, 40, 55], strength=30.0)
        assert a.sum() == pytest.approx(30.0, rel=1e-6)

    def test_tracks_league_shape_not_uniform(self):
        a = priors.prior_alpha([400, 350, 70, 5, 100, 40, 55], strength=30.0)
        assert a[0] > a[4] > a[3]  # dots > fours > threes, as in the league

    def test_zero_probability_class_keeps_a_floor(self):
        """A league that has never seen a 3 must not make a 3 impossible."""
        a = priors.prior_alpha([500, 500, 0, 0, 0, 0, 0], strength=30.0)
        assert (a > 0).all()

    def test_degenerate_league_falls_back_to_uniform(self):
        a = priors.prior_alpha(np.zeros(K), strength=30.0)
        assert a == pytest.approx(np.full(K, 30.0 / K))

    def test_shrinkage_is_prior_share(self):
        assert priors.shrinkage(0, strength=30.0) == 1.0
        assert priors.shrinkage(30, strength=30.0) == pytest.approx(0.5)
        assert priors.shrinkage(2970, strength=30.0) == pytest.approx(0.01)


class TestBuild:
    def test_builds_marginal_and_context_cells(self, con):
        table = priors.build(con)
        ctx = set(table.to_pydict()["context"])
        assert priors.MARGINAL_KEY in ctx
        assert {"phase", "bowler_kind"} <= ctx

    def test_marginal_counts_match_the_league(self, con):
        d = priors.build(con).to_pylist()
        marginal = next(
            r for r in d if r["role"] == "batter" and r["context"] == priors.MARGINAL_KEY
        )
        assert marginal["balls"] == sum(LEAGUE_MIX.values())
        for cls, n in LEAGUE_MIX.items():
            assert marginal[cls] == n

    def test_context_cells_partition_the_marginal(self, con):
        d = priors.build(con).to_pylist()
        by_phase = [r for r in d if r["role"] == "batter" and r["context"] == "phase"]
        assert sum(r["balls"] for r in by_phase) == sum(LEAGUE_MIX.values())

    def test_missing_context_column_is_skipped_not_fatal(self, con):
        """length_bin only exists once video has been processed."""
        con.execute("CREATE VIEW v AS SELECT * EXCLUDE (phase) FROM deliveries")
        table = priors.build(con, table="v")
        assert table.num_rows > 0
        assert "phase" not in set(table.to_pydict()["context"])


class TestLeaguePriors:
    def test_absent_file_is_not_an_error(self, tmp_path):
        lp = priors.LeaguePriors.load(tmp_path / "nope.parquet")
        assert not lp.available
        assert lp.counts("T20", "batter") is None

    def test_falls_back_to_jeffreys_with_no_league(self, tmp_path):
        lp = priors.LeaguePriors.load(tmp_path / "nope.parquet")
        assert lp.alpha("T20", "batter") == pytest.approx(np.full(K, 0.5))

    def test_unknown_cell_falls_back_to_the_role_marginal(self, con, tmp_path):
        path = tmp_path / "p.parquet"
        pq.write_table(priors.build(con), path)
        lp = priors.LeaguePriors.load(path)
        specific = lp.counts("T20", "batter", "phase", "no_such_phase")
        marginal = lp.counts("T20", "batter")
        assert specific is not None
        assert np.array_equal(specific, marginal)

    def test_thin_league_cells_are_ignored(self, con, tmp_path):
        """Below MIN_LEAGUE_BALLS a 'league norm' is just more noise."""
        path = tmp_path / "p.parquet"
        pq.write_table(priors.build(con), path)
        lp = priors.LeaguePriors.load(path)
        assert all(c.sum() >= lp.MIN_LEAGUE_BALLS for c in lp._cells.values())

    def test_load_records_when_it_was_built(self, con, tmp_path):
        path = tmp_path / "p.parquet"
        pq.write_table(priors.build(con), path)
        assert priors.LeaguePriors.load(path).built_at is not None


class TestSmallSampleBehaviour:
    """The reason this module exists."""

    @pytest.fixture
    def league_alpha(self, con, tmp_path):
        path = tmp_path / "p.parquet"
        pq.write_table(priors.build(con), path)
        return priors.LeaguePriors.load(path).alpha("T20", "batter")

    def test_jeffreys_pulls_a_small_sample_toward_uniform(self, league_alpha):
        """A 40-ball blocker looks MORE unpredictable under Jeffreys than
        under the league prior -- exactly backwards for a scouting call."""
        counts = np.array([24, 12, 2, 0, 2, 0, 0])
        jeffreys = est.posterior_entropy(counts, alpha=0.5, n_draws=3000, seed=0)
        league = est.posterior_entropy(counts, alpha=league_alpha, n_draws=3000, seed=0)
        assert league["mean"] > jeffreys["mean"]

    def test_league_prior_reports_honest_shrinkage(self, league_alpha):
        counts = np.array([24, 12, 2, 0, 2, 0, 0])
        league = est.posterior_entropy(counts, alpha=league_alpha, n_draws=1000, seed=0)
        jeffreys = est.posterior_entropy(counts, alpha=0.5, n_draws=1000, seed=0)
        assert league["shrinkage"] == pytest.approx(30.0 / 70.0, abs=0.01)
        assert jeffreys["shrinkage"] < 0.1  # v1 claimed near-certainty from 40 balls

    def test_prior_washes_out_on_a_full_career(self, league_alpha):
        """A 3,000-ball player should barely feel the prior."""
        counts = np.array([1100, 1000, 200, 15, 300, 120, 165])
        r = est.posterior_entropy(counts, alpha=league_alpha, n_draws=1000, seed=0)
        plugin = est.entropy(counts, "plugin")
        assert r["shrinkage"] < 0.02
        assert r["mean"] == pytest.approx(plugin, abs=0.01)

    def test_two_players_with_identical_data_get_identical_priors(self, league_alpha):
        counts = np.array([10, 8, 1, 0, 1, 0, 0])
        a = est.posterior_entropy(counts, alpha=league_alpha, n_draws=500, seed=3)
        b = est.posterior_entropy(counts, alpha=league_alpha, n_draws=500, seed=3)
        assert a == b


def test_outcome_classes_are_the_parquet_schema():
    """Prior columns must stay aligned with the outcome alphabet."""
    assert priors.SCHEMA_COLUMNS[-K:] == OUTCOME_CLASSES
