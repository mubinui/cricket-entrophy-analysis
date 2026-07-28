"""Statistical calibration of the entropy engine.

The unit tests elsewhere check that each function computes what its formula
says. These check something different and, for this project, more important:
that the numbers the app *reports* mean what the UI claims they mean.

v1 shipped a real defect that no unit test could have caught -- plugin mutual
information over ~20 bowling styles reads ~0.09 bits on data with exactly
zero association, while the frontend called anything above 0.03 a "large"
matchup effect. Every one of those readouts was noise. The class below,
`TestMutualInformationCalibration`, is the regression guard: it asserts the
old estimator's false-positive rate is catastrophic AND that the new one is
nominal, so nobody can quietly revert to the raw number.

These are Monte Carlo tests. Every one seeds its own generator, so they are
deterministic; tolerances are set wide enough to survive an estimator change
that is still correct, and tight enough to fail a real regression.
"""

import math

import numpy as np
import pytest

from backend.entropy import estimators as est
from backend.entropy import priors, sequence
from backend.entropy.metrics import K

# A realistic T20 batter: mostly dots and singles, occasional boundary, rare
# wicket. Bias behaves very differently on this than on a uniform alphabet,
# and this is the shape the app actually sees.
BATTER_P = np.array([0.36, 0.36, 0.06, 0.01, 0.13, 0.05, 0.03])
BATTER_P = BATTER_P / BATTER_P.sum()
TRUE_H = float(-(BATTER_P * np.log2(BATTER_P)).sum())


def _draws(n: int, trials: int, seed: int, p: np.ndarray = BATTER_P) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, p, size=trials)


class TestPointEstimatorBias:
    """Small samples are the whole point of the pivot; bias there matters."""

    @pytest.mark.parametrize("n", [40, 60, 200])
    def test_plugin_is_materially_biased_low(self, n):
        """Documents the problem the other estimators exist to solve."""
        bias = est._entropy_rows(_draws(n, 2000, seed=1), "plugin").mean() - TRUE_H
        assert bias < -0.02

    @pytest.mark.parametrize("n", [40, 60, 200])
    def test_corrections_beat_plugin_at_every_size(self, n):
        draws = _draws(n, 2000, seed=2)
        plugin = abs(est._entropy_rows(draws, "plugin").mean() - TRUE_H)
        for estimator in ("miller_madow", "grassberger", "dirichlet"):
            corrected = abs(est._entropy_rows(draws, estimator).mean() - TRUE_H)
            assert corrected < plugin, f"{estimator} is no better than plugin at N={n}"

    def test_grassberger_bias_is_small_at_scouting_sample_sizes(self):
        """60 balls is roughly one age-group innings of footage."""
        bias = est._entropy_rows(_draws(60, 4000, seed=3), "grassberger").mean() - TRUE_H
        assert abs(bias) < 0.03

    def test_every_estimator_converges_at_large_n(self):
        draws = _draws(20_000, 200, seed=4)
        for estimator in est.ESTIMATORS:
            bias = est._entropy_rows(draws, estimator).mean() - TRUE_H
            assert abs(bias) < 0.005, f"{estimator} has not converged"


class TestIntervalCoverage:
    """A 95% interval must contain the truth about 95% of the time."""

    @pytest.mark.parametrize("n", [60, 200])
    def test_posterior_interval_is_calibrated(self, n):
        rng = np.random.default_rng(10)
        hits = 0
        trials = 400
        for s in range(trials):
            counts = rng.multinomial(n, BATTER_P)
            r = est.posterior_entropy(counts, alpha=0.5, n_draws=600, seed=s)
            hits += r["ci_lo"] <= TRUE_H <= r["ci_hi"]
        assert 0.90 <= hits / trials <= 0.99

    def test_bootstrap_under_covers_where_the_posterior_does_not(self):
        """Why v2 stopped using the bootstrap.

        Resampling from the MLE inherits the MLE's downward bias, so the
        interval sits too low and misses the truth far more than 5% of the
        time on exactly the small cells this app cares about.
        """
        rng = np.random.default_rng(11)
        boot = post = 0
        trials = 300
        for s in range(trials):
            counts = rng.multinomial(40, BATTER_P)
            lo, hi = est.bootstrap_ci(counts, "miller_madow", n_boot=400, seed=s)
            boot += lo <= TRUE_H <= hi
            r = est.posterior_entropy(counts, alpha=0.5, n_draws=600, seed=s)
            post += r["ci_lo"] <= TRUE_H <= r["ci_hi"]
        assert boot / trials < 0.92
        assert post / trials > boot / trials

    def test_interval_width_shrinks_like_root_n(self):
        widths = []
        for n in (100, 400, 1600):
            r = est.posterior_entropy(
                np.round(BATTER_P * n).astype(int), alpha=0.5, n_draws=2000, seed=5
            )
            widths.append(r["ci_hi"] - r["ci_lo"])
        for a, b in zip(widths, widths[1:]):
            assert 1.6 < a / b < 2.6  # doubling root-N should roughly halve it


class TestMutualInformationCalibration:
    """THE v1 regression guard. Do not loosen without reading the docstring."""

    @staticmethod
    def _independent_table(n_contexts: int, per_context: int, seed: int) -> np.ndarray:
        """Context carries exactly zero information about the outcome."""
        rng = np.random.default_rng(seed)
        return np.vstack([rng.multinomial(per_context, BATTER_P) for _ in range(n_contexts)])

    def test_v1_plugin_mi_fires_on_pure_noise(self):
        """20 bowling styles, 1,000 balls, TRUE MI = 0.

        The v1 UI thresholds were: < 0.01 "small", < 0.03 "moderate", else
        "large". Plugin MI lands past all of them on noise alone.
        """
        values = [
            est.mutual_information(self._independent_table(20, 50, s), "plugin")
            for s in range(80)
        ]
        assert np.mean(values) > 0.05
        assert np.mean([v > 0.03 for v in values]) > 0.95  # ~always reads "large"

    def test_v2_excess_does_not(self):
        excess, significant = [], 0
        for s in range(80):
            r = est.mi_with_null(self._independent_table(20, 50, s), n_perm=200, seed=s)
            excess.append(r["mi_excess"])
            significant += r["p_value"] < 0.05
        assert np.mean(excess) < 0.02
        assert significant / 80 <= 0.15  # nominal 5%, allowing Monte Carlo slack

    @pytest.mark.parametrize("n_contexts,per_context", [(2, 500), (20, 50), (20, 15)])
    def test_false_positive_rate_holds_across_table_shapes(self, n_contexts, per_context):
        """Bias grows with context count; the null must absorb all of it."""
        significant = sum(
            est.mi_with_null(
                self._independent_table(n_contexts, per_context, s), n_perm=200, seed=s
            )["p_value"]
            < 0.05
            for s in range(60)
        )
        assert significant / 60 <= 0.15

    def test_real_effects_are_still_detected(self):
        """A calibrated test is worthless if it has no power."""
        easy = np.array([0.55, 0.25, 0.04, 0.01, 0.09, 0.04, 0.02])
        hard = np.array([0.25, 0.33, 0.07, 0.02, 0.18, 0.09, 0.06])
        rng = np.random.default_rng(21)
        detected = 0
        for s in range(60):
            table = np.vstack(
                [rng.multinomial(50, easy if i % 2 else hard) for i in range(20)]
            )
            detected += est.mi_with_null(table, n_perm=200, seed=s)["p_value"] < 0.05
        assert detected / 60 > 0.80

    def test_conditional_mi_does_not_invent_effects_either(self):
        rng = np.random.default_rng(31)
        table3d = np.array(
            [
                [rng.multinomial(60, BATTER_P) for _ in range(4)]
                for _ in range(3)
            ],
            dtype=np.float64,
        )
        assert est.conditional_mutual_information(table3d, "miller_madow") < 0.06


class TestSequenceCalibration:
    """Sequence structure must not appear in memoryless data."""

    def test_memoryless_streams_are_not_called_patterned(self):
        flagged = 0
        trials = 40
        for s in range(trials):
            seq = list(np.random.default_rng(100 + s).choice(K, size=1500, p=BATTER_P))
            flagged += bool(sequence.sequence_metrics([seq], n_perm=200, seed=s)["patterned"])
        assert flagged / trials <= 0.15

    def test_genuinely_patterned_streams_are(self):
        """A batter who always answers a dot with a single."""
        rng = np.random.default_rng(200)
        detected = 0
        trials = 20
        for _ in range(trials):
            seq, prev = [], 0
            for _ in range(1500):
                if prev == 0 and rng.random() < 0.75:
                    prev = 1
                else:
                    prev = int(rng.choice(K, p=BATTER_P))
                seq.append(prev)
            detected += bool(sequence.sequence_metrics([seq], n_perm=200)["patterned"])
        assert detected / trials > 0.85


class TestLeaguePriorCalibration:
    """The prior should help small samples without distorting large ones."""

    ALPHA = priors.prior_alpha(BATTER_P * 1000, strength=30.0)

    def test_league_prior_lowers_error_on_small_samples(self):
        """Partial pooling trades a little bias for a lot of variance."""
        rng = np.random.default_rng(41)
        err_jeffreys, err_league = [], []
        for s in range(400):
            counts = rng.multinomial(40, BATTER_P)
            err_jeffreys.append(
                est.posterior_entropy(counts, alpha=0.5, n_draws=400, seed=s)["mean"] - TRUE_H
            )
            err_league.append(
                est.posterior_entropy(counts, alpha=self.ALPHA, n_draws=400, seed=s)["mean"]
                - TRUE_H
            )
        rmse = lambda e: math.sqrt(float(np.mean(np.square(e))))  # noqa: E731
        assert rmse(err_league) < rmse(err_jeffreys)

    def test_league_prior_is_negligible_on_full_careers(self):
        counts = np.round(BATTER_P * 5000).astype(int)
        jeffreys = est.posterior_entropy(counts, alpha=0.5, n_draws=1000, seed=0)["mean"]
        league = est.posterior_entropy(counts, alpha=self.ALPHA, n_draws=1000, seed=0)["mean"]
        assert abs(league - jeffreys) < 0.01

    def test_shrinkage_is_reported_honestly(self):
        for n, expected in ((0, 1.0), (30, 0.5), (270, 0.1)):
            counts = np.round(BATTER_P * n).astype(int)
            counts[0] += n - counts.sum()  # keep the total exact
            r = est.posterior_entropy(counts, alpha=self.ALPHA, n_draws=100, seed=0)
            assert r["shrinkage"] == pytest.approx(expected, abs=0.02)
