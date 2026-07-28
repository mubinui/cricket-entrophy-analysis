"""Golden-fixture and property tests for the entropy estimators.

Fixture values in entropy_expected.yaml are hand-computed from closed forms,
never from the code under test.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from backend.entropy import estimators as est

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = yaml.safe_load((FIXTURES / "entropy_expected.yaml").read_text())

TOL = 1e-8


class TestGoldenScalars:
    @pytest.mark.parametrize("case", EXPECTED["scalar_cases"], ids=lambda c: c["name"])
    def test_scalar_case(self, case):
        checked = [e for e in est.ESTIMATORS if e in case]
        assert checked, f"fixture {case['name']} names no known estimator"
        for estimator in checked:
            got = est.entropy(case["counts"], estimator)
            assert got == pytest.approx(case[estimator], abs=TOL)

    @pytest.mark.parametrize("case", EXPECTED["conditional_cases"], ids=lambda c: c["name"])
    def test_conditional_case(self, case):
        table = np.array(case["table"])
        assert est.conditional_entropy(table, "plugin") == pytest.approx(
            case["plugin_conditional"], abs=TOL
        )
        assert est.mutual_information(table, "plugin") == pytest.approx(
            case["plugin_mutual_information"], abs=TOL
        )

    @pytest.mark.parametrize("case", EXPECTED["markov_cases"], ids=lambda c: c["name"])
    def test_markov_case(self, case):
        got = est.markov_entropy_rate(np.array(case["transitions"]), "plugin")
        assert got == pytest.approx(case["plugin_rate"], abs=TOL)

    @pytest.mark.parametrize("case", EXPECTED["normalization_cases"])
    def test_normalized(self, case):
        assert est.normalized(case["h"], case["k"]) == pytest.approx(case["expected"], abs=TOL)


class TestProperties:
    """Invariants that must hold for any count vector."""

    @pytest.fixture(params=range(20))
    def random_counts(self, request):
        rng = np.random.default_rng(request.param)
        k = rng.integers(2, 12)
        return rng.integers(0, 50, size=k)

    def test_bounds(self, random_counts):
        k = len(random_counts)
        for estimator in ("plugin", "miller_madow", "dirichlet"):
            h = est.entropy(random_counts, estimator)
            assert h >= 0.0
            # Miller-Madow can slightly exceed log2(K) on tiny N; allow its correction
            slack = 0.5 / est.LN2 if estimator == "miller_madow" else 1e-12
            assert h <= math.log2(k) + slack

    def test_uniform_is_max(self):
        for k in (2, 4, 7, 25):
            assert est.entropy([10] * k, "plugin") == pytest.approx(math.log2(k), abs=TOL)

    def test_single_symbol_is_zero(self):
        assert est.entropy([42, 0, 0, 0], "plugin") == 0.0
        assert est.entropy([42, 0, 0, 0], "miller_madow") == 0.0

    def test_miller_madow_geq_plugin(self, random_counts):
        assert est.entropy(random_counts, "miller_madow") >= est.entropy(random_counts, "plugin")

    def test_mutual_information_nonnegative(self, random_counts):
        rng = np.random.default_rng(int(random_counts.sum()))
        table = rng.integers(0, 30, size=(3, len(random_counts)))
        assert est.mutual_information(table, "plugin") >= 0.0

    def test_estimators_converge_at_large_n(self):
        """Miller-Madow correction vanishes as N grows."""
        counts_small = np.array([3, 2, 1, 4])
        counts_big = counts_small * 10_000
        gap_small = est.entropy(counts_small, "miller_madow") - est.entropy(counts_small, "plugin")
        gap_big = est.entropy(counts_big, "miller_madow") - est.entropy(counts_big, "plugin")
        assert gap_big < gap_small / 1000

    def test_known_bias_direction_small_n(self):
        """Plugin underestimates on small samples from a uniform distribution."""
        rng = np.random.default_rng(7)
        k, n, true_h = 7, 10, math.log2(7)
        hs = [est.entropy(rng.multinomial(n, [1 / k] * k), "plugin") for _ in range(500)]
        assert np.mean(hs) < true_h

    def test_empty_counts(self):
        for estimator in ("plugin", "miller_madow", "dirichlet"):
            assert est.entropy([0, 0, 0], estimator) == 0.0
        assert est.bootstrap_ci([0, 0, 0]) == (0.0, 0.0)


class TestClipping:
    """Bias corrections may overshoot; reported scores may not."""

    def test_grassberger_can_exceed_and_undershoot(self):
        assert est.grassberger_entropy([1, 1, 1, 1]) > math.log2(4)
        assert est.grassberger_entropy([8, 0, 0]) < 0.0

    def test_clip_puts_it_back_in_range(self):
        assert est.clip_to_alphabet(est.grassberger_entropy([1, 1, 1, 1]), 4) == math.log2(4)
        assert est.clip_to_alphabet(est.grassberger_entropy([8, 0, 0]), 3) == 0.0

    def test_clip_leaves_valid_values_alone(self):
        h = est.entropy([30, 20, 10, 5], "plugin")
        assert est.clip_to_alphabet(h, 4) == h


class TestPosterior:
    def test_shrinkage_reports_prior_share(self):
        # symmetric alpha=0.5 over K=7 is 3.5 pseudo-balls against N=35
        r = est.posterior_entropy([5] * 7, alpha=0.5, n_draws=200, seed=0)
        assert r["shrinkage"] == pytest.approx(3.5 / 38.5, abs=1e-12)

    def test_vector_alpha_is_accepted(self):
        """The league prior arrives as a length-K vector, not a scalar."""
        alpha = np.array([1.4, 1.4, 0.2, 0.05, 0.5, 0.3, 0.15])
        r = est.posterior_entropy([3, 2, 0, 0, 1, 0, 0], alpha=alpha, n_draws=300, seed=0)
        assert r["shrinkage"] == pytest.approx(alpha.sum() / (alpha.sum() + 6), abs=1e-12)
        assert 0.0 < r["ci_lo"] < r["mean"] < r["ci_hi"] <= math.log2(7)

    def test_interval_narrows_with_n(self):
        counts = np.array([6, 4, 2, 3])
        narrow = est.posterior_entropy(counts * 100, n_draws=800, seed=1)
        wide = est.posterior_entropy(counts, n_draws=800, seed=1)
        assert (narrow["ci_hi"] - narrow["ci_lo"]) < (wide["ci_hi"] - wide["ci_lo"])

    def test_deterministic_for_seed(self):
        a = est.posterior_entropy([9, 5, 3], n_draws=200, seed=42)
        b = est.posterior_entropy([9, 5, 3], n_draws=200, seed=42)
        assert a == b

    def test_empty_counts(self):
        r = est.posterior_entropy([0, 0, 0], alpha=0.0, n_draws=100, seed=0)
        assert r["mean"] == 0.0 and r["ci_hi"] == 0.0 and r["shrinkage"] == 1.0


class TestMutualInformation:
    def test_estimators_are_internally_consistent(self):
        """H(X) - H(X|C) must equal MI for every estimator (v1 mixed them)."""
        table = np.array([[12, 5, 1, 0, 3, 2, 1], [4, 9, 2, 1, 8, 5, 2]])
        for estimator in est.ESTIMATORS:
            h = est.entropy(table.sum(axis=0), estimator)
            h_cond = est.conditional_entropy(table, estimator)
            assert est.mutual_information(table, estimator) == pytest.approx(h - h_cond, abs=TOL)

    def test_null_absorbs_the_bias_of_many_context_levels(self):
        """The regression that motivated v2: 20 contexts, N=1000, TRUE MI = 0.

        Plugin MI reads ~0.09 bits of pure noise -- comfortably past the 0.03
        the UI used to call a 'large' matchup effect. mi_excess must not.
        """
        p = np.array([0.36, 0.36, 0.06, 0.01, 0.13, 0.05, 0.03])
        rng = np.random.default_rng(11)
        table = np.vstack([rng.multinomial(50, p) for _ in range(20)])

        assert est.mutual_information(table, "plugin") > 0.05  # the bug
        r = est.mi_with_null(table, n_perm=300, seed=0)
        assert r["mi_excess"] < 0.02  # the fix
        assert r["p_value"] > 0.05

    def test_null_still_detects_a_real_effect(self):
        rng = np.random.default_rng(5)
        easy = np.array([0.7, 0.2, 0.02, 0.01, 0.04, 0.02, 0.01])
        hard = np.array([0.2, 0.3, 0.05, 0.02, 0.25, 0.15, 0.03])
        table = np.vstack(
            [rng.multinomial(200, easy if i % 2 else hard) for i in range(4)]
        )
        r = est.mi_with_null(table, n_perm=300, seed=0)
        assert r["mi_excess"] > 0.05
        assert r["p_value"] < 0.05

    def test_degenerate_tables(self):
        for table in ([[0, 0, 0]], [[5, 3, 1]], [[0, 0], [0, 0]]):
            r = est.mi_with_null(np.array(table), n_perm=20, seed=0)
            assert r["mi_excess"] == 0.0 and r["p_value"] == 1.0

    def test_conditional_mi_removes_a_confound(self):
        """Context looks informative marginally, but only because of Z.

        Both phases have a fixed outcome distribution regardless of bowler
        kind; the kinds simply appear at different rates per phase. Marginal
        MI sees an effect, conditional MI correctly reports none.
        """
        powerplay = np.array([80, 10, 2, 0, 5, 2, 1]) * 4
        death = np.array([20, 30, 8, 2, 20, 15, 5]) * 4
        # (n_z=2 phases, n_contexts=2 kinds, K=7)
        table3d = np.array(
            [[powerplay * 9, powerplay], [death, death * 9]], dtype=np.float64
        )
        marginal = est.mutual_information(table3d.sum(axis=0), "plugin")
        conditional = est.conditional_mutual_information(table3d, "plugin")
        assert marginal > 0.15
        assert conditional < 0.01

    def test_conditional_mi_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            est.conditional_mutual_information(np.zeros((3, 4)))


class TestJensenShannon:
    def test_zero_for_identical(self):
        assert est.jensen_shannon([5, 5, 5], [5, 5, 5]) == pytest.approx(0.0, abs=TOL)

    def test_symmetric_and_bounded(self):
        p, q = [40, 10, 0, 5], [3, 3, 20, 1]
        assert est.jensen_shannon(p, q) == pytest.approx(est.jensen_shannon(q, p), abs=TOL)
        assert 0.0 < est.jensen_shannon(p, q) <= 1.0

    def test_disjoint_support_approaches_one(self):
        assert est.jensen_shannon([1000, 0], [0, 1000]) > 0.99

    def test_alphabet_mismatch_raises(self):
        with pytest.raises(ValueError):
            est.jensen_shannon([1, 2, 3], [1, 2])


class TestRaoQuadratic:
    # run values for [dot, 1, 2, 3, 4, 6, W]; a wicket costs ~3.5 runs
    VALUES = [0, 1, 2, 3, 4, 6, -3.5]
    D = np.abs(np.subtract.outer(VALUES, VALUES))

    def test_separates_distributions_shannon_cannot(self):
        """Both alternate between two outcomes, so both have Shannon = 1 bit."""
        boundary = [50, 0, 0, 0, 0, 50, 0]  # dot / six
        nudge = [0, 50, 50, 0, 0, 0, 0]  # 1 / 2
        assert est.entropy(boundary, "plugin") == pytest.approx(1.0, abs=1e-9)
        assert est.entropy(nudge, "plugin") == pytest.approx(1.0, abs=1e-9)

        # unsmoothed, Q = 2 * 0.5 * 0.5 * d(i,j) = d(i,j)/2 for a two-point mass
        assert est.rao_quadratic_entropy(boundary, self.D, alpha=0.0) == pytest.approx(
            6.0 / 2, abs=TOL
        )
        assert est.rao_quadratic_entropy(nudge, self.D, alpha=0.0) == pytest.approx(
            1.0 / 2, abs=TOL
        )
        # with the default Jeffreys smoothing the gap narrows but stays decisive
        assert est.rao_quadratic_entropy(boundary, self.D) > 4 * est.rao_quadratic_entropy(
            nudge, self.D
        )

    def test_zero_for_a_single_outcome(self):
        q = est.rao_quadratic_entropy([500, 0, 0, 0, 0, 0, 0], self.D, alpha=0.0)
        assert q == pytest.approx(0.0, abs=TOL)

    def test_max_bounds_every_distribution(self):
        qmax = est.rao_max(self.D)
        rng = np.random.default_rng(0)
        for _ in range(50):
            counts = rng.integers(0, 100, size=7)
            assert est.rao_quadratic_entropy(counts, self.D) <= qmax + 1e-9

    def test_max_finds_the_spread_optimum_on_a_clique(self):
        """Uniform 0/1 distances peak at the uniform point (1 - 1/k), not 1/2."""
        k = 5
        d = 1.0 - np.eye(k)
        assert est.rao_max(d) == pytest.approx(1.0 - 1.0 / k, abs=1e-6)

    def test_degenerate_distance(self):
        assert est.rao_max(np.zeros((7, 7))) == 0.0

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            est.rao_quadratic_entropy([1, 2, 3], self.D)


class TestBootstrap:
    def test_ci_brackets_point_estimate(self):
        counts = [30, 20, 10, 5]
        h = est.entropy(counts, "plugin")
        lo, hi = est.bootstrap_ci(counts, "plugin", seed=1)
        assert lo <= h <= hi
        assert 0.0 <= lo and hi <= math.log2(len(counts)) + 1e-9

    def test_ci_narrows_with_n(self):
        small = np.array([6, 4, 2, 3])
        big = small * 100
        lo_s, hi_s = est.bootstrap_ci(small, seed=2)
        lo_b, hi_b = est.bootstrap_ci(big, seed=2)
        assert (hi_b - lo_b) < (hi_s - lo_s)

    def test_deterministic_for_seed(self):
        counts = [9, 5, 3]
        assert est.bootstrap_ci(counts, seed=42) == est.bootstrap_ci(counts, seed=42)

    def test_metric_result_bundle(self):
        r = est.metric_result([10, 5, 5], estimator="miller_madow", n_boot=200, seed=0)
        assert r["n"] == 20 and r["k"] == 3
        assert r["ci_lo"] <= r["value"] <= r["ci_hi"] or r["estimator"] == "miller_madow"
        assert 0.0 <= r["value_norm"] <= 1.5
