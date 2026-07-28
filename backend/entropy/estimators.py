"""Bias-aware Shannon entropy estimators over count vectors.

Every estimator takes a 1-D vector of non-negative counts (one entry per
category) and returns entropy in **bits**. Pass the full alphabet including
zero-count categories: alphabet size K = len(counts) drives both Dirichlet
smoothing and normalization, and must be identical across players for values
to be comparable.

Matchup cells are often tiny (N < 30), so the plugin (MLE) estimator is
negatively biased there. `miller_madow` corrects the first-order bias;
`grassberger` corrects it to higher order and is the best point estimator in
the undersampled regime; `dirichlet` (Jeffreys prior by default, but see
`priors.py` for the league-informed prior) also stabilizes rows with
unobserved categories.

Estimators here are **mathematically pure**: none of them clip. Miller-Madow
and Grassberger can both exceed log2(K) at very small N, which is correct
behaviour for a bias correction but nonsense as a reported score, so clipping
belongs at the reporting layer — see `clip_to_alphabet` and `metrics.cell`.

Uncertainty: `posterior_entropy` (Bayesian, Dirichlet-posterior draws) is the
right tool and the one the product uses. `bootstrap_ci` resamples from the
MLE and therefore inherits the point estimator's bias, so its intervals
under-cover exactly where it matters most — small cells. It is kept only for
backwards compatibility.
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma

LN2 = float(np.log(2.0))
DEFAULT_ALPHA = 0.5  # Jeffreys prior

ESTIMATORS = ("plugin", "miller_madow", "grassberger", "dirichlet")


def _grassberger_g(n: np.ndarray) -> np.ndarray:
    """G(n) = psi(n) + (1/2)(-1)^n [psi((n+1)/2) - psi(n/2)], for n >= 1."""
    n = np.asarray(n, dtype=np.float64)
    sign = np.where(n % 2 == 0, 1.0, -1.0)
    return digamma(n) + 0.5 * sign * (digamma((n + 1) / 2.0) - digamma(n / 2.0))


def _entropy_rows(mat: np.ndarray, estimator: str, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Entropy of each row of a (rows, K) count matrix, in bits.

    `alpha` may be a scalar (symmetric prior) or a length-K vector — the
    latter is how the empirical-Bayes league prior enters (see priors.py).
    """
    mat = np.atleast_2d(np.asarray(mat, dtype=np.float64))
    n = mat.sum(axis=1, keepdims=True)
    safe_n = np.where(n > 0, n, 1.0)
    if estimator == "dirichlet":
        a = np.asarray(alpha, dtype=np.float64)
        a_sum = a.sum() if a.ndim else a * mat.shape[1]
        p = (mat + a) / (safe_n + a_sum)
        h = -(p * np.log2(p)).sum(axis=1)
    elif estimator == "grassberger":
        g = np.zeros_like(mat)
        nz = mat > 0
        g[nz] = _grassberger_g(mat[nz])
        h = (np.log(safe_n[:, 0]) - (mat * g).sum(axis=1) / safe_n[:, 0]) / LN2
    elif estimator in ("plugin", "miller_madow"):
        p = mat / safe_n
        plogp = np.where(mat > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
        h = -plogp.sum(axis=1)
        if estimator == "miller_madow":
            m = (mat > 0).sum(axis=1)
            h = h + np.maximum(m - 1, 0) / (2.0 * safe_n[:, 0] * LN2)
    else:
        raise ValueError(f"unknown estimator: {estimator!r}")
    return np.where(n[:, 0] > 0, h, 0.0)


def entropy(counts, estimator: str = "plugin", alpha: float = DEFAULT_ALPHA) -> float:
    """Shannon entropy H(X) in bits from a count vector."""
    return float(_entropy_rows(counts, estimator, alpha)[0])


def plugin_entropy(counts) -> float:
    return entropy(counts, "plugin")


def miller_madow_entropy(counts) -> float:
    return entropy(counts, "miller_madow")


def dirichlet_entropy(counts, alpha: float = DEFAULT_ALPHA) -> float:
    return entropy(counts, "dirichlet", alpha)


def grassberger_entropy(counts) -> float:
    return entropy(counts, "grassberger")


def normalized(h: float, k: int) -> float:
    """H / log2(K): 0 = fully predictable, 1 = uniform over the alphabet."""
    return h / float(np.log2(k)) if k > 1 else 0.0


def clip_to_alphabet(h: float, k: int) -> float:
    """Clamp an entropy estimate into [0, log2(K)] for reporting.

    Bias corrections are allowed to overshoot the theoretical maximum on tiny
    samples — that is what makes them unbiased on average. A player page
    showing "unpredictability 1.34 out of 1" is still nonsense, so clip here,
    at the boundary between the estimator layer and the product, and never
    inside the estimators themselves (calibration tests need the raw values).
    """
    return float(min(max(h, 0.0), float(np.log2(k)) if k > 1 else 0.0))


def conditional_entropy(table, estimator: str = "dirichlet", alpha=DEFAULT_ALPHA) -> float:
    """H(X | C) from a (n_contexts, K) contingency table.

    Rows are contexts, columns the response alphabet. Weighted by empirical
    context frequency. Also serves as the first-order Markov entropy rate
    when `table` is a (K, K) transition count matrix.

    `alpha` (scalar or length-K vector) only applies to the `dirichlet`
    estimator; per-row smoothing is what keeps thin context rows stable.
    """
    t = np.atleast_2d(np.asarray(table, dtype=np.float64))
    n = t.sum()
    if n <= 0:
        return 0.0
    row_n = t.sum(axis=1)
    row_h = _entropy_rows(t, estimator, alpha)
    return float((row_n / n) @ row_h)


def mixture_entropy_pair(table, estimator: str = "dirichlet", alpha=DEFAULT_ALPHA) -> tuple:
    """(H(X), H(X|C)) guaranteed to satisfy H(X) >= H(X|C).

    Estimating the two terms independently does not preserve the inequality
    once smoothing is involved: a fixed alpha is heavy relative to a thin
    context row and light relative to the pooled marginal, so the conditional
    can come out ABOVE the marginal and the displayed pair reads as negative
    information. Deriving the marginal as the w-weighted mixture of the same
    smoothed rows makes the ordering hold by concavity of entropy, for any
    estimator and any alpha.

    Returns both in bits. Use it whenever the two numbers are shown together.
    """
    t = np.atleast_2d(np.asarray(table, dtype=np.float64))
    n = t.sum()
    if n <= 0:
        return (0.0, 0.0)
    row_n = t.sum(axis=1)
    weights = row_n / n

    if estimator == "dirichlet":
        a = np.asarray(alpha, dtype=np.float64)
        a_sum = a.sum() if a.ndim else a * t.shape[1]
        safe = np.where(row_n > 0, row_n, 1.0)[:, None]
        rows = (t + a) / (safe + a_sum)
    else:
        safe = np.where(row_n > 0, row_n, 1.0)[:, None]
        rows = t / safe

    h_cond = float(weights @ _entropy_rows(t, estimator, alpha))
    mixture = weights @ rows
    mixture = mixture / mixture.sum() if mixture.sum() > 0 else mixture
    h_marginal = _h_probs(np.where(mixture > 0, mixture, 1.0))
    return (max(h_marginal, h_cond), h_cond)


def mutual_information(table, estimator: str = "miller_madow") -> float:
    """I(C ; X) = H(X) - H(X | C) from a (n_contexts, K) table, >= 0.

    Both terms use the SAME estimator, so H(X) - H(X|C) == MI always holds;
    mixing estimators across the two (the v1 behaviour) made the three
    reported numbers mutually inconsistent.

    Non-negativity is exact for plugin; smoothing estimators can go slightly
    negative on tiny tables, so the value is clipped at zero.

    Beware: plugin MI is badly upward-biased when there are many context
    levels — bias is roughly (C-1)(K-1)/(2N ln2), which for 20 bowling styles
    over 1,000 balls is ~0.09 bits of pure noise. Never threshold a raw MI;
    use `mi_with_null` and threshold `mi_excess` on its p-value.
    """
    t = np.atleast_2d(np.asarray(table, dtype=np.float64))
    if t.sum() <= 0:
        return 0.0
    mi = entropy(t.sum(axis=0), estimator) - conditional_entropy(t, estimator)
    return max(0.0, float(mi))


def mi_with_null(
    table,
    estimator: str = "miller_madow",
    n_perm: int = 500,
    seed: int = 0,
) -> dict:
    """MI plus the null distribution it has to beat to mean anything.

    The null is generated by resampling each context row from the pooled
    outcome distribution, keeping every row's N — i.e. exactly the observed
    design under "context tells you nothing". Whatever bias the estimator has
    at this table's shape and sample size appears identically in the null, so
    `mi_excess = max(0, mi - null_mean)` is bias-free by construction and
    `p_value` is an honest significance test.

    Returns value, null_mean, null_p95, mi_excess, p_value, n, n_contexts.
    """
    t = np.atleast_2d(np.asarray(table, dtype=np.float64))
    n = float(t.sum())
    row_n = t.sum(axis=1).astype(np.int64)
    occupied = int((row_n > 0).sum())
    empty = {
        "value": 0.0,
        "null_mean": 0.0,
        "null_p95": 0.0,
        "mi_excess": 0.0,
        "p_value": 1.0,
        "n": int(n),
        "n_contexts": occupied,
        "n_perm": 0,
        "estimator": estimator,
    }
    if n <= 0 or occupied < 2:
        return empty

    mi = mutual_information(t, estimator)
    pooled = t.sum(axis=0) / n
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        resampled = np.vstack([rng.multinomial(m, pooled) for m in row_n])
        null[i] = mutual_information(resampled, estimator)

    null_mean = float(null.mean())
    return {
        "value": mi,
        "null_mean": null_mean,
        "null_p95": float(np.percentile(null, 95)),
        "mi_excess": max(0.0, mi - null_mean),
        # +1 smoothing: a p-value of exactly 0 is not something 500 draws can support
        "p_value": float((np.sum(null >= mi) + 1) / (n_perm + 1)),
        "n": int(n),
        "n_contexts": occupied,
        "n_perm": n_perm,
        "estimator": estimator,
    }


def conditional_mutual_information(table3d, estimator: str = "miller_madow") -> float:
    """I(X ; C | Z) from a (n_z, n_contexts, K) count table.

    Controls for a confounder: I(outcome; bowler_kind) alone cannot tell
    "struggles against spin" apart from "bats in the middle overs, which is
    when spin bowls". Conditioning on phase separates them.
    """
    t = np.asarray(table3d, dtype=np.float64)
    if t.ndim != 3:
        raise ValueError(f"expected a 3-D (n_z, n_contexts, K) table, got shape {t.shape}")
    n = t.sum()
    if n <= 0:
        return 0.0
    weights = t.sum(axis=(1, 2)) / n
    per_z = np.array([mutual_information(slab, estimator) for slab in t])
    return max(0.0, float(weights @ per_z))


def jensen_shannon(counts_p, counts_q, alpha: float = DEFAULT_ALPHA) -> float:
    """Jensen-Shannon divergence in bits between two count vectors, in [0, 1].

    Symmetric, always finite (unlike KL), and 0 only for identical shapes.
    Used for "how far is this player from the league norm" and as the
    distance behind player-to-player similarity.
    """
    p = np.asarray(counts_p, dtype=np.float64)
    q = np.asarray(counts_q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"alphabet mismatch: {p.shape} vs {q.shape}")
    k = p.size
    p = (p + alpha) / (p.sum() + alpha * k)
    q = (q + alpha) / (q.sum() + alpha * k)
    m = 0.5 * (p + q)
    return max(0.0, _h_probs(m) - 0.5 * (_h_probs(p) + _h_probs(q)))


def _h_probs(p: np.ndarray) -> float:
    """Shannon entropy in bits of an already-normalized, strictly positive p."""
    return -float((p * np.log2(p)).sum())


def markov_entropy_rate(transition_counts, estimator: str = "dirichlet") -> float:
    """H(D_t | D_{t-1}) from a (K, K) transition count matrix.

    Low rate = pattern bowler; compare against entropy(row-marginals) to get
    "sequence structure" = H(D) - H(D_t | D_{t-1}).
    """
    return conditional_entropy(transition_counts, estimator)


def posterior_entropy(
    counts,
    alpha=DEFAULT_ALPHA,
    n_draws: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bayesian posterior over the TRUE entropy of a count vector.

    Draws p ~ Dirichlet(counts + alpha) and evaluates H(p) per draw, so the
    interval describes the quantity we actually care about — the player's
    underlying entropy — rather than the sampling spread of a biased point
    estimate, which is all `bootstrap_ci` can offer.

    `alpha` is a scalar (symmetric) or a length-K vector; passing the
    league-informed vector from `priors.prior_alpha` is what makes a 40-ball
    age-group profile honest instead of noise. Returns mean/median/sd, the
    credible interval, and `shrinkage` = prior mass / (prior mass + N), i.e.
    how much of the answer came from the league rather than this player.

    Cost is one (n_draws, K) gamma draw — markedly cheaper than the
    multinomial resampling loop it replaces. Deterministic for a given seed.
    """
    c = np.asarray(counts, dtype=np.float64)
    k = int(c.size)
    n = float(c.sum())
    a = np.broadcast_to(np.asarray(alpha, dtype=np.float64), c.shape)
    a_sum = float(a.sum())
    post = c + a
    if post.sum() <= 0:
        return {
            "mean": 0.0, "median": 0.0, "sd": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
            "n": 0, "k": k, "shrinkage": 1.0, "n_draws": 0,
        }

    rng = np.random.default_rng(seed)
    g = rng.gamma(shape=np.broadcast_to(post, (n_draws, k)), size=(n_draws, k))
    totals = g.sum(axis=1, keepdims=True)
    p = g / np.where(totals > 0, totals, 1.0)
    hs = -(p * np.log2(np.where(p > 0, p, 1.0))).sum(axis=1)
    lo, hi = np.percentile(hs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {
        "mean": float(hs.mean()),
        "median": float(np.median(hs)),
        "sd": float(hs.std(ddof=1)) if n_draws > 1 else 0.0,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(n),
        "k": k,
        "shrinkage": float(a_sum / (a_sum + n)) if (a_sum + n) > 0 else 1.0,
        "n_draws": n_draws,
    }


def bootstrap_ci(
    counts,
    estimator: str = "plugin",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for entropy of a count vector. LEGACY.

    Resamples N observations from the empirical distribution (multinomial),
    re-estimates per resample. Because it resamples from the MLE it inherits
    the point estimator's bias and under-covers on small cells; prefer
    `posterior_entropy`. Kept so older callers and fixtures keep working.
    """
    c = np.asarray(counts, dtype=np.float64)
    n = int(c.sum())
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(n, c / n, size=n_boot)
    vals = _entropy_rows(samples, estimator)
    lo, hi = np.percentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return (float(lo), float(hi))


def rao_quadratic_entropy(counts, distance: np.ndarray, alpha: float = DEFAULT_ALPHA) -> float:
    """Rao's quadratic entropy Q = sum_ij p_i p_j d(i,j).

    Shannon entropy is blind to what the outcomes MEAN: a batter alternating
    dot/six and one alternating 1/2 score identically, though only one of them
    changes a game. Feeding a run-value distance matrix in fixes that — Q is
    the expected distance between two independently drawn balls, so spread in
    *consequence*, not just in category.
    """
    p = np.asarray(counts, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    if d.shape != (p.size, p.size):
        raise ValueError(f"distance must be ({p.size}, {p.size}), got {d.shape}")
    p = (p + alpha) / (p.sum() + alpha * p.size)
    return float(p @ d @ p)


def rao_max(distance: np.ndarray, n_iter: int = 500, tol: float = 1e-12) -> float:
    """Maximum of p^T D p over the probability simplex, for normalization.

    Found by replicator dynamics (p <- p * Dp / p^T Dp), which for a
    non-negative symmetric D converges to a maximizer; restarted from the
    uniform point and from each maximal pair so a local optimum can't win.
    Not simply d_max/2 — for distance matrices closer to uniform the optimum
    spreads over more than two outcomes (cf. Motzkin-Straus).
    """
    d = np.asarray(distance, dtype=np.float64)
    k = d.shape[0]
    if k < 2 or not d.any():
        return 0.0

    starts = [np.full(k, 1.0 / k)]
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    pair = np.zeros(k)
    pair[[i, j]] = 0.5
    starts.append(pair)

    best = 0.0
    for p in starts:
        p = p.copy()
        for _ in range(n_iter):
            num = d @ p
            denom = float(p @ num)
            if denom <= tol:
                break
            nxt = p * num / denom
            total = nxt.sum()
            if total <= tol:
                break
            nxt /= total
            if np.max(np.abs(nxt - p)) < tol:
                p = nxt
                break
            p = nxt
        best = max(best, float(p @ d @ p))
    return best


def metric_result(
    counts,
    estimator: str = "plugin",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Standard reporting bundle: value, normalized value, N, K, CI."""
    c = np.asarray(counts, dtype=np.float64)
    n = int(c.sum())
    k = int(c.size)
    h = entropy(c, estimator)
    lo, hi = bootstrap_ci(c, estimator, n_boot=n_boot, seed=seed)
    return {
        "value": h,
        "value_norm": normalized(h, k),
        "n": n,
        "k": k,
        "ci_lo": lo,
        "ci_hi": hi,
        "estimator": estimator,
    }
