"""(log sigma, log tau) covariance summary of the light-curve posterior: percentile widths with a rank-based
(Gaussian-consistent) correlation."""

import numpy as np

from qvc.light_curve.multiband_fit_utils import (
    gaussian_rank_correlation,
    percentile_rank_cov,
    regularize_cov_from_percentiles,
)

EPS = 1e-8


def _summary(x, y):
    return regularize_cov_from_percentiles(np.percentile(x, 16), np.percentile(x, 84), np.percentile(y, 16),
                                           np.percentile(y, 84), gaussian_rank_correlation(x, y), eps=EPS)


def _corr(v):
    vx, vy, cxy = v
    return cxy / np.sqrt(vx * vy)


def _pd(v):
    vx, vy, cxy = v
    return vx > 0 and vy > 0 and vx * vy - cxy * cxy > 0


def test_gaussian_draws_unchanged_within_noise():
    rng = np.random.default_rng(1)
    for rho in (-0.5, 0.0, 0.6, 0.9):
        z = rng.multivariate_normal([0, 0], [[0.04, rho * 0.06], [rho * 0.06, 0.09]], 20000)
        v = _summary(z[:, 0], z[:, 1])
        assert abs(_corr(v) - rho) < 0.02 and _pd(v)
        assert abs(v[0] - 0.04) < 0.003 and abs(v[1] - 0.09) < 0.006


def test_heavy_tails_stay_inside_without_clipping():
    """Student-t draws with correlation 0.9: about 0.9, strictly inside (-1, 1) (the moment covariance over the
    percentile widths would exceed 1 here)."""
    rng = np.random.default_rng(0)
    n, rho = 4000, 0.9
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
    w = np.sqrt(3.0 / rng.chisquare(3.0, n))
    x, y = 0.2 * z[:, 0] * w, 0.5 * z[:, 1] * w
    sx = 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))
    sy = 0.5 * (np.percentile(y, 84) - np.percentile(y, 16))
    assert np.cov(x, y)[0, 1] / (sx * sy) > 1.0
    r = gaussian_rank_correlation(x, y)
    assert abs(r - rho) < 0.03 and abs(r) < 1.0 - 1e-3
    v = _summary(x, y)
    assert abs(_corr(v) - r) < 1e-12 and _pd(v)


def test_outliers_do_not_create_correlation():
    """Uncorrelated bulk plus 1% strongly correlated outliers: the moment correlation is large, the rank-based one
    stays near 0."""
    rng = np.random.default_rng(2)
    x, y = rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)
    k = 20
    x[:k] = y[:k] = rng.normal(0, 30, k)
    assert np.corrcoef(x, y)[0, 1] > 0.3
    v = _summary(x, y)
    assert abs(_corr(v)) < 0.08 and _pd(v)


def test_degenerate_inputs():
    assert regularize_cov_from_percentiles(0.0, 0.0, -1.0, 1.0, 0.5)[2] == 0.0
    v = _summary(np.arange(100.0), 2.0 * np.arange(100.0))  # exactly monotone draws: r_s = 1, clipped
    assert abs(_corr(v)) < 1.0 and _pd(v)
    assert gaussian_rank_correlation(np.ones(10), np.arange(10.0)) == 0.0


def test_non_finite_draws_drop_their_pair():
    """A NaN or inf in either draw drops only that pair: same summary as the finite pairs alone, no NaN."""
    rng = np.random.default_rng(3)
    z = rng.multivariate_normal([0, 0], [[0.04, 0.03], [0.03, 0.09]], 4000)
    x, y = z[:, 0].copy(), z[:, 1].copy()
    x[:7] = np.nan
    y[7:10] = np.inf
    x[10] = -np.inf
    keep = np.isfinite(x) & np.isfinite(y)
    v = percentile_rank_cov(x, y, eps=EPS)
    assert np.all(np.isfinite(v)) and _pd(v)
    np.testing.assert_allclose(v, _summary(x[keep], y[keep]), rtol=0, atol=0)
    assert gaussian_rank_correlation(x, y) == gaussian_rank_correlation(x[keep], y[keep])


def test_too_few_finite_pairs():
    x = np.array([0.0, 1.0, 2.0, np.nan, 4.0, 5.0])
    y = np.array([0.0, 1.0, np.nan, 3.0, 4.0, np.nan])
    assert gaussian_rank_correlation(x, y) == 0.0          # three finite pairs
    v = percentile_rank_cov(x, y, eps=EPS)
    assert np.isfinite(v[0]) and np.isfinite(v[1]) and v[2] == 0.0
    assert gaussian_rank_correlation(x[[0, 1, 4, 5]], 2 * x[[0, 1, 4, 5]]) != 0.0   # four pairs: computed
    assert np.all(np.isnan(percentile_rank_cov([np.nan, 1.0], [2.0, np.inf])))
