"""(log sigma, log tau) covariance summary of the light-curve posterior: percentile widths with the moment correlation."""

import numpy as np

from qvc.light_curve.multiband_fit_utils import regularize_cov_from_percentiles


def _summary(x, y):
    c = np.cov(x, y)
    return regularize_cov_from_percentiles(np.percentile(x, 16), np.percentile(x, 84), np.percentile(y, 16),
                                           np.percentile(y, 84), c[0, 1], c[0, 0], c[1, 1])


def test_heavy_tails_keep_the_correlation():
    """Student-t draws (moment sd above the 68% half-width) with correlation 0.9: the summary keeps about 0.9
    instead of reaching the 1 - eps cap (moment covariance over percentile widths would exceed 1)."""
    rng = np.random.default_rng(0)
    n, rho = 4000, 0.9
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
    w = np.sqrt(3.0 / rng.chisquare(3.0, n))  # t with 3 dof: heavy tails
    x, y = 0.2 * z[:, 0] * w, 0.5 * z[:, 1] * w
    c = np.cov(x, y)
    sx = 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))
    sy = 0.5 * (np.percentile(y, 84) - np.percentile(y, 16))
    assert c[0, 1] / (sx * sy) > 1.0  # the inconsistent ratio would have been capped
    vx, vy, cxy = _summary(x, y)
    r = cxy / np.sqrt(vx * vy)
    assert abs(r - rho) < 0.03
    np.testing.assert_allclose([vx, vy], [sx * sx, sy * sy])


def test_gaussian_draws_unchanged_scale():
    rng = np.random.default_rng(1)
    z = rng.multivariate_normal([0, 0], [[0.04, -0.03], [-0.03, 0.09]], 20000)
    vx, vy, cxy = _summary(z[:, 0], z[:, 1])
    assert abs(cxy / np.sqrt(vx * vy) - (-0.5)) < 0.02
    assert abs(vx - 0.04) < 0.003 and abs(vy - 0.09) < 0.006


def test_degenerate_inputs():
    assert regularize_cov_from_percentiles(0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0)[2] == 0.0
    vx, vy, cxy = _summary(np.arange(100.0), 2.0 * np.arange(100.0))  # exactly collinear draws
    assert abs(cxy / np.sqrt(vx * vy)) < 1.0
