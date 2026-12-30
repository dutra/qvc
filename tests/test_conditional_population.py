"""Hubble fit with light-curve integration and the targeting correction."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from qvc.hubble import conditional_population as cp

P0 = np.array([.3, -23., 7., -3., np.log(.12), .2, np.log(.3), .15, np.log(.8)])


def spectra(n, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.uniform(.4, 3., n)
    cov = np.broadcast_to(np.diag([.02, .01, 1e-4, 1e-4, 1e-3]), (n, 5, 5)).copy()
    cov[:, 0, 1] = cov[:, 1, 0] = -.005
    m = cp.distance(z, .3)[0] - 24. + rng.normal(0, .6, n)
    return cp.SpectralInputs(z, m, cov, rng.uniform(.1, .6, n), rng.uniform(.8, 1., n))


def tables(s, seed=2, nodes=512):
    """Nodes drawn around the population, with Gaussian light-curve likelihoods."""
    rng = np.random.default_rng(seed)
    mean, cov, *_ = cp.population_moments(P0, s.arrays())
    n = len(s.z)
    up, dn = np.empty((n, 4, nodes)), np.empty((n, 5, nodes))
    for i in range(n):
        truth = rng.multivariate_normal(mean[i], cov[i])
        for t, width in ((up, .15), (dn, .5)):
            x = rng.multivariate_normal(mean[i], 2 * cov[i], nodes)
            lw = -.5 * ((x[:, :2] - truth[:2])**2).sum(1) / width**2
            lw -= multivariate_normal.logpdf(x, mean[i], 2 * cov[i])
            t[i, :3], t[i, 3:] = x.T, np.exp(lw - lw.max())
    return up, dn


@pytest.fixture(scope="module")
def sample():
    s = spectra(40)
    return s, *tables(s)


def test_ratio_matches_direct_sums(sample):
    s, up, dn = sample
    got, top, bottom = cp.ConditionalPopulationFit(s, up, dn, chunk=7).per_object(P0)
    mean, cov, *_ = cp.population_moments(P0, s.arrays())
    for i in (0, 13, 39):
        a = up[i, 3] * multivariate_normal.pdf(up[i, :3].T, mean[i], cov[i])
        b = dn[i, 4] * multivariate_normal.pdf(dn[i, :3].T, mean[i], cov[i])
        assert got[i] == pytest.approx(np.log(a.sum() / b.sum()))
        assert top[i] == pytest.approx(a.sum()**2 / (a @ a))
        assert bottom[i] == pytest.approx(b.sum()**2 / (b @ b))


def test_identical_information_cancels_in_value_and_gradient(sample):
    s, up, _ = sample
    same = np.concatenate([up, up[:, 3:]], axis=1)
    value, grad = cp.ConditionalPopulationFit(s, up, same).loss(P0)
    assert value == pytest.approx(0., abs=1e-9)
    np.testing.assert_allclose(grad, 0., atol=1e-8)


def test_gradient_matches_finite_differences(sample):
    f = cp.ConditionalPopulationFit(*sample)
    _, grad = f.loss(P0)
    step = 1e-4 * cp.SCALE
    numeric = [(f.loss(P0 + e)[0] - f.loss(P0 - e)[0]) / (2 * e.max()) for e in np.diag(step)]
    np.testing.assert_allclose(grad * cp.SCALE, numeric * cp.SCALE, rtol=1e-4, atol=1e-4)


def test_zero_mass_padding_changes_nothing(sample):
    s, up, dn = sample
    pad = [np.concatenate([t, np.zeros((*t.shape[:2], 9))], axis=2) for t in (up, dn)]
    a, b = (cp.ConditionalPopulationFit(s, *t).loss(P0) for t in ((up, dn), pad))
    assert a[0] == pytest.approx(b[0])
    np.testing.assert_allclose(a[1], b[1])


def test_fit_needs_four_starts_and_keeps_them(sample):
    f = cp.ConditionalPopulationFit(*sample)
    with pytest.raises(ValueError, match="four"):
        f.fit([P0] * 4)
    with pytest.raises(ValueError, match="9 parameters"):
        f.fit([np.r_[P0, 0., 0.]] * 4)
    offsets = np.array([0., .5, -.5, .8])[:, None] * cp.SCALE * np.resize([1., -1.], len(cp.NAMES))
    r = f.fit(P0 + offsets)
    assert len(r["starts"]) == 4 and r["agree"] >= 1
    assert r["loss"] <= f.loss(P0)[0]
    assert r["loss"] == min(q["loss"] for q in r["starts"])


def test_summary_priors(sample):
    s, up, _ = sample
    grid = np.linspace(-3, 3, 4001)
    line = np.zeros((1, 4, len(grid)))
    line[0, 1], line[0, 3] = grid, np.exp(-.5 * (grid - .2)**2 / .4**2)
    flat = np.zeros((1, len(grid)))
    tilt = 2.5 * grid[None]
    center, width = np.log10(940 / cp.TAU_PIVOT), .55
    both = cp.light_curve_summary(P0, line, tilt)
    var = 1 / (.4**-2 + width**-2)
    assert both["log_tau"][0] == pytest.approx(var * (.2 / .4**2 + center / width**2 + 2.5))
    assert cp.light_curve_summary(P0, line, flat)["log_tau"][0] == pytest.approx(
        var * (.2 / .4**2 + center / width**2)
    )
    out = cp.light_curve_summary(P0, up, np.zeros((40, up.shape[2])))
    residual, variance = cp.prediction_residual(P0, s, out)
    assert np.isfinite(residual).all() and (variance > out["variance"]).all()


def test_invalid_tables_raise(sample):
    s, up, dn = sample
    bad = up.copy()
    bad[3, 3] = 0.
    with pytest.raises(ValueError, match="positive"):
        cp.ConditionalPopulationFit(s, bad, dn)
    with pytest.raises(ValueError, match="sample"):
        cp.ConditionalPopulationFit(s, up[:5], dn)


def test_shared_timescale_and_independent_intrinsic_colour():
    assert cp.NAMES == ("Om0", "M0", "alpha", "beta", "ln_scatter_sigma",
                        "t0", "ln_scatter_tau", "mean_color", "ln_scatter_color")
    s = spectra(4)
    s.covariance[:] = 0.
    s.lf_mean[:] = 0.
    s.lf_variance[:] = 1.
    mean, cov, modulus, lens = cp.population_moments(P0, s.arrays())
    _, M0, alpha, beta, ln_ss, t0, ln_st, mu, ln_su = P0
    np.testing.assert_allclose(mean[:, 1], t0)
    np.testing.assert_allclose(mean[:, 2], mu)
    np.testing.assert_allclose(M0 + alpha * mean[:, 0] + beta * mean[:, 1],
                               s.m2500 - modulus)
    k = -beta / alpha
    ss, st, su = np.exp([ln_ss, ln_st, ln_su])
    intrinsic = np.array([[ss**2 + (k * st)**2, k * st**2, 0.],
                          [k * st**2, st**2, 0.], [0., 0., su**2]])
    expected = intrinsic + lens[:, None, None] * np.diag([alpha**-2, 0., 0.])
    np.testing.assert_allclose(cov, expected, atol=1e-14)


def test_spectral_errors_can_still_correlate_amplitude_and_colour():
    s = spectra(4)
    s.lf_variance[:] = 1.
    shift = np.array([.12, -.06, .03, -.01, .07])
    s.covariance[:] += np.outer(shift, shift)
    _, cov, *_ = cp.population_moments(P0, s.arrays())
    np.testing.assert_allclose(cov[:, 0, 2], (shift[0] / P0[2] + shift[2]) * shift[4])


@pytest.mark.parametrize("colour_shift", [-1., 1.])
def test_colour_does_not_change_amplitude_odds_at_fixed_timescale(colour_shift):
    s = spectra(4)
    mean = cp.population_moments(P0, s.arrays())[0]
    dn = np.ones((len(mean), 5, 2))
    dn[:, :3] = mean[:, :, None]
    dn[:, 2] += colour_shift
    dn[:, 0] += np.array([-.1, .1])
    dn[:, 4] = [1., 2.]
    up = dn[:, [0, 1, 2, 4]].copy()
    up[:, 3, 0] = 0.
    fit = cp.ConditionalPopulationFit(s, up, dn)
    np.testing.assert_allclose(fit.per_object(P0)[0], np.log(2. / 3.))
