"""Hubble fit with light-curve integration and the targeting correction."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from qvc.hubble import conditional_population as cp

P0 = np.array([.3, -23., 7., -3., np.log(.12), .2, -.05, np.log(.3), 0., np.log(.8), .35])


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
    with pytest.raises(ValueError, match="rho_sigma_eta"):
        f.fit([P0[:-1]] * 4)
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
    alone = cp.light_curve_summary(P0, line, tilt, "jeffreys")
    assert alone["log_tau"][0] == pytest.approx(.2 + 2.5 * .4**2)
    center, width = np.log10(940 / 200), .55
    both = cp.light_curve_summary(P0, line, tilt)
    var = 1 / (.4**-2 + width**-2)
    assert both["log_tau"][0] == pytest.approx(var * (.2 / .4**2 + center / width**2 + 2.5))
    assert cp.light_curve_summary(P0, line, flat, "jeffreys")["log_tau"][0] == pytest.approx(.2)
    with pytest.raises(ValueError, match="prior"):
        cp.light_curve_summary(P0, line, flat, "uniform")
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


@pytest.mark.parametrize("rho", [-1., 1., np.nan])
def test_invalid_pilot_correlation_raises(rho):
    p = P0.copy()
    p[-1] = rho
    with pytest.raises(ValueError, match="rho_sigma_eta"):
        cp.population_moments(p, spectra(2).arrays())


@pytest.mark.parametrize("rho", [0., -.99, .99])
def test_intrinsic_covariance_at_fixed_magnitude(rho):
    """The timescale contributes to amplitude variance, but not to colour."""
    p = P0.copy()
    p[-1] = rho
    assert cp.NAMES[-1] == "rho_sigma_eta" and cp.BOUNDS[-1, 0] <= rho <= cp.BOUNDS[-1, 1]
    s = spectra(4)
    s.covariance[:] = 0.
    s.lf_variance[:] = 1.
    _, cov, _, lens = cp.population_moments(p, s.arrays())
    k = -p[3] / p[2]
    d = np.array([1. / p[2] + k * p[6], p[6], 0.])
    ss, st, su = np.exp(p[[4, 7, 9]])
    expected = np.array([[ss**2 + (k * st)**2, k * st**2, rho * ss * su],
                         [k * st**2, st**2, 0.], [rho * ss * su, 0., su**2]])
    np.testing.assert_allclose(cov, expected + lens[:, None, None] * np.outer(d, d), atol=1e-14)
    assert np.linalg.eigvalsh(cov).min() > 0.


def test_change_of_pivot_preserves_each_targeted_likelihood(sample):
    """Change coordinates of the amplitude loading, including spectral errors."""
    _, up, dn = sample
    s = spectra(len(up))
    shift = np.array([.12, -.06, .03, -.01, .07])
    s.covariance[:] += np.outer(shift, shift)
    ll = cp.ConditionalPopulationFit(s, up, dn).per_object(P0)
    d = np.log10(2000. / 2500.)
    # s' = s + d eta, eta = -.5 + .22 u. T and eta are unchanged.
    k, offset = .22 * d, -.5 * d
    ss, su = np.exp(P0[[4, 9]])
    loading = ss * P0[-1] + k * su
    width = np.hypot(ss * np.sqrt(1. - P0[-1]**2), loading)
    p = P0.copy()
    p[1] -= p[2] * (offset + k * p[8])
    p[4], p[-1] = np.log(width), loading / width
    transform = np.eye(5)
    transform[2, 4] = k
    s.covariance[:] = transform @ s.covariance @ transform.T
    a, b = up.copy(), dn.copy()
    for table in (a, b):
        table[:, 0] += offset + k * table[:, 2]
    moved = cp.ConditionalPopulationFit(s, a, b).per_object(p)
    np.testing.assert_allclose(moved, ll, atol=2e-12, rtol=1e-12)


def test_colour_selection_changes_correction_but_not_direct_predictor(sample):
    from qvc.hubble.expected_bias import expected_bias

    s, up, dn = sample
    lj = np.zeros_like(up[:, 3])
    # Put the same targeting mass on a high colour exponent with a choice
    # of two amplitudes. Preference between the two comes from the population.
    mean = cp.population_moments(P0, s.arrays())[0]
    target = np.ones_like(dn[:, :, :2])
    target[:, :3] = mean[:, :, None]
    target[:, 2] += .8
    target[:, 0] += [-.1, .1]
    direct, correction = [], []
    for rho in (-.4, .4):
        p = P0.copy()
        p[-1] = rho
        summary = cp.light_curve_summary(p, up, lj)
        direct.append(cp.prediction_residual(p, s, summary))
        correction.append(expected_bias(p, s, up, lj, target)["targeting"])
    np.testing.assert_array_equal(*direct)
    assert np.all(correction[0] > 0.) and np.all(correction[1] < 0.)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_recover_signed_correlation_with_unequal_targeting(sign):
    """A two-point conditional experiment with known odds and exact counts."""
    n = 10
    s = spectra(n)
    s.covariance[:] = 0.
    s.lf_mean[:] = 0.
    # Perfect knowledge of attenuated magnitude removes lensing variance too.
    s.lf_variance[:] = 0.
    p = P0.copy()
    # For s = +/-1 and u = +1 in residual SDs the log odds are
    # 2 rho / (1 - rho^2). Give the positive point twice the targeting mass.
    # Intrinsic odds 2 or 1/2 then yield selected odds 4 or 1.
    odds = sign * np.log(2.)
    p[-1] = odds / (1. + np.sqrt(1. + odds**2))
    mean = cp.population_moments(p, s.arrays())[0]
    dn = np.ones((n, 5, 2))
    dn[:, :3] = mean[:, :, None]
    dn[:, 2] += np.exp(p[9])
    dn[:, 0] += np.exp(p[4]) * np.array([-1., 1.])
    dn[:, 4] = [1., 2.]
    up = dn[:, [0, 1, 2, 4]].copy()
    n_positive = 8 if sign > 0 else 5
    up[:n_positive, 3, 0] = 0.
    up[n_positive:, 3, 1] = 0.
    fit = cp.ConditionalPopulationFit(s, up, dn)
    value, grad = fit.loss(p)
    assert abs(grad[-1]) < 1e-10
    for delta in [-.1, .1]:
        trial = p.copy()
        trial[-1] += delta
        assert fit.loss(trial)[0] > value
