"""Selection correction for quality cuts, and the expected bias of the plot."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from scipy.stats import norm

from qvc.hubble import conditional_population as cp
from qvc.hubble import quality_cuts as qc
from qvc.hubble.expected_bias import expected_bias

P0 = np.array([.3, -23., 7., -3., np.log(.12), .2, -.05, np.log(.3), 0., np.log(.8), -.3])


@pytest.fixture(scope="module")
def sample():
    n, nodes, rng = 300, 256, np.random.default_rng(3)
    z = rng.uniform(.4, 3., n)
    cov = np.broadcast_to(np.diag([.02, .01, 1e-4, 1e-4, 1e-3]), (n, 5, 5)).copy()
    m = cp.distance(z, .3)[0] - 24. + rng.normal(0, .6, n)
    s = cp.SpectralInputs(z, m, cov, np.zeros(n), np.ones(n))
    mean, V, *_ = cp.population_moments(P0, s.arrays())
    L = np.linalg.cholesky(V)
    truth = mean + np.einsum("nab,nb->na", L, rng.normal(size=(n, 3)))
    seen = truth + rng.normal(0, .2, (n, 3))
    # Nodes follow the population, so the base mass divides that density out.
    r = rng.normal(size=(2, n, 3, nodes))
    x = mean[None, :, :, None] + np.einsum("nab,snbk->snak", L, r)
    base = .5 * (r**2).sum(2)
    base -= base.max(2, keepdims=True)
    lc = base[0] - .5 * ((x[0] - seen[:, :, None])**2).sum(1) / .2**2
    up = np.concatenate([x[0], np.exp(lc - lc.max(1, keepdims=True))[:, None]], axis=1)
    dn = np.concatenate([x[1], np.ones((n, 1, nodes)), np.exp(base[1])[:, None]], axis=1)
    design = qc.design(z, m, rng.integers(100, 900, n), np.resize(["SDSS", "BOSS", "eBOSS"], n))
    folds = qc.plate_folds(np.arange(n) // 3)
    draws = [qc.latent_draws(P0, s, up, np.random.default_rng(f), 24) for f in range(qc.FOLDS)]
    label = rng.random(n) < expit(1. + 2. * (truth[:, 0] - mean[:, 0]))
    return s, up, dn, design, folds, draws, label


def test_kind_decides_which_integral_is_changed(sample):
    s, up, dn, x, folds, draws, label = sample
    ratio = {}
    for kind in qc.KINDS:
        gates = qc.fit_gates([qc.Cut("c", label, kind)], x, draws, folds)
        a, t = qc.correct_tables(gates, x, folds, up, dn)
        with np.errstate(divide="ignore", invalid="ignore"):
            top, bottom = np.log(a[:, 3] / up[:, 3]), np.log(t[:, 4] / dn[:, 4])
        for i in (0, 7, 150):
            g = gates[folds[i]][0][1]
            expected = [g.log_pass(x[i:i + 1], qc._scaled(v[i:i + 1, :3]))[0] for v in (up, dn)]
            if kind == "light_curve":
                expected[0] = np.zeros_like(expected[0])
            shift = bottom[i, 0] - expected[1][0]
            np.testing.assert_allclose(bottom[i] - shift, expected[1], atol=1e-9)
            np.testing.assert_allclose(top[i] - shift, expected[0], atol=1e-9)
        ratio[kind] = cp.ConditionalPopulationFit(s, a, t).per_object(P0)[0]
    before = cp.ConditionalPopulationFit(s, up, dn).per_object(P0)[0]
    assert (ratio["light_curve"] > before).all()
    assert abs(ratio["independent"] - before).max() > 1e-3
    assert (ratio["light_curve"] > ratio["independent"]).all()


def test_gates_are_trained_without_their_own_fold_and_on_earlier_passes(sample):
    *_, x, folds, draws, label = sample
    second = np.random.default_rng(8).random(len(x)) < .7
    cuts = [qc.Cut("a", label), qc.Cut("b", second, "light_curve")]
    gates = qc.fit_gates(cuts, x, draws, folds)
    for f in range(qc.FOLDS):
        assert gates[f][0][1].fit["n"] == (folds != f).sum()
        assert gates[f][1][1].fit["n"] == ((folds != f) & label).sum()
    np.testing.assert_array_equal(qc.keep_all(cuts), label & second)


def test_plates_stay_in_one_fold():
    folds = qc.plate_folds(np.repeat(np.arange(200), 4)).reshape(-1, 4)
    assert (folds == folds[:, :1]).all() and set(folds.ravel()) == set(range(qc.FOLDS))


def test_light_curve_cut_correction_recovers_a_known_mean():
    """The label is a function of the noisy light-curve value itself."""
    rng = np.random.default_rng(5)
    n, s, e = 20000, .5, .3
    q = rng.normal(0, s, n)
    seen = q + rng.normal(0, e, n)
    passed = rng.random(n) < expit(1 + 4 * seen)
    v = 1 / (1 / s**2 + 1 / e**2)
    draws = (v * seen / e**2)[:, None] + np.sqrt(v) * rng.normal(size=(n, 24))
    g = qc.fit_light_curve_gate(np.ones((n, 1)), draws[:, :, None], passed, penalty=.1)
    grid = np.linspace(-3, 3, 601)
    lp = g.log_pass(np.ones((1, 1)), grid[None, :, None])[0]
    keep = seen[passed]

    def loss(mu, corrected):
        top = norm.logpdf(keep, mu, np.hypot(s, e)).sum()
        prior = norm.logpdf(grid, mu, s)
        return -top + corrected * len(keep) * (logsumexp(prior + lp) - logsumexp(prior))

    naive, fixed = [minimize_scalar(loss, bounds=(-1, 1), args=(c,), method="bounded").x
                    for c in (0., 1.)]
    assert naive > .08
    assert abs(fixed) < .03


def test_fit_quality_cuts_use_one_spectral_gate_then_optional_limits():
    table = dict(m_2500_dereddened=[16., 19., 28.],
                 m_2500_attenuated_model=[20., 19., 28.],
                 loo_chi2_eff=[.9, 1.2, 1.], sed_reduced_chi2=[.3, 1., 7.],
                 chi2_definition=["fitted_sigma_v1"] * 3)
    mag, = qc.fit_quality_cuts(table)
    assert (mag.name, mag.kind) == ("magnitudes", "independent")
    np.testing.assert_array_equal(mag.passed, [True, True, False])
    again, sed, loo = qc.fit_quality_cuts(table, loo_max=1., sed_max=5.)
    np.testing.assert_array_equal(again.passed, mag.passed)
    assert (sed.kind, loo.kind) == ("independent", "light_curve")
    np.testing.assert_array_equal(sed.passed, [True, True, False])
    np.testing.assert_array_equal(loo.passed, [True, False, True])
    with pytest.raises(ValueError, match="missing for 1"):
        qc.fit_quality_cuts(dict(table, loo_chi2_eff=[1., np.nan, .8]), loo_max=1.)
    with pytest.raises(ValueError, match="one value"):
        qc.fit_quality_cuts(dict(table, loo_chi2_eff=[1.]), loo_max=1.)


def test_magnitude_cut_uses_attenuated_summary_directly():
    values = np.ma.array([15., 27., 14.999, 27.001, np.nan, np.inf, -np.inf, 20.])
    values[-1] = np.ma.masked
    original = values.copy()
    result, = qc.fit_quality_cuts({"m_2500_attenuated_model": values})
    np.testing.assert_array_equal(result.passed, np.arange(len(values)) < 2)
    np.testing.assert_array_equal(values.data, original.data)
    np.testing.assert_array_equal(values.mask, original.mask)
    with pytest.raises(KeyError, match="m_2500_attenuated_model"):
        qc.fit_quality_cuts(dict(m_2500_dereddened=[18.], a_2500_total=[1.]))


def test_magnitude_cut_ignores_intrinsic_magnitude_and_dust():
    table = dict(m_2500_attenuated_model=[15., 27., 23., 28.],
                 m_2500_dereddened=[14., 29., np.nan, 20.],
                 a_2500_total=[0., 1., np.nan, 0.])
    result, = qc.fit_quality_cuts(table)
    np.testing.assert_array_equal(result.passed, [True, True, True, False])


@pytest.mark.parametrize("values", [20., [[20.]]])
def test_magnitude_labels_refuse_broadcasting(values):
    with pytest.raises(ValueError, match="one value"):
        qc.fit_quality_cuts(dict(m_2500_attenuated_model=values))


def test_varying_slopes_match_a_hand_built_gate(sample):
    s, up, dn, x, folds, draws, label = sample
    for kind in qc.KINDS:
        gates = qc.fit_gates([qc.Cut("c", label, kind)], x, draws, folds, vary_slopes=True)
        a, t = qc.correct_tables(gates, x, folds, up, dn, vary_slopes=True)
        i, g = 7, gates[folds[7]][0][1]
        q = qc._scaled(dn[i:i + 1, :3])[0]
        b, slope = g.theta[:x.shape[1]], g.theta[x.shape[1]:].reshape(4, 3)
        slope = slope[0] + x[i, 1] * slope[1] + x[i, 3] * slope[2] + x[i, 6] * slope[3]
        expected = np.log(expit(x[i] @ b + q @ slope))
        with np.errstate(divide="ignore"):
            got = np.log(t[i, 4] / dn[i, 4])
        np.testing.assert_allclose(got - got[0], expected - expected[0], atol=1e-9)
        assert np.isfinite(cp.ConditionalPopulationFit(s, a, t).per_object(P0)[0]).all()


def test_varying_slopes_follow_the_epochs():
    """Passing follows the measured value, and few epochs measure q badly."""
    rng = np.random.default_rng(2)
    n = 6000
    x = np.zeros((n, 10))
    x[:, 0], x[:, 6] = 1., rng.choice([-1., 1.], n)
    q = rng.normal(size=(n, 1, 3))
    passed = rng.random(n) < expit(.5 + (1 + x[:, 6]) * q[:, 0, 0])
    folds = np.arange(n) % qc.FOLDS
    cuts = [qc.Cut("c", passed, "light_curve")]
    slope = qc.fit_gates(cuts, x, [q] * qc.FOLDS, folds, vary_slopes=True)[0][0][1].theta[10:]
    assert abs(slope[0] - 1) < .15 and abs(slope[9] - 1) < .15


def test_invalid_cuts_raise(sample):
    *_, x, folds, draws, label = sample
    with pytest.raises(ValueError, match="kind"):
        qc.Cut("a", label, "other")
    with pytest.raises(ValueError, match="boolean"):
        qc.Cut("a", label.astype(float))
    with pytest.raises(ValueError, match="same AGNs"):
        qc.fit_gates([qc.Cut("a", label[:-1])], x, draws, folds)
    assert qc.light_curve_snr([[10., 4.], [6., 8.]], [[2., 2.], [2., 2.]]) == 3.5


def test_expected_bias_matches_gaussian_algebra(sample):
    s, *_ = sample
    s, mean = s.take(slice(3)), cp.population_moments(P0, s.arrays())[0][:3]
    rng = np.random.default_rng(1)
    width, x = .1, mean[:, :, None] + .5 * rng.normal(size=(3, 3, 200000))
    r2 = ((x - mean[:, :, None])**2).sum(1)
    lc = np.concatenate([x, np.exp(-.5 * r2 * (1 / width**2 - 1 / .5**2))[:, None]], axis=1)
    flat = np.concatenate([x, np.zeros((3, 1, 200000)), np.exp(.5 * r2 / .25 - 20)[:, None]], axis=1)
    out = expected_bias(P0, s, lc, np.zeros(lc[:, 0].shape), flat)
    np.testing.assert_allclose(out["magnitude"],
                               s.m2500 - cp.distance(s.z, .3)[0] - P0[1] - mean[:, :2] @ P0[2:4])
    center, dex = np.log10(940 / 200), .55
    pull = (center - mean[:, 1]) / dex**2 / (1 / width**2 + 1 / dex**2)
    np.testing.assert_allclose(out["light_curve"], -P0[3] * pull, atol=.02)
    assert (out["cuts"] == 0).all() and abs(out["targeting"]).max() < .15
    parts = ("magnitude", "targeting", "cuts", "light_curve")
    np.testing.assert_allclose(out["total"], sum(out[k] for k in parts))
