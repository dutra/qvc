"""Host-fraction cut: pass probabilities and their place in the likelihood."""
import jax
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from scipy.stats import beta as beta_dist, norm

jax.config.update("jax_enable_x64", True)

from qvc.hubble.conditional_eiv import Nodes, conditional_loglike
from qvc.hubble.host_cut import (
    FAMILIES, HostGate, _log_density, condition_nodes, condition_packed, fit_gate, host_status)

THETA = dict(
    gaussian=[.05, .02, .03, np.log(.08)],
    logistic=[2., .5, -.7],
    logit_normal=[-3., .6, .8, np.log(1.5)],
    floor_beta=[-.4, .5, .3, -1.5, .4, .6, np.log(6.)],
)


def gate(family, limit=.2, floor=.01):
    return HostGate(family, np.array(THETA[family]), 2, 1, limit, floor, {})


@pytest.mark.parametrize("family", ["gaussian", "logit_normal", "floor_beta"])
def test_pass_probability_is_the_integral_of_the_fitted_distribution(family):
    x, q = np.array([[1., .7]]), np.array([[[.4]]])
    g = gate(family)

    def density(h):
        value = _log_density(g.theta, family, x, q, np.array([h]), np.array([h < .2]), .01)
        # The two normal forms leave out 1/sqrt(2 pi), and dh -> d logit(h).
        constant = 1. if family == "floor_beta" else 1. / np.sqrt(2 * np.pi)
        jacobian = dict(gaussian=1., logit_normal=1. / (h * (1 - h)),
                        floor_beta=1. / .99)[family]
        return constant * jacobian * np.exp(float(value[0, 0]))

    if family == "gaussian":
        expected = quad(density, -1., .2, epsabs=1e-11)[0]
    else:
        below = _log_density(g.theta, family, x, q, np.array([.001]), np.array([True]), .01)
        expected = np.exp(float(below[0, 0])) + quad(density, .01, .2, epsabs=1e-11)[0]
    np.testing.assert_allclose(np.exp(g.log_pass(x, q))[0, 0], expected, rtol=1e-7)


@pytest.mark.parametrize("family", FAMILIES)
def test_cut_cancels_when_it_does_not_depend_on_variability(family):
    rng = np.random.default_rng(3)
    lc = Nodes(rng.normal(size=(60, 3)), rng.normal(size=60))
    target = Nodes(rng.normal(size=(80, 3)), rng.normal(size=80))
    g = gate(family).without_latent()
    x = np.array([[1., -1.3]])
    cut = [condition_nodes(t, g.log_pass(x, t.x[None, :, :1])[0]) for t in (lc, target)]
    before = conditional_loglike(lc, target, np.zeros(3), np.eye(3))
    after = conditional_loglike(*cut, np.zeros(3), np.eye(3))
    np.testing.assert_allclose(after, before, rtol=1e-12)
    # With the q dependence the likelihood must change.
    g = gate(family)
    cut = [condition_nodes(t, g.log_pass(x, t.x[None, :, :1])[0]) for t in (lc, target)]
    assert abs(conditional_loglike(*cut, np.zeros(3), np.eye(3))[0] - before[0]) > 1e-4


def test_packed_tables_match_separate_nodes():
    rng = np.random.default_rng(8)
    a, b = rng.random((4, 30)), rng.random((4, 50))
    a[:, -3:] = 0
    la, lb = -rng.exponential(5, a.shape) - 800, -rng.exponential(5, b.shape) - 800
    u, d = condition_packed(a, b, la, lb)
    with np.errstate(divide="ignore"):
        expected = logsumexp(np.log(a) + la, axis=1) - logsumexp(np.log(b) + lb, axis=1)
    np.testing.assert_allclose(np.log(u.sum(1) / d.sum(1)), expected, rtol=1e-11)
    with pytest.raises(ValueError):
        condition_packed(a, b, la, -lb)


def test_missing_host_is_not_a_failure():
    measured, passed = host_status([.1, .3, np.nan, .2], .2)
    assert measured.tolist() == [True, True, False, True]
    assert passed.tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="without a measured host"):
        fit_gate("logistic", np.ones((4, 1)), np.zeros((4, 2, 1)), [.1, .3, np.nan, .2])
    with pytest.raises(ValueError):
        host_status([1.2], .2)


def _draw_host(family, x, q, rng):
    t = np.array(THETA[family])
    eta = x @ t[:2] + q * t[2]
    n = len(q)
    if family == "gaussian":
        return np.clip(rng.normal(eta, np.exp(t[3])), 0, 1)
    if family == "logit_normal":
        return expit(rng.normal(eta, np.exp(t[3])))
    if family == "floor_beta":
        m, c = expit(x @ t[3:5] + q * t[5]), np.exp(t[6])
        h = .01 + .99 * beta_dist.rvs(m * c, (1 - m) * c, random_state=rng)
        return np.where(rng.random(n) < expit(eta), h, .001)
    return np.where(rng.random(n) < expit(eta), .05, .4)


@pytest.mark.parametrize("family", ["logistic", "logit_normal", "floor_beta"])
def test_training_recovers_the_pass_probability(family):
    rng = np.random.default_rng(17)
    x, q = np.c_[np.ones(6000), rng.normal(size=6000)], rng.normal(size=6000)
    host = _draw_host(family, x, q, rng)
    g = fit_gate(family, x, q[:, None, None], host, penalty=.1, starts=2)
    truth = np.exp(gate(family).log_pass(x, q[:, None, None]))
    np.testing.assert_allclose(np.exp(g.log_pass(x, q[:, None, None])), truth, atol=.06)
    np.testing.assert_allclose(g.theta, THETA[family], atol=.25)


def test_correction_recovers_a_known_offset_with_an_estimated_gate():
    """Kept objects are biased. The correction removes the bias, the cut alone does not."""
    rng = np.random.default_rng(41)
    n, s, e = 20000, .5, .3
    q = rng.normal(0, s, n)
    seen = q + rng.normal(0, e, n)
    host = np.where(rng.random(n) < expit(.3 + 3 * q), .05, .4)
    v = 1 / (1 / s**2 + 1 / e**2)
    draws = (v * seen / e**2)[:, None] + np.sqrt(v) * rng.normal(size=(n, 24))
    g = fit_gate("logistic", np.ones((n, 1)), draws[:, :, None], host, penalty=.1, starts=2)
    keep = seen[host < .2]
    grid = np.linspace(-3, 3, 401)
    lp = g.log_pass(np.ones((1, 1)), grid[None, :, None])[0]

    def loss(mu, corrected):
        prior = norm.logpdf(grid, mu, s) + corrected * lp
        # Bin the kept objects, since the integral depends only on the measured value.
        counts, edges = np.histogram(keep, 200)
        mid = .5 * (edges[1:] + edges[:-1])
        top = logsumexp(prior + norm.logpdf(mid[:, None], grid, e), axis=1)
        return -(counts * (top - logsumexp(prior))).sum()

    naive, fixed = [minimize_scalar(loss, bounds=(-1, 1), args=(c,), method="bounded").x
                    for c in (0., 1.)]
    assert naive > .1
    assert abs(fixed) < .03


@pytest.mark.parametrize("family", FAMILIES)
def test_host_at_the_floor_or_at_one_is_finite(family):
    x, q = np.ones((3, 2)), np.zeros((3, 1, 1))
    h = np.array([0., .01, 1.])
    value = _log_density(np.array(THETA[family]), family, x, q, h, h < .2, .01)
    assert np.isfinite(np.asarray(value)).all()


def test_misaligned_nodes_change_the_likelihood():
    """Unlike the cancellation, this fails if q is matched to the wrong nodes."""
    grid = np.linspace(-6, 6, 4001)
    x = np.zeros((len(grid), 3))
    x[:, 0] = grid
    step = np.log(grid[1] - grid[0])
    lc = Nodes(x, norm.logpdf(grid, .8, .5) + step)
    flat = Nodes(x, np.full(len(grid), step))
    lp = gate("logistic").log_pass(np.array([[1., .2]]), grid[None, :, None])[0]
    got = conditional_loglike(condition_nodes(lc, lp), condition_nodes(flat, lp),
                              np.zeros(3), np.eye(3))[0]

    def mean_pass(mu, sd):
        return quad(lambda t: expit(2 + .5 * .2 - .7 * t) * norm.pdf(t, mu, sd), -9, 9)[0]
    post = 1 / (1 + 1 / .25)
    expected = (norm.logpdf(.8, 0, np.sqrt(1.25)) + np.log(mean_pass(post * .8 / .25, post**.5))
                - np.log(mean_pass(0, 1)))
    np.testing.assert_allclose(got, expected, rtol=1e-6)
