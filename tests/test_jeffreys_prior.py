"""Jeffreys prior checks against closed forms and independent derivatives."""
import numpy as np
import pytest

from qvc.light_curve.jeffreys_prior import jeffreys_spline, log_jeffreys


def damped(times):
    lag = np.abs(times[:, None] - times)
    return lambda ln_tau: np.exp(-lag / np.exp(ln_tau))


def test_two_epochs_match_closed_form():
    # Without noise the sum and difference modes have variances s2(1 +- r).
    lag, tau, sigma = 30., 100., .2
    r = np.exp(-lag / tau)
    dr = r * lag / tau
    signal = sigma**2 * np.array([[1., r], [r, 1.]])
    slope = sigma**2 * np.array([[0., dr], [dr, 0.]])
    up, down = dr / (1 + r), -dr / (1 - r)
    info = np.array([[4., up + down], [up + down, .5 * (up**2 + down**2)]])
    expected = .5 * np.log(np.linalg.det(info))
    assert log_jeffreys(signal, 2 * signal, slope) == pytest.approx(expected, abs=1e-10)


def test_fisher_matches_expected_curvature():
    times = np.sort(np.random.default_rng(3).uniform(0, 900, 25))
    unit, noise = damped(times), np.diag(np.linspace(.01, .04, 25)) + .5
    theta = np.array([np.log(.3), np.log(120.)])

    def cov(x):
        return np.exp(2 * x[0]) * unit(x[1]) + noise

    truth = cov(theta)

    def expected_nll(x):
        c = cov(x)
        return .5 * (np.linalg.slogdet(c)[1] + np.trace(np.linalg.solve(c, truth)))

    h, e = 1e-3, np.eye(2) * 1e-3
    info = np.array([[(expected_nll(theta + a + b) - expected_nll(theta + a - b)
                       - expected_nll(theta - a + b) + expected_nll(theta - a - b)) / (4 * h * h)
                      for b in e] for a in e])
    signal = np.exp(2 * theta[0]) * unit(theta[1])
    slope = np.exp(2 * theta[0]) * (unit(theta[1] + h) - unit(theta[1] - h)) / (2 * h)
    got = log_jeffreys(truth, 2 * signal, slope)
    assert got == pytest.approx(.5 * np.linalg.slogdet(info)[1], abs=1e-3)


def test_spline_reproduces_direct_values_between_grid_points():
    times = np.sort(np.random.default_rng(8).uniform(0, 1500, 40))
    unit, noise = damped(times), np.diag(np.full(40, .02**2))
    spline = jeffreys_spline(unit, noise)
    for s, t in [(np.log(.1), np.log(80.)), (np.log(.3), np.log(400.))]:
        scale, h = np.exp(2 * s), 1e-3
        slope = scale * (unit(t + h) - unit(t - h)) / (2 * h)
        direct = log_jeffreys(scale * unit(t) + noise, 2 * scale * unit(t), slope)
        assert spline.ev(s, t) == pytest.approx(direct, abs=.05)


def test_unmeasurable_parameters_raise():
    signal = np.eye(3)
    with pytest.raises(ValueError, match="measurable"):
        log_jeffreys(signal * 2, 2 * signal, np.zeros((3, 3)))
