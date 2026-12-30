"""Regression tests use generated densities with analytic integrals."""
import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import norm

from qvc.hubble.conditional_eiv import Nodes, conditional_loglike, pack_targeting, targeting_nodes


def domain():
    return np.array([[-2., 2.]] * 3 + [[-4., 3.5]])


@pytest.mark.parametrize("b", [2.25, 3.45])
def test_remote_noise_mode_against_analytic_integral(b):
    # A narrow likelihood supported at least five prior widths above the mean.
    a = -1.75
    sd, error = 0.77, 0.21

    def imaging(x):
        return norm.logpdf(x[:, 3], b, error)

    var = 1 / (sd**-2 + error**-2)
    mu = var * (a / sd**2 + b / error**2)
    limits = domain()[-1]
    mass = np.diff(norm.cdf(limits, mu, np.sqrt(var)))[0]
    prior_mass = np.diff(norm.cdf(limits, a, sd))[0]
    expected = norm.logpdf(b, a, np.hypot(error, sd)) + np.log(mass / prior_mass)
    for seed in (32, 72):
        nodes = targeting_nodes(imaging, np.zeros(3), np.eye(3), domain(), seed=seed, power=14)
        for offset in (0., 0.3):
            centre = np.full(3, offset)
            value, ess = nodes.evaluate(centre, np.eye(3))
            support = (ndtr(2 - offset) - ndtr(-2 - offset))**3
            assert value == pytest.approx(expected + np.log(support), abs=0.012)
            assert ess > 1000


def test_targeting_cancels_for_uninformative_additional_data():
    nodes = targeting_nodes(
        lambda x: -np.square(x[:, 0] - x[:, 3]),
        np.zeros(3), np.eye(3), domain(), seed=2,
    )
    lc = Nodes(nodes.x, nodes.log_weight + np.log(0.31))
    for scale in (0.5, 1., 2.):
        value, top, bottom = conditional_loglike(lc, nodes, np.zeros(3), scale * np.eye(3))
        assert value == pytest.approx(np.log(0.31))
        assert top == pytest.approx(bottom)


def test_independent_latent_gaussian_and_skewed_jitter_modes():
    def imaging(x):
        jitter = np.logaddexp(norm.logpdf(x[:, 3], 0., 0.4),
                              norm.logpdf(x[:, 3], 2., 0.25) + 9.)
        return jitter + norm.logpdf(x[:, 0], 0.6, 0.3)

    first = targeting_nodes(imaging, np.zeros(3), np.eye(3), domain(), seed=1, power=15)
    second = targeting_nodes(imaging, np.zeros(3), np.eye(3), domain(), seed=2, power=15)
    assert not np.array_equal(first.x, second.x)
    # A distinct observed Gaussian factor on x1 has a closed conditional integral.
    lc = Nodes(first.x, first.log_weight + norm.logpdf(first.x[:, 1], 0.3, 0.5))
    got, _, _ = conditional_loglike(lc, second, np.zeros(3), np.eye(3))
    expected = norm.logpdf(0.3, 0., np.sqrt(1.25))
    expected += np.log(np.diff(norm.cdf([-2., 2.], 0.24, np.sqrt(0.2)))[0])
    expected -= np.log(ndtr(2.) - ndtr(-2.))
    assert got == pytest.approx(expected, abs=0.025)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_imaging_does_not_silently_drop_an_object(value):
    with pytest.raises(ValueError, match="targeting"):
        targeting_nodes(lambda x: np.full(len(x), value), np.zeros(3), np.eye(3),
                        domain(), seed=42)


def test_large_colour_variance_does_not_erase_amplitude_precision():
    cov = np.diag([0.01, 0.09, 1.e9])
    centre = np.zeros(3)
    nodes = targeting_nodes(lambda v: np.zeros(len(v)), centre, cov, domain(),
                            seed=33, power=14)
    result, ess = nodes.evaluate(centre, cov)
    expected = np.log(2 * ndtr(2 / np.sqrt(cov.diagonal())) - 1).sum()
    assert result == pytest.approx(expected, abs=0.015)
    assert ess > 1000


def test_log_weight_shape_and_invalid_values():
    for weights in (np.zeros((2, 1)), [0., np.nan], [0., np.inf]):
        with pytest.raises(ValueError):
            Nodes(np.zeros((2, 3)), weights)
    with pytest.raises(ValueError, match="finite importance"):
        Nodes(np.zeros((2, 3)), [-np.inf] * 2).evaluate(np.zeros(3), np.eye(3))


def test_fixed_seed_and_conditional_score():
    def build():
        return targeting_nodes(lambda x: norm.logpdf(x[:, 3], 1., 0.4),
                               np.zeros(3), np.eye(3), domain(), seed=6, power=15)

    d = build()
    np.testing.assert_array_equal(d.log_weight, build().log_weight)
    u = Nodes(d.x, d.log_weight + norm.logpdf(d.x[:, 0], 0.5, 0.4))

    def trial(delta):
        return conditional_loglike(u, d, [delta, 0., 0.], np.eye(3))[0]

    score = (trial(1.e-5) - trial(-1.e-5)) / 2.e-5
    # At zero the symmetric denominator has zero score. The numerator
    # score is the mean of the truncated Gaussian product.
    from scipy.stats import truncnorm
    mu = 0.5 / 1.16
    sd = 0.4 / np.sqrt(1.16)
    expected = truncnorm.mean((-2 - mu) / sd, (2 - mu) / sd, loc=mu, scale=sd)
    assert score == pytest.approx(expected, abs=0.01)


def test_rebuild_when_the_spectral_solution_moves():
    # Reusing nodes from a different narrow population misses its new mode.
    cov = np.diag([0.05**2, 0.3**2, 0.3**2])
    old = np.array([-0.8, 0., 0.])
    new = -old

    def imaging(x):
        return norm.logpdf(x[:, 0], 0.7, 0.2)

    stale = targeting_nodes(imaging, old, cov, domain(), seed=7)
    assert stale.evaluate(new, cov)[1] < 10
    expected = norm.logpdf(new[0], 0.7, np.hypot(0.2, 0.05))
    for seed in (7, 91):
        fresh = targeting_nodes(imaging, new, cov, domain(), seed=seed)
        value, count = fresh.evaluate(new, cov)
        assert value == pytest.approx(expected, abs=0.02)
        assert count > 500


def test_packed_hd_denominator_preserves_log_integral_and_ess():
    from scipy.stats import multivariate_normal

    nodes = targeting_nodes(lambda x: -1000 - x[:, 3] ** 2,
                            np.zeros(3), np.eye(3), domain(), seed=42)
    table, shift = pack_targeting(nodes, 4096)
    assert table.flags.c_contiguous and table.shape == (5, 4096)
    assert not table[:, len(nodes.x):].any()
    np.testing.assert_array_equal(table[3], table[4])
    mean = np.full(3, 0.2)
    cov = np.eye(3)
    mass = table[4] * multivariate_normal.pdf(table[:3].T, mean, cov)
    expected, ess = nodes.evaluate(mean, cov)
    assert np.log(mass.sum()) + shift == pytest.approx(expected, abs=1e-10)
    assert mass.sum() ** 2 / (mass @ mass) == pytest.approx(ess)
    with pytest.raises(ValueError, match="capacity"):
        pack_targeting(nodes, len(nodes.x) - 1)
    with pytest.raises(ValueError, match="finite"):
        pack_targeting(Nodes(nodes.x, np.full(len(nodes.x), -np.inf)), 4096)
