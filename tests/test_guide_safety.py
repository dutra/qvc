import numpy as np
import pytest
from scipy.stats import multivariate_normal

from qvc.light_curve.two_drw.integration import Guide, defensive_guide, guide_overlap


def log_bound(ref, guide):
    delta = ref.mean - guide.mean
    gap = guide.covariance - ref.covariance
    assert np.linalg.eigvalsh(gap).min() > 0
    return .5 * (np.linalg.slogdet(guide.covariance)[1]
                 - np.linalg.slogdet(ref.covariance)[1]
                 + delta @ np.linalg.solve(gap, delta))


def test_overlap_batch_normalization():
    cov = np.diag([.3, 2., .7])
    means = np.array([[0., 0., 0.], [1., -.5, .2], [300., 0., 0.]])
    result = guide_overlap(means, cov, means[0], cov)
    expected = np.exp(-np.einsum('ni,ij,nj->n', means, np.linalg.inv(cov), means)/8)
    np.testing.assert_allclose(result, expected, atol=1e-14)
    assert result[0] == 1 and np.all((result >= 0) & (result <= 1))
    # One reference weighted by a different guide has normalized density.
    ref = Guide(means[1], cov)
    guide = Guide(means[0], 1.6*cov)
    rng = np.random.default_rng(123)
    points = rng.multivariate_normal(guide.mean, guide.covariance, size=150000)
    ratio = np.exp(ref.log_density(points)-guide.log_density(points))
    np.testing.assert_allclose(ratio.mean(), 1., atol=.01)
    np.testing.assert_allclose(np.sqrt(ratio).mean(),
                               guide_overlap(ref.mean, cov, guide.mean, guide.covariance),
                               atol=.005)
    np.testing.assert_allclose(guide.log_density(points[:30]),
                               multivariate_normal.logpdf(points[:30], guide.mean, guide.covariance))


def test_matching_guide_keeps_envelope():
    ref = Guide(np.zeros(3), np.eye(3))
    expected = Guide.envelope([ref], 1.10)
    guide = defensive_guide([ref])
    np.testing.assert_array_equal(guide.mean, expected.mean)
    np.testing.assert_array_equal(guide.covariance, expected.covariance)


def test_repair_covariance_for_multi_anchor():
    refs = [Guide(np.array([0., 0., .1]), np.diag([.9, 1.2, .8])),
            Guide(np.array([.3, -.1, -.1]), np.diag([2., .6, 1.8])),
            Guide(np.array([-.2, .2, 0.]), np.diag([.8, 1.2, .6]))]
    old = Guide.envelope(refs, 1.10)
    assert any(np.linalg.eigvalsh(old.covariance-r.covariance).min()<0 for r in refs)
    guide = defensive_guide(refs)
    assert np.linalg.eigvalsh(guide.covariance-old.covariance).min()>0
    for ref in refs:
        bound = log_bound(ref, guide)
        assert bound <= np.log(16)
        max_point = ref.mean + ref.covariance @ np.linalg.solve(
            guide.covariance-ref.covariance, ref.mean-guide.mean)
        np.testing.assert_allclose(ref.log_density(max_point)-guide.log_density(max_point),
                                   bound, atol=1e-10)


def test_remote_narrow_anchor_warns_with_finite_guide():
    refs = [Guide(np.array([-20., 0., 0.]), np.eye(3)),
            Guide(np.array([20., 0., 0.]), np.eye(3)*.01)]
    with pytest.warns(RuntimeWarning, match="exceeds log"):
        guide = defensive_guide(refs)
    bounds = [log_bound(ref, guide) for ref in refs]
    assert np.isfinite(bounds).all() and max(bounds)>np.log(16)
