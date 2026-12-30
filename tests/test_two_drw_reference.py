"""Direct reference prior, independent of interim and population integration."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from qvc.hubble import conditional_population as cp
from qvc.light_curve.two_drw.fit import (
    diagnostics, direct_weights, likelihood_table, load, save, summarize,
)
from qvc.light_curve.two_drw.priors import FIXED, LN10, prior
from qvc.light_curve.two_drw.reference import (
    DIRECT_REFERENCE, FIXED_DIRECT_REFERENCE, HISTORICAL_DIRECT_REFERENCE,
    TAU_POPULATION_DAYS, TAU_POPULATION_DEX, reference_log_prior,
)


def example():
    p = prior()
    rng = np.random.default_rng(52)
    x = p.physical(p.center + rng.normal(size=(2, 256, 26)) @ p.root.T)
    w = rng.normal(size=x.shape[:2])
    j = 0.7 * x[..., 1] - 0.3 * x[..., 0]
    ancestors = np.tile(np.arange(x.shape[1]), (2, 1))
    return p, x, w, j, ancestors


def test_reference_prior_once_and_likelihood_mass_unchanged():
    p, x, w, j, ancestors = example()
    q = p.coordinates(x)
    expected = (
        w - p.log_interim(x) - .5 * q[..., 2]**2 + j
        - .5 * ((x[..., 1] - np.log(940.0)) / (.55 * LN10))**2
    )
    np.testing.assert_allclose(direct_weights(p, x, w, j), expected)
    assert TAU_POPULATION_DAYS == 940.0 and TAU_POPULATION_DEX == .55
    model = SimpleNamespace(prior=p, log_jeffreys=lambda _: j)
    table = likelihood_table(p, x, w)
    result = summarize(model, x, w, ancestors)
    np.testing.assert_array_equal(result["lc_nodes"], table)
    assert result["direct_reference"] == DIRECT_REFERENCE
    assert result["direct_summary_complete"]
    assert result["direct_tau_days"] == 940.0 and result["direct_tau_dex"] == .55
    np.testing.assert_allclose(result["log_direct"], expected - logsumexp(expected))
    np.testing.assert_allclose(result["post_mean"], softmax(expected.ravel()) @ x.reshape(-1, 26))
    # Hubble's fitted marginal color law coincides with the standalone law
    # when evaluated at center 0 and width 1. Only coordinate pivots differ.
    pars = cp.BOUNDS.mean(axis=1)
    pars[8:10] = 0.0
    t = x[..., 1] / LN10 - np.log10(cp.TAU_PIVOT)
    hubble = table[..., 3] + cp.prediction_log_prior(pars, t, q[..., 2], j)
    np.testing.assert_allclose(softmax(hubble.ravel()), softmax(expected.ravel()), atol=2e-15)
    np.testing.assert_allclose(
        reference_log_prior(t, j, pivot_days=cp.TAU_PIVOT),
        j - .5 * ((x[..., 1] / LN10 - np.log10(940.0)) / .55)**2,
    )


def test_archived_weights_are_migrated_without_relabeling_full_moments(tmp_path):
    p, x, w, j, anc = example()
    q = p.coordinates(x)
    old = (
        w - p.log_interim(x) - .5*q[..., 2]**2 + j
        - .5*((x[..., 1] - np.log(900.0))/(.55*LN10))**2
    )
    result = summarize(SimpleNamespace(prior=p, log_jeffreys=lambda _: j), x, w, anc)
    prev_mean = softmax(old.ravel()) @ x.reshape(-1, 26)
    zero = x.reshape(-1, 26) - prev_mean
    prev_cov = (zero.T * softmax(old.ravel())) @ zero
    for k in ("direct_reference", "direct_summary_complete", "direct_tau_days", "direct_tau_dex"):
        result.pop(k)
    result.update(
        schema="qvc.two-drw.v1", model=p.name, prior_digest=p.fingerprint(),
        population_pivot=p.pivot, population_units=p.units,
        log_direct=old-logsumexp(old), post_mean=prev_mean, post_cov=prev_cov,
        direct_stats=diagnostics(old, anc), integration_ok=False,
        post_median=np.arange(26, dtype=float), loo=0.88, loo_median=0.88,
        loo_source="new standalone median", loo_map=0.91,
        target_nodes=likelihood_table(p, x, w+0.7),
    )
    file = tmp_path / "old.npz"
    save(result, file)
    before = file.read_bytes()
    revised = load(file)
    assert revised["prior_digest"] == p.fingerprint()
    assert revised["direct_reference"] == DIRECT_REFERENCE
    assert not revised["direct_summary_complete"]
    assert revised["archived_direct_reference"] == HISTORICAL_DIRECT_REFERENCE
    for k in (
        "log_direct", "post_mean", "post_cov", "post_median", "direct_stats",
        "loo", "loo_median", "loo_source",
    ):
        np.testing.assert_array_equal(revised["archived_" + k], result[k])
    for k in ("post_mean", "post_cov", "post_median", "loo", "loo_median", "loo_source"):
        assert k not in revised
    np.testing.assert_array_equal(revised["loo_map"], result["loo_map"])
    for k in ("lc_nodes", "target_nodes", "ancestor", "log_jeffreys", "interim_stats"):
        np.testing.assert_array_equal(revised[k], result[k])
    expected = direct_weights(p, x, w, j)
    np.testing.assert_allclose(revised["log_direct"], expected-logsumexp(expected), atol=2e-14)
    np.testing.assert_allclose(revised["direct_stats"], diagnostics(expected, anc), atol=1e-10)
    assert file.read_bytes() == before
    migrated = tmp_path / "migrated.npz"
    save(revised, migrated)
    again = load(migrated)
    np.testing.assert_array_equal(again["log_direct"], revised["log_direct"])
    np.testing.assert_array_equal(again["archived_post_mean"], prev_mean)
    np.testing.assert_array_equal(again["archived_post_median"], result["post_median"])
    np.testing.assert_array_equal(again["archived_loo"], result["loo"])
    assert "post_median" not in again and "loo" not in again


def test_unrecoverable_archive_is_explicit_and_fixed_legacy_unchanged(tmp_path):
    p = prior()
    old = tmp_path / "old.npz"
    save(dict(schema="qvc.two-drw.v1", model=p.name, prior_digest=p.fingerprint(),
              log_direct=np.zeros((2, 5)), post_mean=np.ones(26),
              post_median=np.arange(26), loo=0.88), old)
    result = load(old)
    assert not result["direct_summary_complete"]
    assert result["direct_reference"] == HISTORICAL_DIRECT_REFERENCE
    assert "log_direct" not in result and "post_mean" not in result
    np.testing.assert_array_equal(result["archived_post_mean"], np.ones(26))
    np.testing.assert_array_equal(result["archived_post_median"], np.arange(26))
    assert "post_median" not in result and "loo" not in result
    save(result, old)
    again = load(old)
    assert again["direct_reference"] == HISTORICAL_DIRECT_REFERENCE
    np.testing.assert_array_equal(again["archived_post_median"], np.arange(26))
    assert "post_median" not in again and "loo" not in again

    fixed = prior(FIXED)
    x = fixed.physical(np.broadcast_to(fixed.center, (2, 5, 6)))
    w = np.arange(10.).reshape(2, 5)
    np.testing.assert_array_equal(direct_weights(fixed, x, w, 100*w), w)
    save(dict(schema="qvc.two-drw.v1", model=FIXED, prior_digest=fixed.fingerprint(),
              log_direct=w-logsumexp(w), post_mean=np.zeros(6)), old)
    result = load(old, model=FIXED)
    assert result["direct_reference"] == FIXED_DIRECT_REFERENCE
    np.testing.assert_array_equal(result["log_direct"], w-logsumexp(w))
    np.testing.assert_array_equal(result["post_mean"], np.zeros(6))


def test_reference_is_invariant_under_log_coordinate_pivot():
    t = np.log10(np.geomspace(20, 8000, 30))
    j = np.linspace(-1, 2, len(t))
    a = reference_log_prior(t, j, pivot_days=1.0)
    b = reference_log_prior(t - np.log10(200.), j, pivot_days=200.)
    c = reference_log_prior(t - np.log10(940.), j, pivot_days=940.)
    np.testing.assert_allclose(a, b, atol=3e-15)
    np.testing.assert_allclose(a, c, atol=3e-15)
