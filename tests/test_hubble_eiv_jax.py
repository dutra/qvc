"""JAX port of the latent-lf EIV likelihood (float64 and mixed precision) against the numpy likelihood and astropy."""

import os
import sys

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM, FlatwCDM, Flatw0waCDM

jax = pytest.importorskip("jax")

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_lf as E  # noqa: E402
from qvc.hubble.hubble_likelihood import log_likelihood  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"
MODELS = (
    ("FlatLambdaCDM", {}),
    ("FlatwCDM", {"w0": -1.3}),
    ("Flatw0waCDM", {"w0": -0.9, "wa": -0.4}),
)
# Measured |mixed - float64| of the total ln L for these 1500 objects at points near the truth: up to 6e-5
# (float32 rounding of the objects x nodes arrays; about 3e-4 standard deviation for 21,000 objects).
MIXED_TOL_1500 = 2e-4


@pytest.fixture(scope="module")
def data():
    d = _mock(n=1500)
    d["z_err"] = np.where(np.random.default_rng(1).random(1500) < 0.7, 1e-3, 0.0)
    return d


def _numpy_ll(data, model, theta, **extra):
    common = dict(
        agn_data=data, pantheon_data=None, _sna_L=None, _sna_Lower=None, _sna_LogdetCov=None,
        cosmo_model=model, z_pivot_agn=None, agn_pivot_context=_pivot_context(), only_agn=True,
        eiv_mode="latent-lf", prior_profile=PROFILE, completeness_params=None,
    )
    common.update(extra)
    return log_likelihood(theta, **common)[0]


def test_distance_modulus_matches_astropy_over_prior_ranges():
    z = np.linspace(0.3, 3.3, 1501)
    worst = 0.0
    for om in (1e-5, 0.05, 0.3, 0.7, 0.99999):
        c = FlatLambdaCDM(H0=63.0, Om0=om)
        worst = max(worst, np.max(np.abs(np.asarray(J.jax_distmod(z, "FlatLambdaCDM", 63.0, om)) - c.distmod(z).value)))
        for w0 in (-3.0, -1.7, -1.0, 0.0, 1.0):
            c = FlatwCDM(H0=77.0, Om0=om, w0=w0)
            mu = np.asarray(J.jax_distmod(z, "FlatwCDM", 77.0, om, w0))
            worst = max(worst, np.max(np.abs(mu - c.distmod(z).value)))
            for wa in (-3.0, 0.0, 2.0):
                c = Flatw0waCDM(H0=70.0, Om0=om, w0=w0, wa=wa)
                mu = np.asarray(J.jax_distmod(z, "Flatw0waCDM", 70.0, om, w0, wa))
                worst = max(worst, np.max(np.abs(mu - c.distmod(z).value)))
    assert worst < 1e-6


@pytest.mark.parametrize("model,extra", MODELS)
def test_float64_loglike_matches_numpy(data, model, extra):
    _, labels, _ = get_model_params(model, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = _theta(TRUTH, {"H0": 72.0, "Om0": 0.31, **extra}, labels)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    ll_np = _numpy_ll(data, model, theta)
    # same distance recipe as numpy: agreement to rounding
    grid = J.EivJaxLikelihood(static, model, distance_mode="numpy_grid")
    assert abs(ll_np - float(grid.loglike_vector(labels)(theta))) < 1e-8
    # per object, with the numpy distance terms passed in
    p = dict(zip(labels, theta))
    cosmo = {"FlatLambdaCDM": FlatLambdaCDM, "FlatwCDM": FlatwCDM, "Flatw0waCDM": Flatw0waCDM}[model](
        H0=72.0, Om0=0.31, **extra)
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
    ref = E.eiv_lf_conditional(p, **E._eiv_inputs(p, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz,
                                                   pivots=_pivot_context().values))
    per_obj, valid = grid.per_object_from_distances({k: float(v) for k, v in p.items()}, mu, sl, sz)
    assert bool(valid)
    np.testing.assert_allclose(np.asarray(per_obj), ref, rtol=0, atol=1e-11)
    # accurate distances (default): differs from the numpy grid recipe only through the distances
    exact = float(J.EivJaxLikelihood(static, model).loglike_vector(labels)(theta))
    assert abs(ll_np - exact) < 1e-3


@pytest.mark.parametrize("model,extra", [MODELS[0], MODELS[2]])
def test_mixed_precision_tolerance(data, model, extra):
    _, labels, _ = get_model_params(model, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    f64 = J.EivJaxLikelihood(static, model).loglike_vector(labels)
    mixed = J.EivJaxLikelihood(static, model, precision="mixed").loglike_vector(labels)
    rng = np.random.default_rng(0)
    theta0 = _theta(TRUTH, {"H0": 72.0, "Om0": 0.31, **extra}, labels)
    diffs = []
    for _ in range(5):
        theta = theta0 * (1.0 + 1e-2 * rng.standard_normal(theta0.size))
        diffs.append(float(mixed(theta)) - float(f64(theta)))
    assert np.max(np.abs(diffs)) < MIXED_TOL_1500, diffs
    # the per-object results and their sum are float64
    lik = J.EivJaxLikelihood(static, model, precision="mixed")
    ll, _ = lik.per_object({k: float(v) for k, v in zip(labels, theta0)})
    assert ll.dtype == np.float64
    assert float(mixed(theta0)) == pytest.approx(float(np.sum(np.asarray(ll))), abs=MIXED_TOL_1500)


def test_free_error_scale_matches_numpy(data):
    static = J.eiv_static_inputs(data, _pivot_context().values)
    _, labels, _ = get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE,
                                    eiv_free_error_scale=True)
    theta = _theta(dict(TRUTH, **{E.EIV_LOG_ERR_SCALE_PARAM: np.log(1.3)}), {"H0": 70.0, "Om0": 0.3}, labels)
    ll_np = _numpy_ll(data, "FlatLambdaCDM", theta, eiv_free_error_scale=True)
    ll_j = float(J.EivJaxLikelihood(static, "FlatLambdaCDM", distance_mode="numpy_grid").loglike_vector(labels)(theta))
    assert abs(ll_np - ll_j) < 1e-8


def test_early_de_guard_alpha_guard_and_fixed_parameters(data):
    static = J.eiv_static_inputs(data, _pivot_context().values)
    _, labels, _ = get_model_params("Flatw0waCDM", only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = _theta(TRUTH, {"H0": 70.0, "Om0": 0.3, "w0": -0.5, "wa": 0.8}, labels)
    on = J.EivJaxLikelihood(static, "Flatw0waCDM", early_de_guard=True).loglike_vector(labels)
    off = J.EivJaxLikelihood(static, "Flatw0waCDM", early_de_guard=False).loglike_vector(labels)
    assert float(on(theta)) == -np.inf and np.isfinite(float(off(theta)))
    assert _numpy_ll(data, "Flatw0waCDM", theta, early_de_guard=True) == -np.inf
    theta2 = theta.copy()
    theta2[labels.index("alpha_agn")] = 5e-4
    assert float(off(theta2)) == -np.inf
    # parameters passed as fixed give the same value
    i = labels.index("H0")
    part = J.EivJaxLikelihood(static, "Flatw0waCDM").loglike_vector(labels[:i] + labels[i + 1:], fixed={"H0": 70.0})
    assert float(part(np.delete(theta, i))) == pytest.approx(float(off(theta)), abs=1e-9)


def test_rejects_unknown_options(data):
    static = J.eiv_static_inputs(data, _pivot_context().values)
    with pytest.raises(ValueError):
        J.EivJaxLikelihood(static, "FlatwpwaCDM")
    with pytest.raises(ValueError):
        J.EivJaxLikelihood(static, "FlatLambdaCDM", precision="float16")
    with pytest.raises(ValueError):
        J.EivJaxLikelihood(static, "FlatLambdaCDM", distance_mode="other")


@pytest.mark.parametrize("tau_z_setting", [0.0, 0.35, None])  # None = free (QVC_EIV_TAU_Z_FIXED=free)
@pytest.mark.parametrize("model,extra", [MODELS[0], MODELS[2]])
def test_float64_equals_numpy_tau_z_fixed_and_free(data, monkeypatch, model, extra, tau_z_setting):
    """JAX float64 likelihood = numpy #35 likelihood (no sigma_M, tau_z fixed or free) at several points."""
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", tau_z_setting)
    _, labels, _ = get_model_params(model, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    assert "log_f" not in labels
    assert (E.EIV_TAU_Z_PARAM in labels) == (tau_z_setting is None)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    lik = J.EivJaxLikelihood(static, model, distance_mode="numpy_grid")
    f = lik.loglike_vector(labels)
    truth = dict(TRUTH)
    if tau_z_setting is None:
        truth[E.EIV_TAU_Z_PARAM] = -0.4
    theta0 = _theta(truth, {"H0": 72.0, "Om0": 0.31, **extra}, labels)
    rng = np.random.default_rng(7)
    cls = {"FlatLambdaCDM": FlatLambdaCDM, "FlatwCDM": FlatwCDM, "Flatw0waCDM": Flatw0waCDM}[model]
    for k in range(4):
        theta = theta0 * (1.0 + (0.0 if k == 0 else 1e-2) * rng.standard_normal(theta0.size))
        assert abs(_numpy_ll(data, model, theta) - float(f(theta))) < 1e-8
        p = {lab: float(v) for lab, v in zip(labels, theta)}
        cosmo = cls(H0=p["H0"], Om0=p["Om0"], **{k_: p[k_] for k_ in extra})
        mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
        ref = E.eiv_lf_conditional(p, **E._eiv_inputs(p, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz,
                                                       pivots=_pivot_context().values))
        per_obj, valid = lik.per_object_from_distances(p, mu, sl, sz)
        assert bool(valid)
        np.testing.assert_allclose(np.asarray(per_obj), ref, rtol=0, atol=1e-11)
    # the tau_z term matters (so the equality above tests it)
    if tau_z_setting != 0.0:
        monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", 0.0)
        lab0 = [lab for lab in labels if lab != E.EIV_TAU_Z_PARAM]
        th0 = np.array([dict(zip(labels, theta0))[lab] for lab in lab0])
        f0 = J.EivJaxLikelihood(static, model, distance_mode="numpy_grid").loglike_vector(lab0)
        assert abs(float(f0(th0)) - float(f(theta0))) > 1.0
