"""JAX port of the latent-lf EIV likelihood against the numpy likelihood and astropy."""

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
from qvc.hubble.hubble_likelihood import log_likelihood, sigma_lens_from_dc, sigma_mu_from_z_err  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"
MODELS = (
    ("FlatLambdaCDM", {}),
    ("FlatwCDM", {"w0": -1.3}),
    ("Flatw0waCDM", {"w0": -0.9, "wa": -0.4}),
)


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
def test_loglike_matches_numpy(data, model, extra):
    _, labels, _ = get_model_params(model, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = _theta(TRUTH, {"H0": 72.0, "Om0": 0.31, **extra}, labels)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    ll_np = _numpy_ll(data, model, theta)
    # same distance recipe as numpy: agreement to rounding
    ll_grid = float(J.EivJaxLikelihood(static, model, distance_mode="numpy_grid").loglike_vector(labels)(theta))
    assert abs(ll_np - ll_grid) < 1e-7
    # accurate distances: equal to the numpy conditional evaluated with astropy distances
    lik = J.EivJaxLikelihood(static, model)
    ll_exact = float(lik.loglike_vector(labels)(theta))
    assert abs(ll_np - ll_exact) < 1e-3
    p = dict(zip(labels, theta))
    cosmo = {"FlatLambdaCDM": FlatLambdaCDM, "FlatwCDM": FlatwCDM, "Flatw0waCDM": Flatw0waCDM}[model](
        H0=72.0, Om0=0.31, **extra)
    mu = cosmo.distmod(data["z"]).value
    sl = sigma_lens_from_dc(data["z"], cosmo)
    sz = sigma_mu_from_z_err(data["z"], data["z_err"], cosmo)
    ref = np.sum(E.eiv_lf_conditional(p, **E._eiv_inputs(p, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz,
                                                         pivots=_pivot_context().values)))
    assert abs(ref - ll_exact) < 1e-7


def test_switches_tau_z_fixed_err_scale_fixed_and_free(data, monkeypatch):
    static = J.eiv_static_inputs(data, _pivot_context().values)
    # free error scale
    _, labels, _ = get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE,
                                    eiv_free_error_scale=True)
    theta = _theta(dict(TRUTH, **{E.EIV_LOG_ERR_SCALE_PARAM: np.log(1.3)}), {"H0": 70.0, "Om0": 0.3}, labels)
    ll_np = _numpy_ll(data, "FlatLambdaCDM", theta, eiv_free_error_scale=True)
    ll_j = float(J.EivJaxLikelihood(static, "FlatLambdaCDM", distance_mode="numpy_grid").loglike_vector(labels)(theta))
    assert abs(ll_np - ll_j) < 1e-7
    # fixed error scale and fixed tau_z (module switches, as set from the environment at import)
    monkeypatch.setattr(E, "EIV_ERR_SCALE_FIXED", 1.3)
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", -0.25)
    _, labels, _ = get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    assert E.EIV_TAU_Z_PARAM not in labels
    theta = _theta({k: v for k, v in TRUTH.items() if k != E.EIV_TAU_Z_PARAM}, {"H0": 70.0, "Om0": 0.3}, labels)
    ll_np = _numpy_ll(data, "FlatLambdaCDM", theta)
    lik = J.EivJaxLikelihood(static, "FlatLambdaCDM", distance_mode="numpy_grid")
    assert lik.tau_z_fixed == -0.25 and lik.err_scale_fixed == 1.3
    assert abs(ll_np - float(lik.loglike_vector(labels)(theta))) < 1e-7


def test_early_de_guard_and_alpha_guard(data):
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


def test_gradients_finite_at_prior_edges(data):
    static = J.eiv_static_inputs(data, _pivot_context().values)
    pri, labels, _ = get_model_params("Flatw0waCDM", only_agn=True, eiv_mode="latent-lf",
                                      prior_profile="centered_lcdm_om01_desi_wa")
    lik = J.EivJaxLikelihood(static, "Flatw0waCDM")
    grad = jax.jit(jax.grad(lambda t: lik.loglike({lab: t[i] for i, lab in enumerate(labels)})))
    eps = 1e-9
    corners = [
        {"w0": -3 + eps, "wa": -3 + eps, "Om0": eps},
        {"w0": -3 + eps, "wa": 2 - eps, "Om0": 1 - eps},
        {"w0": 1 - eps, "wa": -3 + eps, "Om0": 0.3},
        {"w0": -1.0, "wa": 0.0, "Om0": eps, "log_f": pri["log_f"][0] + eps},
    ]
    for c in corners:
        p = dict(TRUTH, H0=70.0, Om0=0.3)
        p.update(c)
        g = np.asarray(grad(np.array([p[lab] for lab in labels])))
        assert np.all(np.isfinite(g)), c
