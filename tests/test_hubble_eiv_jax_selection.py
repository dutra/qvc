"""JAX/GPU variability-selection term (hubble_eiv_jax) against the numpy reference of hubble_eiv_lf."""

import os
import sys

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from scipy.special import log_ndtr

jax = pytest.importorskip("jax")

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_lf as E  # noqa: E402
from qvc.hubble.hubble_likelihood import log_likelihood  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

N = 300
MODEL = "FlatLambdaCDM"
PROFILE = "centered_lcdm_om01"
A, B, C, W = 1.0, 0.35, -0.05, 0.08  # toy selection P(pass | s, t) = Phi((A s + B t - C) / W)


@pytest.fixture(autouse=True)
def _release_compiled_functions():
    """Free each case's compiled likelihoods; they otherwise pile up across the parametrized cases."""
    yield
    import gc

    gc.collect()
    jax.clear_caches()


@pytest.fixture(scope="module")
def data():
    d = _mock(n=N, seed=11)
    d["z_err"] = np.where(np.random.default_rng(1).random(N) < 0.7, 1e-3, 0.0)
    return d


def _table(path, ids, ns=121, nt=91):
    s_grid = np.linspace(-1.2, 1.2, ns)
    t_grid = np.linspace(-1.6, 1.6, nt)
    S, T = np.meshgrid(s_grid, t_grid, indexing="ij")
    lp = np.broadcast_to(log_ndtr((A * S + B * T - C) / W), (len(ids), ns, nt)).astype(np.float32)
    np.savez(path, object_id=np.asarray(ids).astype(np.int64), s_grid=s_grid, t_grid=t_grid, log_p_pass=lp)
    return path


def _numpy_terms(data, p, sel, lmode):
    cosmo = FlatLambdaCDM(H0=p["H0"], Om0=p["Om0"])
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
    inp = E._eiv_inputs(p, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=_pivot_context().values)
    den = E.eiv_selection_log_prob(p, sel=sel, l_mode=lmode, **inp)
    num = E.eiv_selection_log_num(p, sel=sel, l_mode=lmode, **inp)
    return (mu, sl, sz), den, num


def _points(labels, theta0, n=3, seed=3):
    rng = np.random.default_rng(seed)
    return [theta0] + [theta0 * (1.0 + 1e-2 * rng.standard_normal(theta0.size)) for _ in range(n - 1)]


@pytest.mark.parametrize("extrapolate", [False, True])
@pytest.mark.parametrize("tau_z", [0.0, 0.3])
@pytest.mark.parametrize("lmode", ["moment", "nodes"])
def test_float64_selection_terms_equal_numpy(tmp_path, data, monkeypatch, lmode, tau_z, extrapolate):
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", tau_z)
    sel = E.load_selection_table(_table(tmp_path / "t.npz", data["object_id"]), data["object_id"],
                                 extrapolate=extrapolate)
    _, labels, _ = get_model_params(MODEL, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    base = J.EivJaxLikelihood(static, MODEL)
    liks = {num: J.EivJaxLikelihood(static, MODEL, selection=sel, sel_lmode=lmode, sel_numerator=num, sel_block=128)
            for num in ("true-x", "data")}
    theta0 = _theta(TRUTH, {"H0": 72.0, "Om0": 0.31}, labels)
    for theta in _points(labels, theta0):
        p = {lab: float(v) for lab, v in zip(labels, theta)}
        dist, den, num = _numpy_terms(data, p, sel, lmode)
        assert np.min(den) < -0.5  # the selection matters for this sample
        ll0 = np.asarray(base.per_object_from_distances(p, *dist)[0])
        got_data = np.asarray(liks["data"].per_object_from_distances(p, *dist)[0]) - ll0
        got_true = np.asarray(liks["true-x"].per_object_from_distances(p, *dist)[0]) - ll0
        np.testing.assert_allclose(got_data, -den, rtol=0, atol=1e-10)
        np.testing.assert_allclose(got_true, num - den, rtol=0, atol=1e-10)


@pytest.mark.parametrize("numerator", ["true-x", "data"])
def test_total_equals_numpy_pipeline(tmp_path, data, monkeypatch, numerator):
    """The jit-compiled total (block evaluation, nodes mode) equals the numpy pipeline likelihood with the table."""
    path = _table(tmp_path / "t.npz", data["object_id"])
    monkeypatch.setattr(E, "EIV_SELECTION_TABLE", str(path))
    monkeypatch.setattr(E, "EIV_SELECTION_NUMERATOR", numerator)
    _, labels, _ = get_model_params(MODEL, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    sel = J.selection_from_env(data["object_id"])
    f = J.EivJaxLikelihood(static, MODEL, distance_mode="numpy_grid", selection=sel, sel_lmode="nodes",
                           sel_block=100).loglike_vector(labels)
    common = dict(agn_data=data, pantheon_data=None, _sna_L=None, _sna_Lower=None, _sna_LogdetCov=None,
                  cosmo_model=MODEL, z_pivot_agn=None, agn_pivot_context=_pivot_context(), only_agn=True,
                  eiv_mode="latent-lf", prior_profile=PROFILE, completeness_params=None)
    theta0 = _theta(TRUTH, {"H0": 72.0, "Om0": 0.31}, labels)
    for theta in _points(labels, theta0):
        assert abs(float(f(theta)) - log_likelihood(theta, **common)[0]) < 1e-8


def test_no_table_is_unchanged_and_mixed_precision(tmp_path, data):
    _, labels, _ = get_model_params(MODEL, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    theta = _theta(TRUTH, {"H0": 72.0, "Om0": 0.31}, labels)
    a = float(J.EivJaxLikelihood(static, MODEL).loglike_vector(labels)(theta))
    b = float(J.EivJaxLikelihood(static, MODEL, selection=None).loglike_vector(labels)(theta))
    assert a == b and J.selection_from_env(data["object_id"]) is None or os.environ.get(E.EIV_SELECTION_ENV)
    sel = E.load_selection_table(_table(tmp_path / "t.npz", data["object_id"]), data["object_id"])
    f64 = float(J.EivJaxLikelihood(static, MODEL, selection=sel).loglike_vector(labels)(theta))
    mixed = float(J.EivJaxLikelihood(static, MODEL, selection=sel, precision="mixed").loglike_vector(labels)(theta))
    assert abs(f64 - a) > 1.0 and abs(mixed - f64) < 5e-3
    with pytest.raises(ValueError):
        J.EivJaxLikelihood(static, MODEL, selection=sel, sel_lmode="other")
    with pytest.raises(ValueError):
        J.EivJaxLikelihood(static, MODEL, selection=sel, sel_numerator="other")
