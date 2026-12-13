"""Free distance nodes in the batched latent-lf likelihood (hubble_eiv_jax_gpu, QVC_EIV_DISTANCE_NODES; off by default)."""

import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_jax_gpu as G  # noqa: E402
from qvc.hubble import hubble_eiv_lf as E  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"
CFG = G.distance_nodes_config(z_nodes=(0.44, 0.70, 1.00, 1.50, 2.00, 2.50, 3.16))


@pytest.fixture(scope="module")
def data():
    d = _mock(n=800)
    d["z_err"] = np.where(np.random.default_rng(1).random(800) < 0.7, 1e-3, 0.0)
    return d


def _labels():
    _, labels, _ = get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    return labels


def _node_setup(labels, nodes=None):
    nl = [l for l in labels if l not in ("Om0", "H0")] + CFG["labels"]
    base = {k: TRUTH[k] for k in TRUTH}
    vals = dict(zip(CFG["labels"], np.zeros(len(CFG["labels"])) if nodes is None else nodes))
    theta = np.array([vals[l] if l in vals else base[l] for l in nl], dtype=float)
    return nl, theta


def test_config_and_labels():
    assert CFG["labels"] == ["dmu_z0p44", "dmu_z0p70", "dmu_z1p00", "dmu_z2p00", "dmu_z2p50", "dmu_z3p16"]
    assert CFG["fixed_index"] == 3 and CFG["z_fixed"] == 1.5
    assert all(b == (-1.5, 1.5) for b in CFG["bounds"].values())
    with pytest.raises(ValueError):
        G.distance_nodes_config(z_fixed=1.2)


def test_env_switch(monkeypatch):
    monkeypatch.delenv(G.DISTANCE_NODES_ENV, raising=False)
    assert G.distance_nodes_from_env() is None
    monkeypatch.setenv(G.DISTANCE_NODES_ENV, "1")
    assert G.distance_nodes_from_env()["labels"] == CFG["labels"]
    monkeypatch.setenv(G.DISTANCE_NODES_ENV, "0.5,1.5,3.0")
    monkeypatch.setenv("QVC_EIV_DISTANCE_NODES_PRIOR", "0.8")
    c = G.distance_nodes_from_env()
    assert c["labels"] == ["dmu_z0p50", "dmu_z3p00"] and c["bounds"]["dmu_z0p50"] == (-0.8, 0.8)


def test_interpolation_linear_in_ln1pz():
    z = np.array([0.44, 0.7, 1.0, 1.5, 2.0, 2.5, 3.16, 0.85, 2.2])
    k, f = G.distance_nodes_interp(z, CFG)
    d = np.array([0.3, -0.2, 0.1, 0.0, 0.4, -0.5, 0.25])
    D = (1 - f) * d[k] + f * d[k + 1]
    np.testing.assert_allclose(D[:7], d, atol=1e-12)
    x0, x1 = np.log(1.7), np.log(2.0)
    np.testing.assert_allclose(D[7], d[1] + (np.log(1.85) - x0) / (x1 - x0) * (d[2] - d[1]), atol=1e-12)
    with pytest.raises(ValueError):
        G.distance_nodes_interp(np.array([0.3]), CFG)


def test_zero_nodes_equal_production_at_reference(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    theta_p = np.asarray(_theta(TRUTH, {"H0": 73.6, "Om0": 0.3}, labels), dtype=float)
    nl, theta_n = _node_setup(labels)
    for prec, tol in (("f64", 1e-10), ("mixed", 2e-5)):
        P = G.BatchedLogL(static, "FlatLambdaCDM", labels, precision=prec)
        N = G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, precision=prec, distance_nodes=CFG)
        a = np.asarray(jax.jit(P.per_object)(jax.numpy.asarray(theta_p))[0])
        b = np.asarray(jax.jit(N.per_object)(jax.numpy.asarray(theta_n))[0])
        assert np.max(np.abs(a - b)) < tol, (prec, np.max(np.abs(a - b)))


def test_nodes_shift_mu_exactly(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nodes = np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2])
    nl, theta = _node_setup(labels, nodes)
    N = G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, distance_nodes=CFG)
    mu, sl, smz = N._distance_terms(N._params(jax.numpy.asarray(theta)))
    ref_mu, ref_sl, ref_smz = N.ref.distance_terms({"Om0": 0.3, "H0": 73.6})
    k, f = G.distance_nodes_interp(static["z"], CFG)
    d = np.insert(nodes, 3, 0.0)
    np.testing.assert_allclose(np.asarray(mu), np.asarray(ref_mu) + (1 - f) * d[k] + f * d[k + 1], atol=1e-10)
    np.testing.assert_allclose(np.asarray(sl), np.asarray(ref_sl), atol=1e-14)
    np.testing.assert_allclose(np.asarray(smz), np.asarray(ref_smz), atol=1e-14)


def test_constant_magnitude_shift_absorbed_by_intercept_and_pivot(data):
    """m -> m + delta with m_att fixed (a shift through A): M0 -> M0 + delta, tau0 -> tau0 - tau_lum delta leaves
    every per-object ln p unchanged (psi is evaluated at m_att and does not move)."""
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    delta = 0.137
    sh = dict(static)
    sh["m"] = static["m"] + delta
    th2 = theta.copy()
    th2[nl.index("M0_agn")] += delta
    th2[nl.index(E.EIV_TAU0_PARAM)] -= theta[nl.index(E.EIV_TAU_LUM_PARAM)] * delta
    a = np.asarray(G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, distance_nodes=CFG).per_object(jax.numpy.asarray(theta))[0])
    b = np.asarray(G.BatchedLogL(sh, "FlatLambdaCDM", nl, {"H0": 73.6}, distance_nodes=CFG).per_object(jax.numpy.asarray(th2))[0])
    assert np.max(np.abs(a - b)) < 1e-9


def test_refuses_om0_and_other_models(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    with pytest.raises(ValueError):
        G.BatchedLogL(static, "FlatLambdaCDM", labels + CFG["labels"], {"H0": 73.6}, distance_nodes=CFG)
    nl, _ = _node_setup(labels)
    with pytest.raises(ValueError):
        G.BatchedLogL(static, "FlatwCDM", nl, {"H0": 73.6}, distance_nodes=CFG)


def test_off_path_unchanged(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    theta = np.asarray(_theta(TRUTH, {"H0": 72.0, "Om0": 0.31}, labels), dtype=float)
    ref = float(J.EivJaxLikelihood(static, "FlatLambdaCDM").loglike_vector(labels)(theta))
    out = float(G.BatchedLogL(static, "FlatLambdaCDM", labels, distance_nodes=None).single(jax.numpy.asarray(theta)))
    assert abs(out - ref) < 1e-8


# ---- dust coefficient, magnitude-based timescale population, robust variance (diagnostic switches) ----
def _po(static, labels, theta, **kw):
    L = G.BatchedLogL(static, "FlatLambdaCDM", labels, {"H0": 73.6}, distance_nodes=CFG, **kw)
    return np.asarray(L.per_object(jax.numpy.asarray(theta))[0])


def test_dust_coefficient_limits(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    rng = np.random.default_rng(3)
    A = rng.gamma(2.0, 0.1, static["z"].size)
    Ac = np.full(A.size, A.mean())
    base = _po(static, nl, theta)
    for cfg in (G.dust_coef_config(A), G.dust_coef_config(A, Ac), G.dust_coef_config(A, Ac, (static["z"] > 1.5).astype(int))):
        lab = nl + cfg["labels"]
        one = _po(static, lab, np.concatenate([theta, np.ones(len(cfg["labels"]))]), dust_coef=cfg)
        assert np.max(np.abs(one - base)) < 1e-10  # c = 1: plain fit
        zero = _po(static, lab, np.concatenate([theta, np.zeros(len(cfg["labels"]))]), dust_coef=cfg)
        sh = dict(static); sh["m"] = static["m"] + (A - cfg["A_center"])  # c = 0: dust correction removed (about A_center)
        assert np.max(np.abs(zero - _po(sh, nl, theta))) < 1e-10
    with pytest.raises(ValueError):
        G.dust_coef_config(A, group=np.full(A.size, 1))


def test_tau_matt_equals_standard_when_slope_zero(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels)
    theta[nl.index(E.EIV_TAU_LUM_PARAM)] = 0.0
    a = _po(static, nl, theta)
    b = _po(static, nl, theta, tau_matt=dict(m_p=21.0))
    assert np.max(np.abs(a - b)) < 1e-10
    theta[nl.index(E.EIV_TAU_LUM_PARAM)] = -0.1
    assert np.max(np.abs(_po(static, nl, theta) - _po(static, nl, theta, tau_matt=dict(m_p=21.0)))) > 1e-3


def test_robust_variance(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels)
    q = (np.arange(static["z"].size) % 5 == 0).astype(float)
    lab = nl + ["eiv_rob_u"]
    assert np.max(np.abs(_po(static, lab, np.append(theta, 0.0), robust=dict(q=q, scale=0.5)) - _po(static, nl, theta))) < 1e-12
    u = 0.6
    from scipy.special import erfinv
    lam = 0.5 * np.sqrt(2) * erfinv(u)
    sh = dict(static); sh["m_err2"] = static["m_err2"] + lam ** 2 * q
    np.testing.assert_allclose(_po(static, lab, np.append(theta, u), robust=dict(q=q, scale=0.5)), _po(sh, nl, theta), atol=1e-10)


def _sel_table(n):
    s = np.linspace(-1.5, 1.0, 26)
    t = np.linspace(-2.0, 2.0, 21)
    lp = np.log(0.5 * (1 + np.tanh(3.0 * (s[:, None] + 0.4) + 0.3 * t[None, :])))
    lp = np.broadcast_to(np.clip(lp, -30, 0), (n,) + lp.shape).copy()
    return dict(log_p=lp, s0=s[0], ds=s[1] - s[0], ns=s.size, t0=t[0], dt=t[1] - t[0], nt=t.size, extrapolate=True)


def test_zero_nodes_equal_production_with_selection_term(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    sel = _sel_table(static["z"].size)
    theta_p = np.asarray(_theta(TRUTH, {"H0": 73.6, "Om0": 0.3}, labels), dtype=float)
    nl, theta_n = _node_setup(labels)
    P = G.BatchedLogL(static, "FlatLambdaCDM", labels, selection=sel, sel_gh=7)
    N = G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, selection=sel, sel_gh=7, distance_nodes=CFG)
    a = np.asarray(P.per_object(jax.numpy.asarray(theta_p))[0])
    b = np.asarray(N.per_object(jax.numpy.asarray(theta_n))[0])
    assert np.all(np.isfinite(a)) and np.max(np.abs(a - b)) < 1e-9
    # and the term matters (differs from the run without the table)
    c = np.asarray(G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, distance_nodes=CFG).per_object(jax.numpy.asarray(theta_n))[0])
    assert np.max(np.abs(b - c)) > 1e-3


def test_latent_summary_uses_nodes(data):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nodes = np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2])
    nl, theta = _node_setup(labels, nodes)
    N = G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, distance_nodes=CFG)
    lhat, sd, mu = N.latent_summary(jax.numpy.asarray(theta))
    nl0, theta0 = _node_setup(labels)
    lhat0, sd0, mu0 = N.latent_summary(jax.numpy.asarray(theta0))
    P = G.BatchedLogL(static, "FlatLambdaCDM", labels)
    lp, sp, mp = P.latent_summary(jax.numpy.asarray(_theta(TRUTH, {"H0": 73.6, "Om0": 0.3}, labels), dtype=float))
    np.testing.assert_allclose(np.asarray(lhat0), np.asarray(lp), atol=1e-10)
    np.testing.assert_allclose(np.asarray(mu0), np.asarray(mp), atol=1e-10)
    k, f = G.distance_nodes_interp(static["z"], CFG)
    d = np.insert(nodes, 3, 0.0)
    np.testing.assert_allclose(np.asarray(mu) - np.asarray(mu0), (1 - f) * d[k] + f * d[k + 1], atol=1e-10)
    np.testing.assert_allclose(np.asarray(lhat0) - np.asarray(lhat), (1 - f) * d[k] + f * d[k + 1], atol=1e-10)


def test_shift_of_m_and_psi_coordinate_absorbed(data):
    """m and m_att both + delta with the psi table moved with them (u0 + delta): exact absorption by M0 + delta,
    tau0 - tau_lum delta, also with the selection term on."""
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    sel = _sel_table(static["z"].size)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    delta = 0.23
    sh = dict(static)
    sh["m"], sh["m_att"], sh["u0"] = static["m"] + delta, static["m_att"] + delta, static["u0"] + delta
    t2 = theta.copy()
    t2[nl.index("M0_agn")] += delta
    t2[nl.index(E.EIV_TAU0_PARAM)] -= theta[nl.index(E.EIV_TAU_LUM_PARAM)] * delta
    for kw in ({}, dict(selection=sel, sel_gh=7)):
        a = _po(static, nl, theta, **kw)
        b = _po(sh, nl, t2, **kw)
        assert np.max(np.abs(a - b)) < 1e-8, kw
