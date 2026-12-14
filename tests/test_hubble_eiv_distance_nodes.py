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


# ---- round 2: independent distance bins and per-object modifiers (diagnostic switches) ----
EDGES = (0.44, 0.55, 0.65, 0.75, 0.85, 1.00, 1.25, 1.75, 2.25, 2.75, 3.16)


def test_bins_config_offsets_and_env(data, monkeypatch):
    cb = G.distance_bins_config(EDGES)
    assert cb["fixed_index"] == 6 and len(cb["labels"]) == 9 and cb["labels"][0] == "dmu_bin0p44_0p55"
    z = np.array([0.44, 0.549, 0.55, 1.5, 3.16, 2.9])
    k, f = G.distance_nodes_interp(z, cb)
    assert k.tolist() == [0, 0, 1, 6, 9, 9] and np.all(f == 0)
    monkeypatch.setenv("QVC_EIV_DISTANCE_BINS", ",".join(map(str, EDGES)))
    assert G.distance_nodes_from_env()["labels"] == cb["labels"]
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl = [l for l in labels if l not in ("Om0", "H0")] + cb["labels"]
    vals = np.linspace(-0.3, 0.3, 9)
    theta = np.array([dict(zip(cb["labels"], vals)).get(l, TRUTH.get(l)) for l in nl], dtype=float)
    N = G.BatchedLogL(static, "FlatLambdaCDM", nl, {"H0": 73.6}, distance_nodes=cb)
    mu, _, _ = N._distance_terms(N._params(jax.numpy.asarray(theta)))
    ref_mu, _, _ = N.ref.distance_terms({"Om0": 0.3, "H0": 73.6})
    kk, _ = G.distance_nodes_interp(static["z"], cb)
    np.testing.assert_allclose(np.asarray(mu), np.asarray(ref_mu) + np.insert(vals, 6, 0.0)[kk], atol=1e-10)
    # zero bins = production at the reference
    theta0 = np.array([0.0 if l in cb["labels"] else TRUTH[l] for l in nl])
    theta_p = np.asarray(_theta(TRUTH, {"H0": 73.6, "Om0": 0.3}, labels), dtype=float)
    a = np.asarray(G.BatchedLogL(static, "FlatLambdaCDM", labels).per_object(jax.numpy.asarray(theta_p))[0])
    b = np.asarray(N.per_object(jax.numpy.asarray(theta0))[0])
    assert np.max(np.abs(a - b)) < 1e-10


def _mods_case(static, **kw):
    n = static["z"].size
    rng = np.random.default_rng(5)
    u = rng.normal(0, 1, n)
    g = (np.arange(n) % 3 == 0).astype(float)
    return G.obj_mods_config(n, group=g, u_alpha=u if kw.get("a") else None, u_beta=u if kw.get("b") else None,
                             u_eta=u if kw.get("h") else None, x_m0=u if kw.get("d") else None, s_quad=kw.get("s", False),
                             group_alpha=kw.get("ga", False), group_intercept=kw.get("gi", False),
                             u_em=u if kw.get("r") else None, u_cov=u if kw.get("k") else None,
                             u_sbar=u if kw.get("p") else None), u, g


@pytest.mark.parametrize("kw", [dict(ga=True), dict(gi=True), dict(ga=True, gi=True), dict(a=True), dict(b=True), dict(h=True),
                                dict(s=True), dict(d=True), dict(r=True), dict(k=True), dict(p=True)])
def test_obj_mods_zero_coefficients_equal_plain(data, kw):
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    cfg, u, g = _mods_case(static, **kw)
    zero = {"alpha_agn_g1": theta[nl.index("alpha_agn")], "eiv_dM0_g1": 0.0}
    ext = np.array([zero.get(l, 0.5) for l in cfg["labels"]])
    a = _po(static, nl, theta)
    b = _po(static, nl + cfg["labels"], np.concatenate([theta, ext]), obj_mods=cfg)
    assert np.max(np.abs(a - b)) < 1e-10
    # a nonzero coefficient changes the likelihood
    ext2 = np.array([{"alpha_agn_g1": theta[nl.index("alpha_agn")] + 1.0, "eiv_dM0_g1": 0.2}.get(l, 0.8) for l in cfg["labels"]])
    c = _po(static, nl + cfg["labels"], np.concatenate([theta, ext2]), obj_mods=cfg)
    assert np.max(np.abs(a - c)) > 1e-4


def test_obj_mods_exact_limits(data):
    """Group alpha for every object = plain fit at that alpha; delta x with constant x = M0 shift; beta + b u with constant u."""
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    n = static["z"].size
    cfg = G.obj_mods_config(n, group=np.ones(n), group_alpha=True, group_intercept=True)
    th2 = theta.copy(); th2[nl.index("alpha_agn")] = 12.5; th2[nl.index("M0_agn")] += 0.3
    b = _po(static, nl + cfg["labels"], np.concatenate([theta, [12.5, 0.3]]), obj_mods=cfg)
    np.testing.assert_allclose(b, _po(static, nl, th2), atol=1e-10)
    q = 0.7
    val = float(G.gauss_from_quantile(q, 0.3))
    cfg = G.obj_mods_config(n, x_m0=np.ones(n))
    th3 = theta.copy(); th3[nl.index("M0_agn")] += val
    np.testing.assert_allclose(_po(static, nl + cfg["labels"], np.append(theta, q), obj_mods=cfg), _po(static, nl, th3), atol=1e-10)
    cfg = G.obj_mods_config(n, u_beta=np.ones(n))
    th4 = theta.copy(); th4[nl.index("beta_agn")] += float(G.gauss_from_quantile(q, 1.0))
    np.testing.assert_allclose(_po(static, nl + cfg["labels"], np.append(theta, q), obj_mods=cfg), _po(static, nl, th4), atol=1e-10)
    assert abs(float(G.gauss_from_quantile(0.5, 0.2))) < 1e-15
    with pytest.raises(ValueError):
        G.obj_mods_config(n)


def test_obj_mods_noise_limits(data):
    """Constant predictor: e_m scaled = static with scaled m_err2; covariance scaled = static with scaled var_s, var_t, cov_st;
    phi u in the mean of s = M0 shift of -alpha phi."""
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    n = static["z"].size
    q = 0.8
    r = float(G.gauss_from_quantile(q, 0.3))
    cfg = G.obj_mods_config(n, u_em=np.ones(n))
    st = dict(static); st["m_err2"] = static["m_err2"] * np.exp(2 * r)
    np.testing.assert_allclose(_po(static, nl + cfg["labels"], np.append(theta, q), obj_mods=cfg), _po(st, nl, theta), atol=1e-10)
    cfg = G.obj_mods_config(n, u_cov=np.ones(n))
    st = dict(static)
    for k in ("var_s", "var_t", "cov_st"):
        st[k] = static[k] * np.exp(2 * r)
    np.testing.assert_allclose(_po(static, nl + cfg["labels"], np.append(theta, q), obj_mods=cfg), _po(st, nl, theta), atol=1e-10)
    phi = float(G.gauss_from_quantile(q, 0.1))
    cfg = G.obj_mods_config(n, u_sbar=np.ones(n))
    th = theta.copy(); th[nl.index("M0_agn")] -= theta[nl.index("alpha_agn")] * phi
    np.testing.assert_allclose(_po(static, nl + cfg["labels"], np.append(theta, q), obj_mods=cfg), _po(static, nl, th), atol=1e-10)


def test_response_identity_equals_plain(data):
    """a = 0, B = I, K = I: the response switch reproduces the plain fit to 1e-10 (float64), also with group alpha and dust."""
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    n = static["z"].size
    r = G.response_config(n, x0=(-0.7, 2.3))
    assert np.max(np.abs(_po(static, nl, theta) - _po(static, nl, theta, response=r))) < 1e-10
    cfg, u, g = _mods_case(static, ga=True, gi=True)
    ext = np.array([{"alpha_agn_g1": theta[nl.index("alpha_agn")] + 1.5, "eiv_dM0_g1": 0.1}[l] for l in cfg["labels"]])
    a = _po(static, nl + cfg["labels"], np.concatenate([theta, ext]), obj_mods=cfg)
    b = _po(static, nl + cfg["labels"], np.concatenate([theta, ext]), obj_mods=cfg, response=r)
    assert np.max(np.abs(a - b)) < 1e-10


def test_response_exact_limits(data):
    """Constant offsets = shifted s_obs, t_obs; constant K = scaled measurement covariance; nonzero response changes ln p."""
    labels = _labels()
    static = J.eiv_static_inputs(data, _pivot_context().values)
    nl, theta = _node_setup(labels, np.array([0.2, 0.1, 0.05, -0.05, -0.1, -0.2]))
    n = static["z"].size
    st = dict(static); st["s_obs"] = static["s_obs"] - 0.07; st["t_obs"] = static["t_obs"] + 0.12
    np.testing.assert_allclose(_po(static, nl, theta, response=G.response_config(n, a_s=0.07, a_t=-0.12)), _po(st, nl, theta),
                               atol=1e-10)
    st = dict(static); st["var_s"] = static["var_s"] * 1.3 ** 2; st["var_t"] = static["var_t"] * 0.8 ** 2
    st["cov_st"] = static["cov_st"] * 1.3 * 0.8
    np.testing.assert_allclose(_po(static, nl, theta, response=G.response_config(n, k_s=1.3, k_t=0.8)), _po(st, nl, theta),
                               atol=1e-10)
    rng = np.random.default_rng(3)
    r = G.response_config(n, B_ss=0.8 + 0.1 * rng.normal(size=n), B_st=0.1, B_ts=-0.05, B_tt=0.9, x0=(-0.7, 2.3))
    assert np.max(np.abs(_po(static, nl, theta) - _po(static, nl, theta, response=r))) > 1e-4
    with pytest.raises(ValueError):
        G.response_config(n, k_s=0.0)


def test_response_moments_match_direct_integration():
    """Off-diagonal example: N2(x_obs; m_x, S) from response_moments equals the direct 2-D integral
    int N2(x; xbar, P) N2(x_obs; x0 + a + B (x - x0), K C K^T) dx (tensor Gauss-Hermite, 80 x 80, in the eigenbasis of P)."""
    xbar = np.array([-0.55, 2.6]); P = np.array([[0.06, -0.025], [-0.025, 0.09]])
    C = np.array([[0.02, 0.008], [0.008, 0.05]]); x0 = (-0.7, 2.3)
    r = dict(x0=x0, a_s=np.array([0.04]), a_t=np.array([-0.1]), B_ss=np.array([0.82]), B_st=np.array([0.15]),
             B_ts=np.array([-0.2]), B_tt=np.array([1.1]), k_s=np.array([1.2]), k_t=np.array([0.9]))
    xobs = np.array([-0.4, 2.45])
    ms, mt, Sss, Stt, Sst = G.response_moments(np.array([xbar[0]]), np.array([xbar[1]]), np.array([P[0, 0]]), np.array([P[1, 1]]),
                                               np.array([P[0, 1]]), np.array([C[0, 0]]), np.array([C[1, 1]]), np.array([C[0, 1]]), r)
    S = np.array([[Sss[0], Sst[0]], [Sst[0], Stt[0]]]); m = np.array([ms[0], mt[0]])

    def n2(x, mu, cov):
        d = x - mu; ic = np.linalg.inv(cov)
        return np.exp(-0.5 * np.einsum("...i,ij,...j", d, ic, d)) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
    closed = n2(xobs, m, S)
    gx, gw = np.polynomial.hermite_e.hermegauss(80); gw = gw / gw.sum()
    ev, V = np.linalg.eigh(P)
    Z = np.stack(np.meshgrid(gx, gx, indexing="ij"), -1).reshape(-1, 2)
    X = xbar + (Z * np.sqrt(ev)) @ V.T
    W = np.outer(gw, gw).ravel()
    Bm = np.array([[0.82, 0.15], [-0.2, 1.1]]); K = np.diag([1.2, 0.9])
    mean_obs = np.array(x0) + np.array([0.04, -0.1]) + (X - np.array(x0)) @ Bm.T
    direct = np.sum(W * n2(xobs, mean_obs, K @ C @ K.T))
    assert abs(np.log(closed) - np.log(direct)) < 1e-10
