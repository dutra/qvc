"""Variability-selection completeness term of the latent-lf likelihood (QVC_EIV_SELECTION_TABLE, off by default)."""

import os
import sys

import numpy as np
import pytest
from scipy.special import log_ndtr

jax = pytest.importorskip("jax")

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_jax_gpu as G  # noqa: E402
from qvc.hubble import hubble_eiv_lf as E  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"
MODEL = "FlatLambdaCDM"
N = 600
A, B, C, W = 1.0, 0.35, -0.05, 0.08  # P(pass | s, t) = Phi((A s + B t - C) / W)


@pytest.fixture(scope="module")
def data():
    d = _mock(n=N, seed=11)
    d["z_err"] = np.where(np.random.default_rng(1).random(N) < 0.7, 1e-3, 0.0)
    return d


@pytest.fixture(scope="module")
def setup(data):
    _, labels, _ = get_model_params(MODEL, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = np.asarray(_theta(TRUTH, {"H0": 72.0, "Om0": 0.31}, labels), dtype=float)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    return labels, theta, static


def _table(path, ids, *, const=None, shuffle=True, ns=241, nt=181):
    s_grid = np.linspace(-1.2, 1.2, ns)
    t_grid = np.linspace(-1.6, 1.6, nt)
    S, T = np.meshgrid(s_grid, t_grid, indexing="ij")
    if const is None:
        lp = log_ndtr((A * S + B * T - C) / W)
    else:
        lp = np.full(S.shape, const)
    lp = np.broadcast_to(lp, (len(ids),) + lp.shape).astype(np.float32)
    ids = np.asarray(ids)
    order = np.random.default_rng(5).permutation(len(ids)) if shuffle else np.arange(len(ids))
    np.savez(path, object_id=ids[order].astype(np.int64), s_grid=s_grid, t_grid=t_grid, log_p_pass=lp[order])
    return path


def _inputs(data, theta, labels):
    from astropy.cosmology import FlatLambdaCDM

    p = dict(zip(labels, theta))
    cosmo = FlatLambdaCDM(H0=p["H0"], Om0=p["Om0"])
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
    return p, E._eiv_inputs(p, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=_pivot_context().values)


def _analytic(p, inp, lmode):
    """Closed form of ln P(sel | m, z) for the probit selection."""
    a = np.array([A, B])
    c_ss, c_tt, c_st = E.eiv_intrinsic_x_cov(p)
    g, lnw = E._gh_nodes(E.EIV_DEFAULT_NODES)
    offs = np.sqrt(inp["v_mag"])[:, None] * g[None, :]
    lnprior = lnw[None, :] + E._interp_rows(inp["lnpsi_table"], inp["u0"], inp["du"], inp["m_att"][:, None] + offs,
                                             rows=inp["lnpsi_rows"])
    q = np.exp(lnprior - E._logsumexp_rows(lnprior)[:, None])
    L = inp["dm_obs"][:, None] + offs
    tz = E._eiv_tau_z_value(p)
    tbar = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT) + (tz * inp["zeta"])[:, None]
    sbar = (L - p["M0_agn"] - p["beta_agn"] * tbar) / p["alpha_agn"]
    var0 = A * A * c_ss + B * B * c_tt + 2 * A * B * c_st
    if lmode == "nodes":
        return np.log(np.sum(q * np.exp(log_ndtr((A * sbar + B * tbar - C) / np.sqrt(W * W + var0))), axis=1))
    el = np.sum(q * L, axis=1)
    vl = np.sum(q * (L - el[:, None]) ** 2, axis=1)
    tm = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (el - E.EIV_TAU_LUM_PIVOT) + tz * inp["zeta"]
    sm = (el - p["M0_agn"] - p["beta_agn"] * tm) / p["alpha_agn"]
    gs = (1 - p["beta_agn"] * p[E.EIV_TAU_LUM_PARAM]) / p["alpha_agn"]
    gt = p[E.EIV_TAU_LUM_PARAM]
    var = var0 + vl * (A * gs + B * gt) ** 2
    return log_ndtr((A * sm + B * tm - C) / np.sqrt(W * W + var))



def _sel_term(p, sel, inp, *, n_gh, l_mode, quad=None):
    """Per-object selection factor of the numpy pipeline, ln numerator - ln P(sel | m, z), for the configured numerator
    (default: selection on the true (s, t))."""
    out = -E.eiv_selection_log_prob(p, sel=sel, n_gh=n_gh, l_mode=l_mode, quad=quad, **inp)
    if E.EIV_SELECTION_NUMERATOR == "true-x":
        out = out + E.eiv_selection_log_num(p, sel=sel, n_gh=n_gh, l_mode=l_mode, quad=quad, **inp)
    return out

def test_switch_off_is_default_and_unchanged(setup):
    labels, theta, static = setup
    assert E.EIV_SELECTION_TABLE is None or os.environ.get(E.EIV_SELECTION_ENV)
    assert G.selection_from_env(np.arange(5)) is None
    for prec in G.PRECISIONS:
        L0 = G.BatchedLogL(static, MODEL, labels, precision=prec)
        L1 = G.BatchedLogL(static, MODEL, labels, precision=prec, selection=None)
        a = np.asarray(jax.jit(L0.per_object)(theta)[0])
        b = np.asarray(jax.jit(L1.per_object)(theta)[0])
        assert np.array_equal(a, b)


def test_constant_one_table_is_identity(tmp_path, data, setup):
    labels, theta, static = setup
    sel = E.load_selection_table(_table(tmp_path / "one.npz", data["object_id"], const=0.0), data["object_id"])
    for prec, tol in (("f64", 1e-12), ("mixed", 1e-4), ("f32", 1e-3)):
        L0 = G.BatchedLogL(static, MODEL, labels, precision=prec)
        for lm in ("moment", "nodes"):
            L1 = G.BatchedLogL(static, MODEL, labels, precision=prec, selection=sel, sel_lmode=lm)
            assert abs(float(L1.single(theta)) - float(L0.single(theta))) < tol


@pytest.mark.parametrize("lmode", ["nodes", "moment"])
def test_probit_closed_form(tmp_path, data, setup, lmode):
    labels, theta, _ = setup
    sel = E.load_selection_table(_table(tmp_path / "probit.npz", data["object_id"]), data["object_id"])
    p, inp = _inputs(data, theta, labels)
    want = _analytic(p, inp, lmode)
    assert np.all(want < -1e-3) and np.min(want) < -1.0  # the selection matters for this sample
    for n_gh, tol in ((5, 2e-2), (11, 1.5e-3)):  # sharp selection (W < sd of a.x): converges by about 11 nodes
        got = E.eiv_selection_log_prob(p, sel=sel, n_gh=n_gh, l_mode=lmode, **inp)
        # tolerance in P (probability) units, plus the bilinear-interpolation error of ln Phi on the grid
        assert np.max(np.abs(np.exp(got) - np.exp(want))) < tol, (n_gh, np.max(np.abs(np.exp(got) - np.exp(want))))


def test_moment_close_to_nodes(tmp_path, data, setup):
    labels, theta, _ = setup
    sel = E.load_selection_table(_table(tmp_path / "probit.npz", data["object_id"]), data["object_id"])
    p, inp = _inputs(data, theta, labels)
    a = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="nodes", **inp)
    b = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="moment", **inp)
    assert np.max(np.abs(np.exp(a) - np.exp(b))) < 2e-3


def test_jax_matches_numpy_40_points(tmp_path, data, setup):
    labels, theta, static = setup
    path = _table(tmp_path / "probit.npz", data["object_id"])
    sel = E.load_selection_table(path, data["object_id"])
    assert np.array_equal(sel["object_id"], np.asarray(data["object_id"]).astype(str))
    rng = np.random.default_rng(2)
    pts = theta[None, :] * (1.0 + 0.02 * rng.standard_normal((40, theta.size)))
    for lm in ("nodes", "moment"):
        Lj = G.BatchedLogL(static, MODEL, labels, precision="f64", selection=sel, sel_lmode=lm, sel_gh=7)
        L0 = G.BatchedLogL(static, MODEL, labels, precision="f64")
        fj = jax.jit(Lj.per_object)
        f0 = jax.jit(L0.per_object)
        Lm = G.BatchedLogL(static, MODEL, labels, precision="mixed", selection=sel, sel_lmode=lm, sel_gh=7)
        fm = jax.jit(Lm.single)
        # Reuse the compiled float64 reference across all 40 parameter vectors.
        full = jax.jit(Lj.single)
        for x in pts:
            p, inp = _inputs(data, x, labels)
            want = _sel_term(p, sel, inp, n_gh=7, l_mode=lm)
            got = np.asarray(fj(x)[0]) - np.asarray(f0(x)[0])
            # distance recipes differ (grid vs exact) at the 1e-7 mag level; the numerator (through the latent-L
            # posterior weights) carries that difference at up to a few 1e-6
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
            assert abs(float(fm(x)) - float(full(x))) < 5e-3


def test_numpy_pipeline_switch(tmp_path, data, setup, monkeypatch):
    labels, theta, _ = setup
    path = _table(tmp_path / "probit.npz", data["object_id"])
    p, inp = _inputs(data, theta, labels)
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=p["H0"], Om0=p["Om0"])
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
    kw = dict(mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=_pivot_context().values)
    off, _ = E.eiv_lf_agn_loglike(p, data, **kw)
    monkeypatch.setattr(E, "EIV_SELECTION_TABLE", str(path))
    on, _ = E.eiv_lf_agn_loglike(p, data, **kw)
    sel = E.load_selection_table(path, data["object_id"])
    want = off + np.sum(_sel_term(p, sel, inp, n_gh=E.EIV_SELECTION_GH, l_mode="nodes"))
    assert abs(on - want) < 1e-9 and on != off


def test_table_validation(tmp_path, data):
    path = _table(tmp_path / "t.npz", data["object_id"])
    with pytest.raises(KeyError):
        E.load_selection_table(path, np.append(np.asarray(data["object_id"]), "999999"))
    f = dict(np.load(path))
    f["log_p_pass"] = f["log_p_pass"].copy()
    f["log_p_pass"][0, 0, 0] = -np.inf
    f["log_p_pass"][1, 0, 0] = np.nan
    np.savez(tmp_path / "bad.npz", **f)
    sel = E.load_selection_table(tmp_path / "bad.npz", f["object_id"][:3])
    assert np.all(np.isfinite(sel["log_p"])) and sel["log_p"].min() >= E.EIV_SELECTION_LOGP_FLOOR


def test_extrapolation_beyond_grid(tmp_path, data, setup):
    labels, theta, static = setup
    path = _table(tmp_path / "probit.npz", data["object_id"], ns=25, nt=21)
    clip = E.load_selection_table(path, data["object_id"], floor=-1e30, extrapolate=False)
    ext = E.load_selection_table(path, data["object_id"], floor=-1e30, extrapolate=True)
    s = np.full((N, 1), -2.0); t = np.zeros((N, 1))  # below the s grid (starts at -1.2)
    a = E.selection_interp(clip, s, t); b = E.selection_interp(ext, s, t)
    edge = E.selection_interp(clip, np.full((N, 1), -1.2), t)
    assert np.allclose(a, edge) and np.all(b < a - 1.0)
    assert np.all(E.selection_interp(ext, np.full((N, 1), 5.0), t) <= 0.0)
    p, inp = _inputs(data, theta, labels)
    for lm in ("nodes", "moment"):
        Lj = G.BatchedLogL(static, MODEL, labels, precision="f64", selection=ext, sel_lmode=lm, sel_gh=7)
        L0 = G.BatchedLogL(static, MODEL, labels, precision="f64")
        x = theta.copy(); x[labels.index(E.EIV_TAU0_PARAM)] = -1.9  # population pushed off the grid
        p, inp = _inputs(data, x, labels)
        want = _sel_term(p, ext, inp, n_gh=7, l_mode=lm)
        got = np.asarray(Lj.per_object(x)[0]) - np.asarray(L0.per_object(x)[0])
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=2e-6)  # ln P down to -70 here


def test_tail_adaptive_vs_plain(tmp_path, data, setup):
    """Population mean deep in the low-P tail: adaptive quadrature matches the closed form, plain GH does not."""
    labels, theta, static = setup
    sel = E.load_selection_table(_table(tmp_path / "w.npz", data["object_id"], ns=241, nt=181), data["object_id"],
                                 floor=-1e30, extrapolate=True)
    x = theta.copy()
    x[labels.index(E.EIV_TAU0_PARAM)] = -0.9
    x[labels.index("M0_agn")] += 6.0
    x[labels.index(E.EIV_LOG_ETA_PARAM)] = np.log(0.3)
    x[labels.index(E.EIV_LOG_TAU_STD_PARAM)] = np.log(0.5)
    p, inp = _inputs(data, x, labels)
    want = _analytic(p, inp, "nodes")
    assert np.median(want) < -6.0
    ad = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="nodes", quad="adaptive", **inp)
    pl = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="nodes", quad="plain", **inp)
    assert np.max(np.abs(ad - want)) < 0.01 and np.max(np.abs(pl - want)) > 0.2
    want = _sel_term(p, sel, inp, n_gh=9, l_mode="nodes", quad="adaptive")
    for prec, tol in (("f64", 1e-6), ("mixed", 2e-3)):
        Lj = G.BatchedLogL(static, MODEL, labels, precision=prec, selection=sel, sel_lmode="nodes", sel_gh=9)
        L0 = G.BatchedLogL(static, MODEL, labels, precision=prec)
        got = np.asarray(Lj.per_object(x)[0], float) - np.asarray(L0.per_object(x)[0], float)
        np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
