"""Variability-selection completeness term of the latent-lf likelihood (QVC_EIV_SELECTION_TABLE, off by default)."""

import os
import sys

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from scipy.special import log_ndtr

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context  # noqa: E402

from qvc.hubble import hubble_eiv_lf as E  # noqa: E402

N = 300
A, B, C, W = 1.0, 0.35, -0.05, 0.08  # toy selection P(pass | s, t) = Phi((A s + B t - C) / W)
PARAMS = dict(TRUTH, H0=72.0, Om0=0.31)


@pytest.fixture(scope="module")
def data():
    d = _mock(n=N, seed=11)
    d["z_err"] = np.where(np.random.default_rng(1).random(N) < 0.7, 1e-3, 0.0)
    return d


def _table(path, ids, *, const=None, shuffle=True, ns=161, nt=121):
    """Toy table in the format the likelihood reads: object_id, s_grid, t_grid, log_p_pass (N, ns, nt)."""
    s_grid = np.linspace(-1.2, 1.2, ns)
    t_grid = np.linspace(-1.6, 1.6, nt)
    S, T = np.meshgrid(s_grid, t_grid, indexing="ij")
    lp = log_ndtr((A * S + B * T - C) / W) if const is None else np.full(S.shape, const)
    lp = np.broadcast_to(lp, (len(ids),) + lp.shape).astype(np.float32)
    ids = np.asarray(ids)
    order = np.random.default_rng(5).permutation(len(ids)) if shuffle else np.arange(len(ids))
    np.savez(path, object_id=ids[order].astype(np.int64), s_grid=s_grid, t_grid=t_grid, log_p_pass=lp[order])
    return path


def _kw(data, p):
    cosmo = FlatLambdaCDM(H0=p["H0"], Om0=p["Om0"])
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
    return dict(mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=_pivot_context().values)


def _inputs(data, p):
    return E._eiv_inputs(p, data, **_kw(data, p))


def _nodes(p, inp):
    g, lnw = E._gh_nodes(E.EIV_DEFAULT_NODES)
    offs = np.sqrt(inp["v_mag"])[:, None] * g[None, :]
    lnprior = lnw[None, :] + E._interp_rows(inp["lnpsi_table"], inp["u0"], inp["du"], inp["m_att"][:, None] + offs,
                                             rows=inp["lnpsi_rows"])
    L = inp["dm_obs"][:, None] + offs
    tz = E.eiv_tau_z_value(p) * inp["zeta"]
    tbar = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT) + tz[:, None]
    sbar = (L - p["M0_agn"] - p["beta_agn"] * tbar) / p["alpha_agn"]
    return lnprior, L, sbar, tbar


def _analytic_den(p, inp, lmode):
    """Closed form of ln P(sel | m, z) for the probit selection."""
    c_ss, c_tt, c_st = E.eiv_intrinsic_x_cov(p)
    lnprior, L, sbar, tbar = _nodes(p, inp)
    q = np.exp(lnprior - E._logsumexp_rows(lnprior)[:, None])
    var0 = A * A * c_ss + B * B * c_tt + 2 * A * B * c_st
    if lmode == "nodes":
        return np.log(np.sum(q * np.exp(log_ndtr((A * sbar + B * tbar - C) / np.sqrt(W * W + var0))), axis=1))
    el = np.sum(q * L, axis=1)
    vl = np.sum(q * (L - el[:, None]) ** 2, axis=1)
    tm = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (el - E.EIV_TAU_LUM_PIVOT) + E.eiv_tau_z_value(p) * inp["zeta"]
    sm = (el - p["M0_agn"] - p["beta_agn"] * tm) / p["alpha_agn"]
    gs = (1 - p["beta_agn"] * p[E.EIV_TAU_LUM_PARAM]) / p["alpha_agn"]
    gt = p[E.EIV_TAU_LUM_PARAM]
    return log_ndtr((A * sm + B * tm - C) / np.sqrt(W * W + var0 + vl * (A * gs + B * gt) ** 2))


def _analytic_num(p, inp):
    """Closed form of ln E[P(pass | x) | x_obs, m, z] (true-x numerator, nodes mode) for the probit selection."""
    sig = E.eiv_intrinsic_x_cov(p)
    cm = (inp["var_s"], inp["var_t"], inp["cov_st"])  # k = 1
    lnprior, L, sbar, tbar = _nodes(p, inp)
    t_ss, t_tt, t_st = sig[0] + cm[0], sig[1] + cm[1], sig[2] + cm[2]
    det = t_ss * t_tt - t_st * t_st
    rs, rt = inp["s_obs"][:, None] - sbar, inp["t_obs"][:, None] - tbar
    lnx = -0.5 * (t_tt[:, None] * rs * rs - 2 * t_st[:, None] * rs * rt + t_ss[:, None] * rt * rt) / det[:, None]
    a = lnprior + lnx - 0.5 * np.log(det)[:, None]
    q = np.exp(a - E._logsumexp_rows(a)[:, None])
    # posterior of the true x given x_obs and L: N(mu(L), S), by explicit 2 x 2 matrix algebra
    out = np.empty(len(q))
    for i in range(len(q)):
        Sig = np.array([[sig[0], sig[2]], [sig[2], sig[1]]])
        Ci = np.array([[cm[0][i], cm[2][i]], [cm[2][i], cm[1][i]]])
        Sp = np.linalg.inv(np.linalg.inv(Sig) + np.linalg.inv(Ci))
        xb = np.vstack([sbar[i], tbar[i]])
        mu = Sp @ (np.linalg.inv(Sig) @ xb + (np.linalg.inv(Ci) @ np.array([inp["s_obs"][i], inp["t_obs"][i]]))[:, None])
        av = np.array([A, B])
        z = (av @ mu - C) / np.sqrt(W * W + av @ Sp @ av)
        out[i] = np.log(np.sum(q[i] * np.exp(log_ndtr(z))))
    return out


def test_switch_off_is_default_and_unchanged(data):
    if not os.environ.get(E.EIV_SELECTION_ENV):
        assert E.EIV_SELECTION_TABLE is None
    assert E._selection_for(data) is None or os.environ.get(E.EIV_SELECTION_ENV)
    p = PARAMS
    inp = _inputs(data, p)
    want = float(np.sum(E.eiv_lf_conditional(p, **inp)))
    got, blob = E.eiv_lf_agn_loglike(p, data, **_kw(data, p))
    assert got == want and blob.shape == (3, N)


@pytest.mark.parametrize("numerator", ["true-x", "data"])
def test_constant_one_table_is_identity(tmp_path, data, monkeypatch, numerator):
    p = PARAMS
    off, _ = E.eiv_lf_agn_loglike(p, data, **_kw(data, p))
    monkeypatch.setattr(E, "EIV_SELECTION_TABLE", str(_table(tmp_path / "one.npz", data["object_id"], const=0.0)))
    monkeypatch.setattr(E, "EIV_SELECTION_NUMERATOR", numerator)
    on, _ = E.eiv_lf_agn_loglike(p, data, **_kw(data, p))
    assert abs(on - off) < 1e-9


@pytest.mark.parametrize("tau_z", [0.0, 0.4])
@pytest.mark.parametrize("lmode", ["nodes", "moment"])
def test_probit_closed_form_denominator(tmp_path, data, lmode, tau_z, monkeypatch):
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", tau_z)
    sel = E.load_selection_table(_table(tmp_path / "probit.npz", data["object_id"]), data["object_id"])
    p = PARAMS
    inp = _inputs(data, p)
    want = _analytic_den(p, inp, lmode)
    assert np.all(want < -1e-3) and np.min(want) < -1.0  # the selection matters for this sample
    for n_gh, tol in ((5, 2e-2), (11, 2e-3)):
        got = E.eiv_selection_log_prob(p, sel=sel, n_gh=n_gh, l_mode=lmode, **inp)
        # tolerance in probability units, includes the bilinear-interpolation error of ln Phi on the grid
        assert np.max(np.abs(np.exp(got) - np.exp(want))) < tol, (n_gh, np.max(np.abs(np.exp(got) - np.exp(want))))


@pytest.mark.parametrize("tau_z", [0.0, 0.4])
def test_probit_closed_form_numerator(tmp_path, data, tau_z, monkeypatch):
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", tau_z)
    sel = E.load_selection_table(_table(tmp_path / "probit.npz", data["object_id"]), data["object_id"])
    p = PARAMS
    inp = _inputs(data, p)
    want = _analytic_num(p, inp)
    got = E.eiv_selection_log_num(p, sel=sel, n_gh=11, l_mode="nodes", **inp)
    assert np.max(np.abs(np.exp(got) - np.exp(want))) < 3e-3
    mom = E.eiv_selection_log_num(p, sel=sel, n_gh=11, l_mode="moment", **inp)
    assert np.max(np.abs(np.exp(mom) - np.exp(want))) < 1e-2


def test_moment_close_to_nodes(tmp_path, data):
    sel = E.load_selection_table(_table(tmp_path / "probit.npz", data["object_id"]), data["object_id"])
    p = PARAMS
    inp = _inputs(data, p)
    a = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="nodes", **inp)
    b = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="moment", **inp)
    assert np.max(np.abs(np.exp(a) - np.exp(b))) < 2e-3


@pytest.mark.parametrize("numerator", ["true-x", "data"])
def test_pipeline_switch(tmp_path, data, monkeypatch, numerator):
    path = _table(tmp_path / "probit.npz", data["object_id"])
    p = PARAMS
    inp = _inputs(data, p)
    off, _ = E.eiv_lf_agn_loglike(p, data, **_kw(data, p))
    monkeypatch.setattr(E, "EIV_SELECTION_TABLE", str(path))
    monkeypatch.setattr(E, "EIV_SELECTION_NUMERATOR", numerator)
    on, _ = E.eiv_lf_agn_loglike(p, data, **_kw(data, p))
    sel = E.load_selection_table(path, data["object_id"])
    want = off - np.sum(E.eiv_selection_log_prob(p, sel=sel, **inp))
    if numerator == "true-x":
        want += np.sum(E.eiv_selection_log_num(p, sel=sel, **inp))
    assert abs(on - want) < 1e-9 and on != off


def test_table_validation(tmp_path, data):
    path = _table(tmp_path / "t.npz", data["object_id"], ns=11, nt=9)
    with pytest.raises(KeyError):
        E.load_selection_table(path, np.append(np.asarray(data["object_id"]), "999999"))
    f = dict(np.load(path))
    f["log_p_pass"] = f["log_p_pass"].copy()
    f["log_p_pass"][0, 0, 0] = -np.inf
    f["log_p_pass"][1, 0, 0] = np.nan
    np.savez(tmp_path / "bad.npz", **f)
    sel = E.load_selection_table(tmp_path / "bad.npz", f["object_id"][:3])
    assert np.all(np.isfinite(sel["log_p"])) and sel["log_p"].min() >= E.EIV_SELECTION_LOGP_FLOOR
    f2 = dict(f)
    f2["s_grid"] = f["s_grid"][::-1].copy()
    np.savez(tmp_path / "rev.npz", **f2)
    with pytest.raises(ValueError):
        E.load_selection_table(tmp_path / "rev.npz", f["object_id"][:3])


def test_extrapolation_beyond_grid(tmp_path, data):
    path = _table(tmp_path / "probit.npz", data["object_id"], ns=25, nt=21)
    clip = E.load_selection_table(path, data["object_id"], floor=-1e30, extrapolate=False)
    ext = E.load_selection_table(path, data["object_id"], floor=-1e30, extrapolate=True)
    s = np.full((N, 1), -2.0)
    t = np.zeros((N, 1))  # below the s grid (starts at -1.2)
    a = E.selection_interp(clip, s, t)
    b = E.selection_interp(ext, s, t)
    edge = E.selection_interp(clip, np.full((N, 1), -1.2), t)
    assert np.allclose(a, edge) and np.all(b < a - 1.0)
    assert np.all(E.selection_interp(ext, np.full((N, 1), 5.0), t) <= 0.0)
    inside = (np.full((N, 1), 0.1), np.full((N, 1), -0.2))
    assert np.allclose(E.selection_interp(ext, *inside), E.selection_interp(clip, *inside))


def test_tail_adaptive_vs_plain(tmp_path, data):
    """Population mean deep in the low-P tail: adaptive quadrature matches the closed form, plain GH does not."""
    sel = E.load_selection_table(_table(tmp_path / "w.npz", data["object_id"]), data["object_id"],
                                 floor=-1e30, extrapolate=True)
    p = dict(PARAMS)
    p[E.EIV_TAU0_PARAM] = -0.9
    p["M0_agn"] += 6.0
    p[E.EIV_LOG_ETA_PARAM] = np.log(0.3)
    p[E.EIV_LOG_TAU_STD_PARAM] = np.log(0.5)
    inp = _inputs(data, p)
    want = _analytic_den(p, inp, "nodes")
    assert np.median(want) < -6.0
    ad = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="nodes", quad="adaptive", **inp)
    pl = E.eiv_selection_log_prob(p, sel=sel, n_gh=9, l_mode="nodes", quad="plain", **inp)
    assert np.max(np.abs(ad - want)) < 0.02 and np.max(np.abs(pl - want)) > 0.2
