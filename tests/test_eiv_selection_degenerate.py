"""Selection term with nearly singular (s, t) measurement covariances: the numerator integral in whitened
coordinates (no C^-1, no det C), its smoothness and its agreement with the previous algorithm where that was well
conditioned."""

import os
import sys

import numpy as np
import pytest
from scipy.special import log_ndtr

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_eiv_selection import _table  # noqa: E402
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_jax_gpu as G  # noqa: E402
from qvc.hubble import hubble_eiv_lf as E  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"
MODEL = "FlatLambdaCDM"
N = 40
RHO = 1.0 - 1e-8  # (s, t) correlation of a degenerate error ellipse


# ---------------------------------------------------------------------------
# reference: the previous algorithm in x (C^-1, det C), kept verbatim for the comparison on well-conditioned inputs
# ---------------------------------------------------------------------------
def _adaptive_gh_log_x(xp, f, ms, mt, c_ss, c_tt, c_st, g, lnw, hs, ht, n_iter=None, start=None, nd=None, multistart=None):
    n_iter = E.EIV_SELECTION_NEWTON if n_iter is None else n_iter
    multistart = E.EIV_SELECTION_MULTISTART if multistart is None else multistart
    """ln int exp(f(x)) N(x; m, C) dx by adaptive Gauss-Hermite (shared by numpy and JAX; xp = numpy or jax.numpy).

    The mode x* of f(x) + ln N(x; m, C) is found by Newton iterations from m with the Hessian of f from central
    differences at steps (hs, ht) (the table spacing), clipped to be negative semi-definite; the product rule is then
    applied on N(x; x*, S), S = (C^-1 - H)^-1, to the ratio exp(f) N(x; m, C) / N(x; x*, S).  With f constant this
    reduces to plain Gauss-Hermite on N(m, C); it stays accurate when m lies deep in the low-P tail, where most of the
    integral comes from the far tail of N(m, C).
    """
    zero = 0.0 * ms
    c_ss, c_tt, c_st = c_ss + zero, c_tt + zero, c_st + zero
    det = c_ss * c_tt - c_st * c_st
    p_ss, p_tt, p_st = c_tt / det, c_ss / det, -c_st / det

    def derivs(s, t):
        f0 = f(s, t)
        fsp, fsm, ftp, ftm = f(s + hs, t), f(s - hs, t), f(s, t + ht), f(s, t - ht)
        fpp, fpm, fmp, fmm = f(s + hs, t + ht), f(s + hs, t - ht), f(s - hs, t + ht), f(s - hs, t - ht)
        gs = (fsp - fsm) / (2.0 * hs)
        gt = (ftp - ftm) / (2.0 * ht)
        hss = xp.minimum((fsp - 2.0 * f0 + fsm) / (hs * hs), 0.0)
        htt = xp.minimum((ftp - 2.0 * f0 + ftm) / (ht * ht), 0.0)
        lim = xp.sqrt(hss * htt)
        hst = xp.clip((fpp - fpm - fmp + fmm) / (4.0 * hs * ht), -lim, lim)
        return gs, gt, hss, htt, hst

    # start: the best of m and the n x n Gauss-Hermite nodes of N(m, C) (spread to about +-4.5 sd for n = 9) by
    # F(x) = f(x) - (x - m) C^-1 (x - m) / 2; this finds the mode when f is flat around m (a plateau of ln P) and
    # the bulk of P x N lies further out, where Newton steps from m alone would not move
    l11 = xp.sqrt(c_ss)
    l21 = c_st / l11
    l22 = xp.sqrt(xp.maximum(c_tt - l21 * l21, 0.0))
    ex = (Ellipsis, None, None)
    # node-level arrays (n x n per object) optionally in a lower dtype nd (GPU float32); per-object algebra stays
    cv = (lambda a: a) if nd is None else (lambda a: a.astype(nd))
    gn, lnwn = cv(g), cv(lnw)
    if multistart:
        cs = cv(ms)[ex] + cv(l11)[ex] * gn[:, None] + 0.0 * gn[None, :]
        ct = cv(mt)[ex] + cv(l21)[ex] * gn[:, None] + cv(l22)[ex] * gn[None, :]
        cf = f(cs, ct) - 0.5 * (gn[:, None] ** 2 + gn[None, :] ** 2)
        cf = cf.reshape(cf.shape[:-2] + (-1,))
        k = xp.argmax(cf, axis=-1)[..., None]
        best = xp.take_along_axis(cf, k, axis=-1)[..., 0]
        s0 = xp.take_along_axis(cs.reshape(cf.shape), k, axis=-1)[..., 0]
        t0 = xp.take_along_axis(ct.reshape(cf.shape), k, axis=-1)[..., 0]
        f_m = f(ms + zero, mt + zero)
        use = best > f_m
        s, t = xp.where(use, s0, ms + zero), xp.where(use, t0, mt + zero)
    else:
        s, t = ms + zero, mt + zero
    if start is not None:  # one more candidate, e.g. the object's own (s_obs, t_obs), which lies where P is not small
        es, et = start[0] + zero, start[1] + zero
        def F0(a, b):
            da_, db_ = a - ms, b - mt
            return f(a, b) - 0.5 * (p_ss * da_ * da_ + 2.0 * p_st * da_ * db_ + p_tt * db_ * db_)
        use = F0(es, et) > F0(s, t)
        s, t = xp.where(use, es, s), xp.where(use, et, t)
    for _ in range(int(n_iter)):
        gs, gt, hss, htt, hst = derivs(s, t)
        a_ss, a_tt, a_st = p_ss - hss, p_tt - htt, p_st - hst
        ds_, dt_ = s - ms, t - mt
        Gs = gs - (p_ss * ds_ + p_st * dt_)
        Gt = gt - (p_st * ds_ + p_tt * dt_)
        da = a_ss * a_tt - a_st * a_st
        us = (a_tt * Gs - a_st * Gt) / da
        ut = (-a_st * Gs + a_ss * Gt) / da
        # Newton step with a backtracking choice among step fractions 1, 1/2, 1/4, 1/8 (and 0): the best value of
        # F(x) = f(x) - (x - m) C^-1 (x - m) / 2.  Unbounded length: where ln P is linear the mode is reached at once.
        def F(a, b):
            da_, db_ = a - ms, b - mt
            return f(a, b) - 0.5 * (p_ss * da_ * da_ + 2.0 * p_st * da_ * db_ + p_tt * db_ * db_)
        best_s, best_t, best_f = s, t, F(s, t)
        for frac in (1.0, 0.5, 0.25):
            cs, ct = s + frac * us, t + frac * ut
            cf = F(cs, ct)
            better = cf > best_f
            best_s = xp.where(better, cs, best_s)
            best_t = xp.where(better, ct, best_t)
            best_f = xp.where(better, cf, best_f)
        s, t = best_s, best_t
    _, _, hss, htt, hst = derivs(s, t)
    a_ss, a_tt, a_st = p_ss - hss, p_tt - htt, p_st - hst
    da = a_ss * a_tt - a_st * a_st
    S_ss, S_tt, S_st = a_tt / da, a_ss / da, -a_st / da
    l11 = xp.sqrt(S_ss)
    l21 = S_st / l11
    l22 = xp.sqrt(xp.maximum(S_tt - l21 * l21, 0.0))
    ex = (Ellipsis, None, None)
    xs = cv(s)[ex] + cv(l11)[ex] * gn[:, None]
    xt = cv(t)[ex] + cv(l21)[ex] * gn[:, None] + cv(l22)[ex] * gn[None, :]
    # (x - m)^T C^-1 (x - m) at x = x* + L_S g, expanded per object (float64) so that the node-level part is well
    # conditioned in float32: q0 + 2 v.g + g^T M g, d0 = x* - m, v = L_S^T C^-1 d0, M = L_S^T C^-1 L_S
    d0s, d0t = s - ms, t - mt
    w_s = p_ss * d0s + p_st * d0t
    w_t = p_st * d0s + p_tt * d0t
    q0 = d0s * w_s + d0t * w_t
    v1 = l11 * w_s + l21 * w_t
    v2 = l22 * w_t
    pl1_s, pl1_t = p_ss * l11 + p_st * l21, p_st * l11 + p_tt * l21  # C^-1 L_S[:, 0]
    pl2_s, pl2_t = p_st * l22, p_tt * l22  # C^-1 L_S[:, 1]
    M11 = l11 * pl1_s + l21 * pl1_t
    M12 = l11 * pl2_s + l21 * pl2_t
    M22 = l22 * pl2_t
    const = -0.5 * q0 - 0.5 * xp.log(det) - 0.5 * xp.log(da)
    ga, gb = gn[:, None], gn[None, :]
    quad = (2.0 * (cv(v1)[ex] * ga + cv(v2)[ex] * gb) + cv(M11)[ex] * ga * ga + 2.0 * cv(M12)[ex] * ga * gb
            + cv(M22)[ex] * gb * gb)
    ln_ratio = cv(const)[ex] - 0.5 * quad + 0.5 * (ga ** 2 + gb ** 2)
    g, lnw = gn, lnwn
    return f(xs, xt) + ln_ratio + lnw[:, None] + lnw[None, :]


def _sel_posterior_affine_inv(xp, sig, cm, xo_s, xo_t):
    """S = (Sigma^-1 + C^-1)^-1, A = S Sigma^-1 and b = S C^-1 x_obs (2 x 2 algebra by hand; xp = numpy or jax.numpy).
    sig = (S_ss, S_tt, S_st) of Sigma (scalars), cm = (C_ss, C_tt, C_st) per object."""
    s_ss, s_tt, s_st = sig
    c_ss, c_tt, c_st = cm
    ds = s_ss * s_tt - s_st * s_st
    i_ss, i_tt, i_st = s_tt / ds, s_ss / ds, -s_st / ds  # Sigma^-1
    dc = c_ss * c_tt - c_st * c_st
    j_ss, j_tt, j_st = c_tt / dc, c_ss / dc, -c_st / dc  # C^-1
    p_ss, p_tt, p_st = i_ss + j_ss, i_tt + j_tt, i_st + j_st
    dp = p_ss * p_tt - p_st * p_st
    S_ss, S_tt, S_st = p_tt / dp, p_ss / dp, -p_st / dp
    A11 = S_ss * i_ss + S_st * i_st
    A12 = S_ss * i_st + S_st * i_tt
    A21 = S_st * i_ss + S_tt * i_st
    A22 = S_st * i_st + S_tt * i_tt
    us, ut = j_ss * xo_s + j_st * xo_t, j_st * xo_s + j_tt * xo_t
    return (S_ss, S_tt, S_st), (A11, A12, A21, A22), (S_ss * us + S_st * ut, S_st * us + S_tt * ut)


# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data():
    d = _mock(n=N, seed=17)
    d["z_err"] = np.zeros(N)
    return d


@pytest.fixture(scope="module")
def setup(data, tmp_path_factory):
    _, labels, _ = get_model_params(MODEL, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = np.asarray(_theta(TRUTH, {"H0": 72.0, "Om0": 0.31}, labels), dtype=float)
    static = dict(J.eiv_static_inputs(data, _pivot_context().values))
    deg = dict(static)
    sd = np.sqrt(np.asarray(static["var_s"]) * np.asarray(static["var_t"]))
    deg["cov_st"] = RHO * sd  # every object degenerate
    path = _table(tmp_path_factory.mktemp("sel") / "probit.npz", data["object_id"])
    sel = E.load_selection_table(path, data["object_id"])
    return labels, theta, static, deg, sel


def _bilinear_probit(ns=241, nt=181):
    s_grid = np.linspace(-1.2, 1.2, ns)
    t_grid = np.linspace(-1.6, 1.6, nt)
    S, T = np.meshgrid(s_grid, t_grid, indexing="ij")
    lp = jnp.asarray(log_ndtr((1.0 * S + 0.35 * T + 0.05) / 0.08).reshape(-1))
    s0, t0, ds, dt = s_grid[0], t_grid[0], s_grid[1] - s_grid[0], t_grid[1] - t_grid[0]

    def f(s, t):
        ps = jnp.clip((s - s0) / ds, 0.0, ns - 1.0)
        pt = jnp.clip((t - t0) / dt, 0.0, nt - 1.0)
        ks = jnp.clip(jnp.floor(ps), 0, ns - 2).astype(jnp.int32)
        kt = jnp.clip(jnp.floor(pt), 0, nt - 2).astype(jnp.int32)
        fs, ft = ps - ks, pt - kt
        c = ks * nt + kt
        return (1 - fs) * ((1 - ft) * lp[c] + ft * lp[c + 1]) + fs * ((1 - ft) * lp[c + nt] + ft * lp[c + nt + 1])
    return f, ds, dt


def _lnI(fun, f, ds, dt, m, c, **kw):
    g, lnw = E._gh_nodes(9)
    a = fun(jnp, f, m[0], m[1], c[0], c[1], c[2], jnp.asarray(g), jnp.asarray(lnw), ds, dt, **kw)
    return jax.scipy.special.logsumexp(a.reshape(a.shape[:-2] + (-1,)), axis=-1)


def _sel_term(L, L0, theta, jit=True):
    if jit:
        return np.asarray(jax.jit(L.per_object)(theta)[0], float) - np.asarray(jax.jit(L0.per_object)(theta)[0], float)
    with jax.disable_jit():
        return np.asarray(L.per_object(jnp.asarray(theta))[0], float) - np.asarray(L0.per_object(jnp.asarray(theta))[0], float)


# ---------------------------------------------------------------------------
def test_whitened_rule_equals_previous_rule_when_well_conditioned():
    """Same Newton path, nodes and weights as the x-space rule: agreement to rounding on well-conditioned C,
    including means deep in the low-P tail, with and without a start candidate."""
    f, ds, dt = _bilinear_probit()
    rng = np.random.default_rng(3)
    n = 400
    ms, mt = rng.uniform(-0.8, 0.8, n), rng.uniform(-1.0, 1.0, n)
    sa, sb, r = rng.uniform(0.03, 0.4, n), rng.uniform(0.03, 0.4, n), rng.uniform(-0.9, 0.9, n)
    c = (jnp.asarray(sa * sa), jnp.asarray(sb * sb), jnp.asarray(r * sa * sb))
    m = (jnp.asarray(ms), jnp.asarray(mt))
    st = (jnp.asarray(ms + rng.normal(0, 0.3, n)), jnp.asarray(mt + rng.normal(0, 0.3, n)))
    for kw in ({}, {"start": st}):
        new = np.asarray(_lnI(E._adaptive_gh_log, f, ds, dt, m, c, **kw))
        old = np.asarray(_lnI(_adaptive_gh_log_x, f, ds, dt, m, c, **kw))
        assert np.all(np.isfinite(new)) and np.median(new) < -0.5  # many means in the tail
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-9)


def test_posterior_affine_equals_previous_form():
    rng = np.random.default_rng(4)
    n = 200
    sig = (0.05, 0.1, -0.03)
    sa, sb, r = rng.uniform(0.03, 0.3, n), rng.uniform(0.03, 0.3, n), rng.uniform(-0.95, 0.95, n)
    cm = (sa * sa, sb * sb, r * sa * sb)
    xo = (rng.normal(0, 0.5, n), rng.normal(0, 0.5, n))
    for a, b in zip(jax.tree_util.tree_leaves(E._sel_posterior_affine(np, sig, cm, *xo)),
                    jax.tree_util.tree_leaves(_sel_posterior_affine_inv(np, sig, cm, *xo))):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13)
    # exactly singular C: finite, and S has the null direction of C
    cm1 = (sa * sa, sb * sb, sa * sb)
    (S_ss, S_tt, S_st), A, b = E._sel_posterior_affine(np, sig, cm1, *xo)
    assert np.all(np.isfinite([S_ss, S_tt, S_st, *A, *b]))
    np.testing.assert_allclose(S_ss * S_tt - S_st * S_st, 0.0, atol=1e-14)


def test_degenerate_integral_is_smooth_and_at_most_zero():
    """Correlation 1 - 1e-8: the integral along a fine scan of the mean is smooth, never above 0, and equals the
    one-dimensional integral along the line of C."""
    f, ds, dt = _bilinear_probit()
    sa, sb = 0.09, 0.21
    c = (jnp.asarray(sa * sa), jnp.asarray(sb * sb), jnp.asarray(RHO * sa * sb))
    shift = np.linspace(-0.02, 0.02, 401)
    m = (jnp.asarray(-0.05 + shift), jnp.asarray(0.04 + 0.3 * shift))
    jit = np.asarray(jax.jit(lambda a, b: _lnI(E._adaptive_gh_log, f, ds, dt, (a, b), c))(*m))
    with jax.disable_jit():
        eager = np.asarray(_lnI(E._adaptive_gh_log, f, ds, dt, m, c))
    np.testing.assert_allclose(jit, eager, rtol=0, atol=1e-9)
    resid = jit - np.polyval(np.polyfit(shift, jit, 4), shift)
    assert np.std(resid) < 1e-3 and np.max(np.abs(np.diff(jit, 2))) < 1e-3
    # reference: 1-D integral along the line x = m + (sa, sb) u, u ~ N(0, 1) (dense trapezoid)
    u = np.linspace(-9, 9, 4001)
    w = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi) * (u[1] - u[0])
    ref = np.array([np.log(np.sum(w * np.exp(np.asarray(f(jnp.asarray(a + sa * u), jnp.asarray(b + sb * u))))))
                    for a, b in zip(np.asarray(m[0])[::40], np.asarray(m[1])[::40])])
    np.testing.assert_allclose(jit[::40], ref, rtol=0, atol=2e-3)


@pytest.mark.parametrize("lmode", ["moment", "nodes"])
def test_selection_term_smooth_for_degenerate_objects(setup, lmode):
    """Full selection term (default numerator) of objects whose (s, t) error ellipse has correlation 1 - 1e-8:
    a fine Om0 scan is smooth in float64 and in mixed precision, and jit equals eager."""
    labels, theta, _, deg, sel = setup
    L0 = G.BatchedLogL(deg, MODEL, labels, precision="f64")
    io = labels.index("Om0")
    grid = theta[io] + np.linspace(-2e-3, 2e-3, 81)
    for prec in ("f64", "mixed"):
        L = G.BatchedLogL(deg, MODEL, labels, precision=prec, selection=sel, sel_lmode=lmode)
        f = jax.jit(lambda x: L.per_object(x)[0])
        f0 = jax.jit(lambda x: L0.per_object(x)[0])
        V = []
        for g in grid:
            x = theta.copy()
            x[io] = g
            V.append(np.asarray(f(x), float) - np.asarray(f0(x), float))
        V = np.array(V)
        tot = V.sum(1)
        resid = tot - np.polyval(np.polyfit(grid - theta[io], tot, 4), grid - theta[io])
        tol = 1e-3 if prec == "f64" else 5e-3
        assert np.std(resid) < tol, (prec, np.std(resid))
        assert np.max(np.abs(np.diff(V, 2, axis=0))) < tol, (prec, np.max(np.abs(np.diff(V, 2, axis=0))))
    L = G.BatchedLogL(deg, MODEL, labels, precision="f64", selection=sel, sel_lmode=lmode)
    np.testing.assert_allclose(_sel_term(L, L0, theta, jit=True), _sel_term(L, L0, theta, jit=False), rtol=0, atol=1e-8)


def test_f64_and_mixed_agree_for_degenerate_objects(setup):
    """Guards the mixed-precision path of the whitened rule (node arrays in float32, per-object algebra in float64)
    for degenerate covariances: within 2e-3 of float64 per object. It does not discriminate against the previous rule,
    which also passes on this mock (its spikes depended on the compiled context of the full likelihood)."""
    labels, theta, _, deg, sel = setup
    out = {}
    for prec in ("f64", "mixed"):
        L = G.BatchedLogL(deg, MODEL, labels, precision=prec, selection=sel)
        L0 = G.BatchedLogL(deg, MODEL, labels, precision=prec)
        out[prec] = _sel_term(L, L0, theta)
    np.testing.assert_allclose(out["mixed"], out["f64"], rtol=0, atol=2e-3)



@pytest.mark.parametrize("c", [(0.09 ** 2, 0.21 ** 2, 0.09 * 0.21),  # exactly singular
                               (0.09 ** 2, 0.21 ** 2, 0.09 * 0.21 * (1 + 1e-9)),  # slightly indefinite
                               (0.0, 0.21 ** 2, 0.0)])  # no s variance
def test_finite_value_and_gradient_at_singular_covariance(c):
    """Singular, slightly indefinite or zero-variance covariance: finite value and finite gradient with respect to
    the mean and the covariance (reverse mode), and the value equals the one-dimensional integral."""
    f, ds, dt = _bilinear_probit()
    m = (-0.05, 0.04)

    def val(p):
        return _lnI(E._adaptive_gh_log, f, ds, dt, (p[0], p[1]), (p[2], p[3], p[4]))
    p = jnp.asarray([m[0], m[1], c[0], c[1], c[2]])
    v, g = jax.value_and_grad(val)(p)
    assert np.isfinite(float(v)) and float(v) <= 0.0
    assert np.all(np.isfinite(np.asarray(g))), np.asarray(g)
    sa, sb = np.sqrt(c[0]), (c[2] / np.sqrt(c[0]) if c[0] > 0 else np.sqrt(c[1]))
    u = np.linspace(-9, 9, 4001)
    w = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi) * (u[1] - u[0])
    ref = np.log(np.sum(w * np.exp(np.asarray(f(jnp.asarray(m[0] + sa * u), jnp.asarray(m[1] + sb * u))))))
    assert abs(float(v) - ref) < 2e-3
