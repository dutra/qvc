"""Batched (GPU) evaluation of the latent-lf EIV AGN log-likelihood, with precision modes (experiment, 7 Dec 2026).

Same model and recipe as :class:`qvc.hubble.hubble_eiv_jax.EivJaxLikelihood` (which this module uses for the
static arrays, the Gauss-Hermite nodes and the distance grid), rearranged so that the large (N_obj x n_nodes)
part can run in float32 while the per-object vectors stay in float64:

* ``precision="f64"``: everything float64 (reference).
* ``precision="f32"``: everything float32, including the distances and the final sum (naive).
* ``precision="mixed"``: per-object vectors (distances, m - mu, sigma) in float64; the differences that cancel
  (m - mu - M0, m - mu - L_pivot, (m_att - u0) / du) are formed in float64 and only then cast to float32; the
  N_obj x n_nodes bulk (table interpolation, quadratic form, the two log-sum-exps) in float32; the per-object
  values are summed in float64.

Variability selection (off by default): ``selection=`` (a table from :func:`selection_from_env` /
:func:`qvc.hubble.hubble_eiv_lf.load_selection_table`, aligned to the static arrays' object order) subtracts the
per-object ln P(sel | m, z) of :func:`qvc.hubble.hubble_eiv_lf.eiv_selection_log_prob` (``sel_lmode="moment"``
by default, ``"nodes"`` for the exact K-node recipe; ``sel_gh`` Gauss-Hermite nodes per axis).  The switch for
the run scripts is the environment variable ``QVC_EIV_SELECTION_TABLE``; without a table the code path and
the result are unchanged.

``BatchedLogL.batch(thetas)`` evaluates a (B, ndim) array of parameter points (vmap, optionally in chunks with
``jax.lax.map(batch_size=...)``). Parameters not sampled (H0, and eiv_tau_z when QVC_EIV_TAU_Z_FIXED is set) are
passed in ``fixed``. Prior bounds are not checked here; see ``unit_cube_loglike``.
"""

from __future__ import annotations

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.scipy.special import logsumexp  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_lf as E  # noqa: E402

PRECISIONS = ("f64", "f32", "mixed")


def _grid_cast(grid, dtype):
    g = J.DistanceGrid.__new__(J.DistanceGrid)
    g.edges = grid.edges.astype(dtype)
    g.gl_nodes = grid.gl_nodes.astype(dtype)
    g.gl_weights = grid.gl_weights.astype(dtype)
    g.k = grid.k
    g.t = grid.t.astype(dtype)
    g.step = grid.step
    return g


class BatchedLogL:
    def __init__(self, static, cosmo_model, labels, fixed=None, *, early_de_guard=False, precision="f64",
                 chunk=None, selection=None, sel_gh=None, sel_lmode="moment", sel_quad=None, sel_numerator=None,
                 sel_block=None):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.ref = J.EivJaxLikelihood(static, cosmo_model, early_de_guard=early_de_guard)
        self.cosmo_model = cosmo_model
        self.early_de_guard = bool(early_de_guard)
        self.labels = list(labels)
        self.fixed = dict(fixed or {})
        self.precision = precision
        self.chunk = chunk
        vd = jnp.float32 if precision == "f32" else jnp.float64  # per-object vectors
        bd = jnp.float64 if precision == "f64" else jnp.float32  # N x nodes bulk
        self.vd, self.bd = vd, bd
        ref = self.ref
        s = ref.s
        self.n_obj = ref.n_obj
        self.grid = _grid_cast(ref.grid, vd)
        self.v = {k: s[k].astype(vd) for k in ("z", "z_lo", "z_hi", "has_z_err", "m", "m_err2")}
        # centered table coordinate, formed in float64 then cast
        self.a_tab = ((s["m_att"] - ref.u0) / ref.du).astype(bd)
        self.b = {k: s[k].astype(bd) for k in ("s_obs", "t_obs", "var_s", "var_t", "cov_st", "zeta", "row_f")}
        self.row_j = s["row_j"].astype(jnp.int32)
        self.table = s["lnpsi_table"].astype(bd)
        self.g = ref.g.astype(bd)
        self.lnw = ref.lnw.astype(bd)
        self.inv_du = 1.0 / ref.du
        if ref.interp_grid is not None:
            raise ValueError("only distance_mode='exact' is supported")
        self.sel = None
        if selection is not None:
            lp = np.asarray(selection["log_p"])
            if lp.shape[0] != self.n_obj:
                raise ValueError(f"selection table has {lp.shape[0]} objects, the sample {self.n_obj}")
            if sel_lmode not in ("moment", "nodes"):
                raise ValueError(f"sel_lmode must be 'moment' or 'nodes', got {sel_lmode!r}")
            gq, lnwq = E._gh_nodes(E.EIV_SELECTION_GH if sel_gh is None else int(sel_gh))
            ns, nt = int(selection["ns"]), int(selection["nt"])
            import os as _os
            blk = int(sel_block or _os.environ.get("QVC_EIV_SEL_BLOCK", "1024"))
            blk = max(1, min(blk, self.n_obj))
            nb = -(-self.n_obj // blk)
            pad = np.minimum(np.arange(nb * blk), self.n_obj - 1)  # padded rows repeat the last object (sliced off)
            self.sel_block, self.sel_nb, self.sel_pad = blk, nb, jnp.asarray(pad, dtype=jnp.int32)
            self.sel = dict(
                logp=jnp.asarray(lp.reshape(self.n_obj, ns * nt)[pad], dtype=bd),
                ns=ns, nt=nt, s0=float(selection["s0"]), t0=float(selection["t0"]),
                inv_ds=1.0 / float(selection["ds"]), inv_dt=1.0 / float(selection["dt"]),
                g=jnp.asarray(gq, dtype=jnp.float64), lnw2=jnp.asarray(lnwq[:, None] + lnwq[None, :], dtype=bd),
                lnw1=jnp.asarray(lnwq, dtype=bd),
                lmode=sel_lmode, rows=jnp.arange(self.n_obj, dtype=jnp.int32),
                extrapolate=bool(selection.get("extrapolate", False)),
                quad=E.EIV_SELECTION_QUAD if sel_quad is None else sel_quad, ds=float(selection["ds"]),
                numerator=E.EIV_SELECTION_NUMERATOR if sel_numerator is None else sel_numerator,
                dt=float(selection["dt"]),
            )

    # ------------------------------------------------------------------
    def _params(self, theta):
        p = {lab: theta[i] for i, lab in enumerate(self.labels)}
        for k, v in self.fixed.items():
            p[k] = jnp.asarray(v, dtype=theta.dtype)
        return p

    def _distance_terms(self, p):
        n = self.n_obj
        w0 = p.get("w0", -1.0)
        wa = p.get("wa", 0.0)
        dc = self.grid.comoving(lambda zz: J.inv_efunc(zz, self.cosmo_model, p["Om0"], w0, wa))
        dc = dc * (J.C_KMS / p["H0"])
        dc_z, dc_lo, dc_hi, dc_ref = dc[:n], dc[n: 2 * n], dc[2 * n: 3 * n], dc[3 * n]
        v = self.v
        mu = J.distmod_from_dc(v["z"], dc_z)
        ratio = jnp.clip(dc_z / dc_ref, 0.0, None)
        sigma_lens = J.LENS_AMP * ratio ** J.LENS_POWER
        mu_lo = J.distmod_from_dc(v["z_lo"], dc_lo)
        mu_hi = J.distmod_from_dc(v["z_hi"], dc_hi)
        sigma_mu_z = jnp.where(v["has_z_err"] > 0.0, 0.5 * jnp.abs(mu_hi - mu_lo), 0.0)
        return mu, sigma_lens, sigma_mu_z

    def _interp(self, pos):
        nrow, nu = self.table.shape
        pos = jnp.clip(pos, 0.0, nu - 1.0)
        k = jnp.minimum(jax.lax.stop_gradient(jnp.floor(pos)).astype(jnp.int32), nu - 2)
        fu = pos - k
        j0 = self.row_j[:, None]
        j1 = jnp.minimum(self.row_j + 1, nrow - 1)[:, None]
        t = self.table
        a0, b0, a1, b1 = t[j0, k], t[j0, k + 1], t[j1, k], t[j1, k + 1]
        v0 = a0 + fu * (b0 - a0)
        v1 = a1 + fu * (b1 - a1)
        return v0 + self.b["row_f"][:, None] * (v1 - v0)

    def per_object(self, theta):
        """Per-object ln p (dtype bd) and the validity flag, for one parameter point theta (ndim,)."""
        vd, bd = self.vd, self.bd
        p = self._params(theta.astype(vd))
        mu, sigma_lens, sigma_mu_z = self._distance_terms(p)
        M0, alpha, beta = p["M0_agn"], p["alpha_agn"], p["beta_agn"]
        eta2 = jnp.exp(2.0 * p[E.EIV_LOG_ETA_PARAM])
        st2 = jnp.exp(2.0 * p[E.EIV_LOG_TAU_STD_PARAM])
        k2 = self.ref._k2(p)
        tau0 = p[E.EIV_TAU0_PARAM]
        tau_l = p[E.EIV_TAU_LUM_PARAM]
        tau_z = self.ref._tau_z(p)
        sigma_m2 = jnp.exp(2.0 * p["log_f"])
        v = self.v
        v_mag = sigma_m2 + v["m_err2"] + sigma_lens ** 2 + sigma_mu_z ** 2
        dm_obs = v["m"] - mu
        sd = jnp.sqrt(v_mag).astype(bd)
        cM = (dm_obs - M0).astype(bd)  # L - M0 = cM + offs
        cP = (dm_obs - E.EIV_TAU_LUM_PIVOT).astype(bd)  # L - L_pivot = cP + offs
        # scalars in bulk dtype
        alpha_b, beta_b = alpha.astype(bd), beta.astype(bd)
        tau0_b, tau_l_b = tau0.astype(bd), tau_l.astype(bd)
        tau_z_b = jnp.asarray(tau_z, dtype=bd)
        st2_b, eta2_b, k2_b = st2.astype(bd), eta2.astype(bd), jnp.asarray(k2, dtype=bd)
        b = self.b
        offs = sd[:, None] * self.g[None, :]
        pos = self.a_tab[:, None] + offs * jnp.asarray(self.inv_du, bd)
        lnprior = self.lnw[None, :] + self._interp(pos)
        tbar = tau0_b + tau_l_b * (cP[:, None] + offs) + (tau_z_b * b["zeta"])[:, None]
        sbar = (cM[:, None] + offs - beta_b * tbar) / alpha_b
        ratio = beta_b / alpha_b
        s_ss = ratio * ratio * st2_b + eta2_b + k2_b * b["var_s"]
        s_tt = st2_b + k2_b * b["var_t"]
        s_st = -ratio * st2_b + k2_b * b["cov_st"]
        det = s_ss * s_tt - s_st * s_st
        det_ok = jnp.all(det > 0.0)
        det_safe = jnp.where(det > 0.0, det, 1.0)
        rs = b["s_obs"][:, None] - sbar
        rt = b["t_obs"][:, None] - tbar
        quad = (s_tt[:, None] * rs * rs - 2.0 * s_st[:, None] * rs * rt + s_ss[:, None] * rt * rt) / det_safe[:, None]
        lnx = -0.5 * quad - 0.5 * jnp.log(det_safe)[:, None] - J._LOG_2PI
        ll = logsumexp(lnprior + lnx, axis=1) - logsumexp(lnprior, axis=1)
        if self.sel is not None:
            ll = ll + self._sel_blocked(lnprior, lnx, offs, cM, cP, alpha_b, beta_b, tau0_b, tau_l_b, tau_z_b, st2_b,
                                        eta2_b, k2_b)
        valid = det_ok & jnp.isfinite(alpha) & (jnp.abs(alpha) >= 1e-3)
        if self.cosmo_model == "Flatw0waCDM" and self.early_de_guard:
            valid = valid & (p["w0"] + p["wa"] < 0.0)
        return ll, valid

    # ------------------------------------------------------------------
    def _sel_blocked(self, lnprior, lnx, offs, cM, cP, alpha, beta, tau0, tau_l, tau_z, st2, eta2, k2):
        """Per-object selection terms (numerator - ln P(sel)), evaluated over blocks of objects with lax.map so that
        the GPU memory stays bounded (block size QVC_EIV_SEL_BLOCK, default 1024)."""
        b = self.b
        pad, blk, nb = self.sel_pad, self.sel_block, self.sel_nb
        r64 = self.ref.s  # float64 per-object inputs (C can be nearly singular: its 2 x 2 algebra needs float64)
        per = dict(lnprior=lnprior, lnx=lnx, offs=offs, cM=cM, cP=cP, zeta=r64["zeta"], s_obs=r64["s_obs"],
                   t_obs=r64["t_obs"], var_s=r64["var_s"], var_t=r64["var_t"], cov_st=r64["cov_st"])
        per = {k: v[pad] for k, v in per.items()}
        logp = self.sel["logp"]
        rows = jnp.arange(blk, dtype=jnp.int32)

        # the selection terms are always computed in float64 (the 2 x 2 algebra of nearly degenerate covariances
        # loses all precision in float32); only the table stays in the bulk dtype
        f64 = jnp.float64
        alpha, beta, tau0, tau_l, tau_z, st2, eta2, k2 = (jnp.asarray(v, f64) for v in
                                                          (alpha, beta, tau0, tau_l, tau_z, st2, eta2, k2))

        def one(i):
            o = {k: jax.lax.dynamic_slice_in_dim(v, i * blk, blk).astype(f64) for k, v in per.items()}
            o["logp"] = jax.lax.dynamic_slice_in_dim(logp, i * blk, blk)
            o["rows"] = rows
            self._ob = o
            out = -self._log_p_sel(o["lnprior"], o["offs"], o["cM"], o["cP"], alpha, beta, tau0, tau_l, tau_z, st2, eta2)
            if self.sel["numerator"] == "true-x":
                out = out + self._log_num_sel(o["lnprior"] + o["lnx"], o["offs"], o["cM"], o["cP"], alpha, beta, tau0,
                                              tau_l, tau_z, st2, eta2, k2)
            return out

        res = jax.lax.map(one, jnp.arange(nb))
        self._ob = None
        return res.reshape(-1)[: self.n_obj]

    def _sel_interp(self, s, t):
        """Bilinear interpolation of ln P_i(pass | s, t); s, t of shape (N, ...)."""
        q = self.sel
        ns, nt = q["ns"], q["nt"]
        ps_raw = (s - q["s0"]) * q["inv_ds"]
        pt_raw = (t - q["t0"]) * q["inv_dt"]
        ps = jnp.clip(ps_raw, 0.0, ns - 1.0)
        pt = jnp.clip(pt_raw, 0.0, nt - 1.0)
        ks = jnp.clip(jnp.floor(ps), 0, ns - 2).astype(jnp.int32)
        kt = jnp.clip(jnp.floor(pt), 0, nt - 2).astype(jnp.int32)
        fs = ps - ks
        ft = pt - kt
        i = self._ob["rows"].reshape((-1,) + (1,) * (s.ndim - 1))
        c = ks * nt + kt
        lp = self._ob["logp"]
        v00, v01, v10, v11 = lp[i, c], lp[i, c + 1], lp[i, c + nt], lp[i, c + nt + 1]
        out = (1.0 - fs) * ((1.0 - ft) * v00 + ft * v01) + fs * ((1.0 - ft) * v10 + ft * v11)
        if not q["extrapolate"]:
            return out
        gs = (1.0 - ft) * (v10 - v00) + ft * (v11 - v01)
        gt = (1.0 - fs) * (v01 - v00) + fs * (v11 - v10)
        return jnp.minimum(out + gs * (ps_raw - ps) + gt * (pt_raw - pt), 0.0)

    def _sel_gh(self, ms, mt, c_ss, c_tt, c_st, start=None):
        """ln int P_i(pass | x) N(x; (ms, mt), C) dx: adaptive (default) or plain Gauss-Hermite product rule
        (as hubble_eiv_lf._gh_2d_log)."""
        q = self.sel
        g = q["g"]
        if q["quad"] == "adaptive":
            zero = 0.0 * ms
            a = E._adaptive_gh_log(jnp, self._sel_interp, ms, mt, c_ss + zero, c_tt + zero, c_st + zero, g,
                                   q["lnw1"], q["ds"], q["dt"], start=start,
                                   nd=None if self.bd == jnp.float64 else self.bd)
            return logsumexp(a.reshape(a.shape[:-2] + (-1,)), axis=-1)
        l11 = jnp.sqrt(c_ss)
        l21 = c_st / l11
        l22 = jnp.sqrt(jnp.maximum(c_tt - l21 * l21, 0.0))
        ex = (Ellipsis, None, None)
        s = ms[ex] + jnp.asarray(l11)[ex] * g[:, None]
        t = mt[ex] + jnp.asarray(l21)[ex] * g[:, None] + jnp.asarray(l22)[ex] * g[None, :]
        a = self._sel_interp(s, t) + q["lnw2"]
        return logsumexp(a.reshape(a.shape[:-2] + (-1,)), axis=-1)

    def _log_p_sel(self, lnprior, offs, cM, cP, alpha, beta, tau0, tau_l, tau_z, st2, eta2):
        """Per-object ln P(sel | m, z) (as hubble_eiv_lf.eiv_selection_log_prob), bulk dtype.
        L - M0 = cM + offs, L - L_pivot = cP + offs."""
        b = self._ob
        ratio = beta / alpha
        c_ss = ratio * ratio * st2 + eta2
        c_tt = st2
        c_st = -ratio * st2
        lnq = lnprior - logsumexp(lnprior, axis=1, keepdims=True)
        if self.sel["lmode"] == "nodes":
            tbar = tau0 + tau_l * (cP[:, None] + offs) + (tau_z * b["zeta"])[:, None]
            sbar = (cM[:, None] + offs - beta * tbar) / alpha
            return logsumexp(lnq + self._sel_gh(sbar, tbar, c_ss, c_tt, c_st,
                                                start=(b["s_obs"][:, None], b["t_obs"][:, None])), axis=1)
        q = jnp.exp(lnq)
        eo = jnp.sum(q * offs, axis=1)
        vo = jnp.maximum(jnp.sum(q * (offs - eo[:, None]) ** 2, axis=1), 0.0)
        tm = tau0 + tau_l * (cP + eo) + tau_z * b["zeta"]
        sm = (cM + eo - beta * tm) / alpha
        gs, gt = (1.0 - beta * tau_l) / alpha, tau_l
        return self._sel_gh(sm, tm, c_ss + gs * gs * vo, c_tt + gt * gt * vo, c_st + gs * gt * vo,
                            start=(b["s_obs"], b["t_obs"]))

    def _log_num_sel(self, lnpost, offs, cM, cP, alpha, beta, tau0, tau_l, tau_z, st2, eta2, k2):
        """Per-object ln E[P_i(pass | x) | x_obs, m, z] (as hubble_eiv_lf.eiv_selection_log_num), bulk dtype.
        lnpost = lnprior + lnx (unnormalized latent-L posterior of the data term)."""
        b = self._ob
        ratio = beta / alpha
        sig = (ratio * ratio * st2 + eta2, st2, -ratio * st2)
        cm = (k2 * b["var_s"], k2 * b["var_t"], k2 * b["cov_st"])
        (S_ss, S_tt, S_st), (A11, A12, A21, A22), (bs, bt) = E._sel_posterior_affine(jnp, sig, cm, b["s_obs"], b["t_obs"])
        lnq = lnpost - logsumexp(lnpost, axis=1, keepdims=True)
        if self.sel["lmode"] == "nodes":
            tbar = tau0 + tau_l * (cP[:, None] + offs) + (tau_z * b["zeta"])[:, None]
            sbar = (cM[:, None] + offs - beta * tbar) / alpha
            mus = A11[:, None] * sbar + A12[:, None] * tbar + bs[:, None]
            mut = A21[:, None] * sbar + A22[:, None] * tbar + bt[:, None]
            return logsumexp(lnq + self._sel_gh(mus, mut, S_ss[:, None], S_tt[:, None], S_st[:, None]), axis=1)
        q = jnp.exp(lnq)
        eo = jnp.sum(q * offs, axis=1)
        vo = jnp.maximum(jnp.sum(q * (offs - eo[:, None]) ** 2, axis=1), 0.0)
        tm = tau0 + tau_l * (cP + eo) + tau_z * b["zeta"]
        sm = (cM + eo - beta * tm) / alpha
        gs, gt = (1.0 - beta * tau_l) / alpha, tau_l
        hs, ht = A11 * gs + A12 * gt, A21 * gs + A22 * gt
        return self._sel_gh(A11 * sm + A12 * tm + bs, A21 * sm + A22 * tm + bt, S_ss + hs * hs * vo, S_tt + ht * ht * vo,
                            S_st + hs * ht * vo)

    def latent_summary(self, theta):
        """E[L | m, z] and sd[L | m, z] per object (the latent-luminosity prior times the magnitude likelihood, no s, t),
        with mu(z): the L_hat of the residual plots. Computed in float64 regardless of precision."""
        p = self.ref
        params = {lab: theta[i] for i, lab in enumerate(self.labels)}
        params.update({k: jnp.asarray(v, dtype=jnp.float64) for k, v in self.fixed.items()})
        mu, sigma_lens, sigma_mu_z = p.distance_terms(params)
        s = p.s
        v_mag = jnp.exp(2.0 * params["log_f"]) + s["m_err2"] + sigma_lens ** 2 + sigma_mu_z ** 2
        offs = jnp.sqrt(v_mag)[:, None] * p.g[None, :]
        lnprior = p.lnw[None, :] + J._interp_table(s["lnpsi_table"], p.u0, p.du, s["m_att"][:, None] + offs, s["row_j"], s["row_f"])
        w = jax.nn.softmax(lnprior, axis=1)
        L = (s["m"] - mu)[:, None] + offs
        lhat = jnp.sum(w * L, axis=1)
        sd = jnp.sqrt(jnp.sum(w * (L - lhat[:, None]) ** 2, axis=1))
        return lhat, sd, mu

    def single(self, theta):
        ll, valid = self.per_object(theta)
        sd = jnp.float32 if self.precision == "f32" else jnp.float64
        total = jnp.sum(ll.astype(sd))
        out = jnp.where(valid & jnp.isfinite(total), total, -jnp.inf)
        return out.astype(jnp.float64)

    def batch(self, thetas):
        if self.chunk is None:
            return jax.vmap(self.single)(thetas)
        return jax.lax.map(self.single, thetas, batch_size=int(self.chunk))


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------
class BoxPrior:
    def __init__(self, bounds):
        """bounds: ordered dict label -> (lo, hi)."""
        self.labels = list(bounds)
        self.lo = np.array([bounds[k][0] for k in self.labels], dtype=float)
        self.hi = np.array([bounds[k][1] for k in self.labels], dtype=float)
        self.width = self.hi - self.lo
        self.log_volume = float(np.sum(np.log(self.width)))

    def from_unit(self, u):
        return jnp.asarray(self.lo) + u * jnp.asarray(self.width)

    def to_unit(self, x):
        return (x - jnp.asarray(self.lo)) / jnp.asarray(self.width)


def unit_cube_loglike(f_single, prior):
    """ln L on the unit cube: -inf outside [0, 1]^d (uniform prior on the box <=> uniform on the cube; ln Z equal)."""
    def g(u):
        inside = jnp.all((u >= 0.0) & (u <= 1.0))
        val = f_single(prior.from_unit(jnp.clip(u, 0.0, 1.0)))
        return jnp.where(inside, val, -jnp.inf)
    return g


def selection_from_env(object_ids, path=None):
    """Aligned selection table of QVC_EIV_SELECTION_TABLE (or ``path``) for ``object_ids``; None when unset."""
    path = path or E.EIV_SELECTION_TABLE
    if not path:
        return None
    return E.load_selection_table(path, object_ids)


def load_capture(capture_pkl):
    """Static arrays, prior bounds and settings from a fast_capture.py pickle (needs the qvc package)."""
    import pickle
    cap = pickle.load(open(capture_pkl, "rb"))
    kw = cap["logl_kwargs"]
    static = J.eiv_static_inputs(kw["agn_data"], kw["agn_pivot_context"].values)
    return dict(static=static, priors={k: (float(a), float(b)) for k, (a, b) in dict(cap["priors"]).items()},
                labels=list(cap["labels"]), cosmo_model=kw["cosmo_model"], early_de_guard=bool(kw.get("early_de_guard")),
                kw=kw)
