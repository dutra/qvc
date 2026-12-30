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

Free distance nodes (off by default, diagnostic): ``distance_nodes=`` (a config from :func:`distance_nodes_config` /
:func:`distance_nodes_from_env`, switch ``QVC_EIV_DISTANCE_NODES``) replaces the fitted distance modulus by
mu_ref(z) + D(z): mu_ref is flat LambdaCDM at a fixed reference (Om0 0.3, H0 73.6 by default) used only as an
interpolation coordinate, D is linear in ln(1 + z) between the node redshifts, one node fixed at 0 (z = 1.50 by
default) and the others sampled (labels ``dmu_z0p44`` ...; no Om0 parameter). mu_ref + D enters everywhere mu enters
(the latent luminosity, the timescale-population pivot, the selection term); the lensing and redshift-error scatter
terms are frozen at the reference; the ln psi table stays in observed attenuated magnitude. With D = 0 the
likelihood equals the production one at the reference cosmology.

Further diagnostic switches (all off by default; off = unchanged code path):

* ``dust_coef=`` (:func:`dust_coef_config`): coefficient on the dust correction, m_eff = m + (1 - c_g) (A - A_center(z)),
  i.e. m_att - A_center - c (A - A_center) up to the catalog gap m - (m_att - A), which is kept; c = 1 is the plain fit,
  global version A_center = 0; one c per group (labels ``eiv_dust_c`` or ``eiv_dust_c_g<k>``). m_att stays the psi
  coordinate; the magnitude error is not changed.
* ``tau_matt=`` (dict with ``m_p``): timescale-population mean tau0 + tau_lum (m_att - m_p) + tau_z zeta (the observed
  attenuated magnitude instead of the latent luminosity); the s | L, t relation is unchanged. Not with the selection term.
* ``robust=`` (dict with ``q`` per object and ``scale``): magnitude variance v_i + lambda^2 q_i with lambda ~ HalfNormal(scale),
  sampled through the label ``eiv_rob_u`` uniform on [0, 1] (lambda = scale sqrt(2) erfinv(u): exact prior, ln Z unchanged).
* Distance bins (:func:`distance_bins_config`, env ``QVC_EIV_DISTANCE_BINS`` = comma-separated edges): D(z) piecewise constant,
  one independent offset per bin relative to mu_ref (mu_ref still varies inside a bin), the bin containing z_fixed held at 0;
  labels ``dmu_bin0p44_0p55`` ...; used through ``distance_nodes=`` exactly like the nodes.
* ``obj_mods=`` (:func:`obj_mods_config`): per-object slope, intercept and scatter modifiers, all propagated through the
  conditional mean and covariance of s | L, t (including beta / alpha):
  a second group with its own alpha (``alpha_agn_g1``) and / or its own intercept offset (``eiv_dM0_g1``);
  alpha_i = alpha exp(a u_i), beta_i = beta + b u_i, eta_i = eta exp(h u_i); mean s gains gamma ((L - L_pivot) / 2)^2;
  M0_i = M0 + delta x_i; magnitude error e_m,i -> e_m,i exp(r u_em,i); light-curve measurement covariance of (s, t)
  C_i -> C_i exp(2 kappa u_cov,i); mean s gains phi u_sbar,i. a, b, h, gamma, delta, r, kappa, phi have centered Gaussian priors, sampled through uniform quantile labels
  (``eiv_mod_a_q`` ...; value = sd sqrt(2) erfinv(2 q - 1); q = 0.5 is exactly zero). Not with the selection term.

* ``response=`` (:func:`response_config`): exact Gaussian measurement response of the light-curve summaries,
  x_obs | x ~ N2[x0 + a + B (x - x0), K C K^T] with x = (s, t), per-object a (2), B (2 x 2), K = diag(k_s, k_t) and the
  frozen pivot x0; with x | L ~ N2(xbar(L), Sigma_pop) the node density is N2(x_obs; x0 + a + B (xbar - x0),
  B Sigma_pop B^T + k^2 K C K^T) (C in recovered coordinates, not multiplied by B). Identity (a = 0, B = I, K = I) is the plain
  fit. Fixed per-object arrays (calibration means or one calibration draw); not with the selection term.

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

DISTANCE_NODES_ENV = "QVC_EIV_DISTANCE_NODES"
DISTANCE_NODES_DEFAULT_Z = (0.44, 0.70, 1.00, 1.50, 2.00, 2.50, 3.16)
DISTANCE_NODES_DEFAULT_FIXED_Z = 1.50
DISTANCE_NODES_REF = dict(Om0=0.3, H0=73.6)
DISTANCE_NODES_PRIOR_HALFWIDTH = 1.5  # mag; U(-1.5, 1.5) on every free node


def distance_node_label(z):
    """Parameter label of the distance node at redshift z (e.g. 0.44 -> 'dmu_z0p44')."""
    return "dmu_z" + f"{float(z):.2f}".replace(".", "p")


def distance_nodes_config(z_nodes=DISTANCE_NODES_DEFAULT_Z, z_fixed=DISTANCE_NODES_DEFAULT_FIXED_Z, om0_ref=None, h0_ref=None,
                          prior_halfwidth=DISTANCE_NODES_PRIOR_HALFWIDTH):
    """Settings of the free-distance-node likelihood: node redshifts (increasing), the node fixed at D = 0, the
    reference flat LambdaCDM (interpolation coordinate only), the free labels and their uniform prior bounds."""
    zn = np.asarray(z_nodes, dtype=float)
    if zn.ndim != 1 or zn.size < 2 or np.any(np.diff(zn) <= 0.0) or zn[0] < 0.0:
        raise ValueError(f"distance nodes must be increasing and non-negative, got {z_nodes!r}")
    kfix = int(np.argmin(np.abs(zn - float(z_fixed))))
    if abs(zn[kfix] - float(z_fixed)) > 1e-9:
        raise ValueError(f"the fixed node z = {z_fixed} is not one of the nodes {zn.tolist()}")
    labels_all = [distance_node_label(v) for v in zn]
    if len(set(labels_all)) != len(labels_all):
        raise ValueError("node labels collide (nodes closer than 0.01)")
    free = [l for i, l in enumerate(labels_all) if i != kfix]
    hw = float(prior_halfwidth)
    return dict(z_nodes=zn.tolist(), fixed_index=kfix, z_fixed=float(zn[kfix]), labels_all=labels_all, labels=free,
                bounds={l: (-hw, hw) for l in free},
                om0_ref=float(DISTANCE_NODES_REF["Om0"] if om0_ref is None else om0_ref),
                h0_ref=float(DISTANCE_NODES_REF["H0"] if h0_ref is None else h0_ref), prior_halfwidth=hw)


def distance_bins_config(edges, z_fixed=DISTANCE_NODES_DEFAULT_FIXED_Z, om0_ref=None, h0_ref=None,
                         prior_halfwidth=DISTANCE_NODES_PRIOR_HALFWIDTH):
    """Settings of the independent-bin version: bin edges (increasing), one offset per bin relative to mu_ref, the bin that
    contains z_fixed held at 0 (the last bin includes its upper edge). Same reference and prior as the nodes."""
    e = np.asarray(edges, dtype=float)
    if e.ndim != 1 or e.size < 3 or np.any(np.diff(e) <= 0.0) or e[0] < 0.0:
        raise ValueError(f"bin edges must be increasing and non-negative, got {edges!r}")
    kfix = int(np.clip(np.searchsorted(e, float(z_fixed), side="right") - 1, 0, e.size - 2))
    if not (e[0] <= float(z_fixed) <= e[-1]):
        raise ValueError(f"z_fixed = {z_fixed} outside the bins")
    lab = lambda v: f"{float(v):.2f}".replace(".", "p")  # noqa: E731
    labels_all = [f"dmu_bin{lab(e[i])}_{lab(e[i + 1])}" for i in range(e.size - 1)]
    free = [l for i, l in enumerate(labels_all) if i != kfix]
    hw = float(prior_halfwidth)
    return dict(mode="bins", z_nodes=e.tolist(), edges=e.tolist(), fixed_index=kfix, z_fixed=float(z_fixed), labels_all=labels_all,
                labels=free, bounds={l: (-hw, hw) for l in free},
                om0_ref=float(DISTANCE_NODES_REF["Om0"] if om0_ref is None else om0_ref),
                h0_ref=float(DISTANCE_NODES_REF["H0"] if h0_ref is None else h0_ref), prior_halfwidth=hw)


def distance_nodes_from_env():
    """Config of QVC_EIV_DISTANCE_NODES (None when unset or empty). Value "1" = the default node grid, otherwise a
    comma-separated list of node redshifts. QVC_EIV_DISTANCE_NODES_FIXED (default 1.50), QVC_EIV_DISTANCE_NODES_REF_OM0
    (0.3), QVC_EIV_DISTANCE_NODES_REF_H0 (73.6) and QVC_EIV_DISTANCE_NODES_PRIOR (1.5 mag) change the other settings.
    QVC_EIV_DISTANCE_BINS (comma-separated bin edges) selects the independent-bin version instead (same other settings)."""
    import os as _os
    raw = _os.environ.get(DISTANCE_NODES_ENV, "").strip()
    rawb = _os.environ.get("QVC_EIV_DISTANCE_BINS", "").strip()
    env = lambda k, d: float(_os.environ.get(k, "").strip() or d)  # noqa: E731
    if rawb:
        return distance_bins_config(tuple(float(v) for v in rawb.split(",")),
                                    env("QVC_EIV_DISTANCE_NODES_FIXED", DISTANCE_NODES_DEFAULT_FIXED_Z),
                                    env("QVC_EIV_DISTANCE_NODES_REF_OM0", DISTANCE_NODES_REF["Om0"]),
                                    env("QVC_EIV_DISTANCE_NODES_REF_H0", DISTANCE_NODES_REF["H0"]),
                                    env("QVC_EIV_DISTANCE_NODES_PRIOR", DISTANCE_NODES_PRIOR_HALFWIDTH))
    if not raw or raw == "0":
        return None
    zn = DISTANCE_NODES_DEFAULT_Z if raw == "1" else tuple(float(v) for v in raw.split(","))
    return distance_nodes_config(zn, env("QVC_EIV_DISTANCE_NODES_FIXED", DISTANCE_NODES_DEFAULT_FIXED_Z),
                                 env("QVC_EIV_DISTANCE_NODES_REF_OM0", DISTANCE_NODES_REF["Om0"]),
                                 env("QVC_EIV_DISTANCE_NODES_REF_H0", DISTANCE_NODES_REF["H0"]),
                                 env("QVC_EIV_DISTANCE_NODES_PRIOR", DISTANCE_NODES_PRIOR_HALFWIDTH))


def dust_coef_config(A, A_center=None, group=None):
    """Dust-coefficient switch: per-object A (catalog dust correction), A_center (None = 0, the global version) and an
    optional integer group per object (one free c per group)."""
    A = np.asarray(A, dtype=float)
    Ac = np.zeros_like(A) if A_center is None else np.asarray(A_center, dtype=float)
    g = np.zeros(A.size, dtype=np.int64) if group is None else np.asarray(group, dtype=np.int64)
    ng = int(g.max()) + 1
    if g.min() < 0 or np.any(np.bincount(g, minlength=ng) == 0):
        raise ValueError("groups must be 0..n-1 and all non-empty")
    labels = ["eiv_dust_c"] if ng == 1 else [f"eiv_dust_c_g{k}" for k in range(ng)]
    return dict(A=A, A_center=Ac, group=g, labels=labels, bounds={l: (-0.5, 1.5) for l in labels})


OBJ_MODS_PRIOR_SD = dict(a=0.20, b=1.0, h=0.20, gamma=0.03, delta=0.30, r=0.30, kappa=0.30, phi=0.10)


def obj_mods_config(n_obj, group=None, group_alpha=False, group_intercept=False, u_alpha=None, u_beta=None, u_eta=None,
                    s_quad=False, x_m0=None, prior_sd=None, alpha_bounds=(5.0, 20.0), u_em=None, u_cov=None, u_sbar=None):
    """Per-object modifier switch (see the module docstring). group: 0/1 per object (1 = the second group); u_*: one
    predictor per object for alpha (exp), beta (linear), eta (exp); x_m0: predictor added to the intercept (delta x);
    s_quad: gamma ((L - L_pivot) / 2)^2 in the mean of s; u_em: magnitude error scaled by exp(r u); u_cov: (s, t) measurement
    covariance scaled by exp(2 kappa u); u_sbar: phi u added to the mean of s. Labels and prior bounds are returned with the arrays."""
    sd = dict(OBJ_MODS_PRIOR_SD); sd.update(prior_sd or {})
    labels, bounds, arr = [], {}, {}

    def vec(x, name):
        x = np.asarray(x, dtype=float)
        if x.shape != (int(n_obj),) or not np.all(np.isfinite(x)):
            raise ValueError(f"obj_mods {name} must be finite with one value per object")
        return x
    if group_alpha or group_intercept:
        if group is None:
            raise ValueError("group_alpha / group_intercept need group")
        g = vec(group, "group")
        if not np.all((g == 0) | (g == 1)):
            raise ValueError("group must be 0 or 1")
        arr["g1"] = g
        if group_alpha:
            labels.append("alpha_agn_g1"); bounds["alpha_agn_g1"] = tuple(float(v) for v in alpha_bounds)
        if group_intercept:
            labels.append("eiv_dM0_g1"); bounds["eiv_dM0_g1"] = (-1.0, 1.0)
    for key, x, lab in (("u_alpha", u_alpha, "a"), ("u_beta", u_beta, "b"), ("u_eta", u_eta, "h"), ("x_m0", x_m0, "delta"),
                         ("u_em", u_em, "r"), ("u_cov", u_cov, "kappa"), ("u_sbar", u_sbar, "phi")):
        if x is not None:
            arr[key] = vec(x, key); labels.append(f"eiv_mod_{lab}_q"); bounds[f"eiv_mod_{lab}_q"] = (0.0, 1.0)
    if s_quad:
        labels.append("eiv_mod_gamma_q"); bounds["eiv_mod_gamma_q"] = (0.0, 1.0)
    if not labels:
        raise ValueError("obj_mods_config: nothing switched on")
    return dict(labels=labels, bounds=bounds, prior_sd=sd, group_alpha=bool(group_alpha), group_intercept=bool(group_intercept),
                s_quad=bool(s_quad), **arr)


RESPONSE_KEYS = ("a_s", "a_t", "B_ss", "B_st", "B_ts", "B_tt", "k_s", "k_t")


def response_config(n_obj, a_s=0.0, a_t=0.0, B_ss=1.0, B_st=0.0, B_ts=0.0, B_tt=1.0, k_s=1.0, k_t=1.0, x0=(0.0, 0.0)):
    """Per-object measurement response (scalars are broadcast): offsets a, response matrix B, error scales K = diag(k_s, k_t),
    pivot x0 = (s0, t0) in the coordinates of s_obs, t_obs."""
    out = dict(x0=(float(x0[0]), float(x0[1])))
    for k, v in zip(RESPONSE_KEYS, (a_s, a_t, B_ss, B_st, B_ts, B_tt, k_s, k_t)):
        v = np.broadcast_to(np.asarray(v, dtype=float), (int(n_obj),)).copy()
        if not np.all(np.isfinite(v)):
            raise ValueError(f"response {k} must be finite")
        out[k] = v
    if np.any(out["k_s"] <= 0) or np.any(out["k_t"] <= 0):
        raise ValueError("response k_s, k_t must be positive")
    return out


def response_moments(sbar, tbar, P_ss, P_tt, P_st, C_ss, C_tt, C_st, r):
    """Mean and covariance of x_obs = x0 + a + B (x - x0) + e, x ~ N2((sbar, tbar), P), e ~ N2(0, K C K^T); arrays broadcast
    (per-object entries of r and of the covariances along the first axis; extra node axis allowed on sbar, tbar)."""
    s0, t0 = r["x0"]
    col = lambda x: x[:, None] if (np.ndim(x) == 1 and np.ndim(sbar) == 2) else x  # noqa: E731
    bss, bst, bts, btt = (r[k] for k in ("B_ss", "B_st", "B_ts", "B_tt"))
    ds, dt = sbar - s0, tbar - t0
    ms = s0 + col(r["a_s"]) + col(bss) * ds + col(bst) * dt
    mt = t0 + col(r["a_t"]) + col(bts) * ds + col(btt) * dt
    ks, kt = r["k_s"], r["k_t"]
    S_ss = bss * bss * P_ss + 2.0 * bss * bst * P_st + bst * bst * P_tt + ks * ks * C_ss
    S_tt = bts * bts * P_ss + 2.0 * bts * btt * P_st + btt * btt * P_tt + kt * kt * C_tt
    S_st = bss * bts * P_ss + (bss * btt + bst * bts) * P_st + bst * btt * P_tt + ks * kt * C_st
    return ms, mt, S_ss, S_tt, S_st


def gauss_from_quantile(q, sd, xp=np):
    """Centered Gaussian value with standard deviation sd at prior quantile q (q = 0.5 gives exactly 0)."""
    erfinv = jax.scipy.special.erfinv if xp is jnp else __import__("scipy.special", fromlist=["erfinv"]).erfinv
    q = xp.clip(q, 1e-12, 1.0 - 1e-12)
    return sd * np.sqrt(2.0) * erfinv(2.0 * q - 1.0)


def distance_nodes_interp(z, cfg):
    """(interval index k, fraction f) of each redshift for D(z) = (1 - f) D[k] + f D[k + 1], linear in ln(1 + z).
    Redshifts outside the node range are refused (no extrapolation). Bins mode: (bin index, 0)."""
    z = np.asarray(z, dtype=float)
    zn = np.asarray(cfg["z_nodes"], dtype=float)
    if np.any(z < zn[0] - 1e-9) or np.any(z > zn[-1] + 1e-9):
        raise ValueError(f"redshifts outside the node range [{zn[0]}, {zn[-1]}]: min {z.min()}, max {z.max()}")
    if cfg.get("mode") == "bins":
        k = np.clip(np.searchsorted(zn, z, side="right") - 1, 0, zn.size - 2)
        return k.astype(np.int64), np.zeros(z.size)
    x, xn = np.log1p(np.clip(z, zn[0], zn[-1])), np.log1p(zn)
    k = np.clip(np.searchsorted(xn, x, side="right") - 1, 0, zn.size - 2)
    f = (x - xn[k]) / (xn[k + 1] - xn[k])
    return k.astype(np.int64), np.clip(f, 0.0, 1.0)


def _grid_cast(grid, dtype):
    g = J.DistanceGrid.__new__(J.DistanceGrid)
    g.edges = grid.edges.astype(dtype)
    g.gl_nodes = grid.gl_nodes.astype(dtype)
    g.gl_weights = grid.gl_weights.astype(dtype)
    g.k = grid.k
    g.t = grid.t.astype(dtype)
    g.step = grid.step
    return g


BEND_PARAM = "eiv_bend"
BEND_BOUNDS = (-0.85, 0.85)


def relation_meta(meta, relation):
    """Extend prepared straight-model metadata without altering the input files."""
    if BEND_PARAM in meta["labels"] or BEND_PARAM in meta["bounds"] or BEND_PARAM in meta.get("fixed", {}):
        raise ValueError("Expected straight input metadata without eiv_bend")
    if relation == "straight":
        return meta
    if relation != "logcosh":
        raise ValueError(f"Unknown AGN relation {relation!r}")
    return dict(meta, labels=[*meta["labels"], BEND_PARAM],
                bounds={**meta["bounds"], BEND_PARAM: list(BEND_BOUNDS)})


class BatchedLogL:
    def __init__(self, static, cosmo_model, labels, fixed=None, *, early_de_guard=False, precision="f64",
                 chunk=None, selection=None, sel_gh=None, sel_lmode="moment", sel_quad=None, sel_numerator=None,
                 sel_block=None, distance_nodes=None, dust_coef=None, tau_matt=None, robust=None, obj_mods=None,
                 response=None):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.ref = J.EivJaxLikelihood(static, cosmo_model, early_de_guard=early_de_guard)
        self.cosmo_model = cosmo_model
        self.early_de_guard = bool(early_de_guard)
        self.labels = list(labels)
        self.fixed = dict(fixed or {})
        if "log_f" in self.labels or "log_f" in self.fixed:
            raise ValueError("The latent-lf model has no magnitude scatter parameter log_f")
        self.logcosh = BEND_PARAM in self.labels or BEND_PARAM in self.fixed
        if self.labels.count(BEND_PARAM) + int(BEND_PARAM in self.fixed) > 1:
            raise ValueError("Specify eiv_bend only once")
        if BEND_PARAM in self.fixed and not abs(self.fixed[BEND_PARAM]) < 1:
            raise ValueError("Monotonicity requires |eiv_bend| < 1")
        self.precision = precision
        self.chunk = chunk
        vd = jnp.float32 if precision == "f32" else jnp.float64  # per-object vectors
        bd = jnp.float64 if precision == "f64" else jnp.float32  # N x nodes bulk
        self.vd, self.bd = vd, bd
        ref = self.ref
        s = {k: jnp.asarray(v) for k, v in static.items()}
        self.n_obj = ref.n_obj
        self.grid = _grid_cast(ref.grid, vd)
        self.v = {k: s[k].astype(vd) for k in ("z", "z_lo", "z_hi", "has_z_err", "m", "m_err2")}
        # centered table coordinate, formed in float64 then cast
        self.a_tab = ref.a_tab.astype(bd)
        self.b = {k: s[k].astype(bd) for k in ("s_obs", "t_obs", "var_s", "var_t", "cov_st", "zeta", "row_f")}
        self.row_j = s["row_j"].astype(jnp.int32)
        self.table = s["lnpsi_table"].astype(bd)
        self.g = ref.g.astype(bd)
        self.lnw = ref.lnw.astype(bd)
        self.inv_du = ref.inv_du
        if ref.interp_grid is not None:
            raise ValueError("only distance_mode='exact' is supported")
        self.dust = None
        if dust_coef is not None:
            if np.asarray(dust_coef["A"]).size != self.n_obj:
                raise ValueError("dust_coef arrays must match the sample")
            self.dust = dict(labels=list(dust_coef["labels"]), dA=jnp.asarray(np.asarray(dust_coef["A"]) - np.asarray(dust_coef["A_center"]), dtype=vd),
                             group=jnp.asarray(dust_coef["group"], dtype=jnp.int32))
        self.tau_matt = None
        if tau_matt is not None:
            if selection is not None:
                raise ValueError("tau_matt is not implemented with the selection term")
            self.tau_matt = jnp.asarray(s["m_att"] - float(tau_matt["m_p"]), dtype=bd)
        self.robust = None
        if robust is not None:
            self.robust = dict(q=jnp.asarray(robust["q"], dtype=vd), scale=float(robust["scale"]))
        self.mods = None
        if obj_mods is not None:
            if selection is not None:
                raise ValueError("obj_mods is not implemented with the selection term")
            missing = [l for l in obj_mods["labels"] if l not in self.labels and l not in self.fixed]
            if missing:
                raise ValueError(f"obj_mods labels neither sampled nor fixed: {missing}")
            self.mods = dict(obj_mods)
            for k in ("g1", "u_alpha", "u_beta", "u_eta", "x_m0", "u_em", "u_cov", "u_sbar"):
                if k in self.mods:
                    if np.asarray(self.mods[k]).size != self.n_obj:
                        raise ValueError("obj_mods arrays must match the sample")
                    self.mods[k] = jnp.asarray(self.mods[k], dtype=vd)
        self.resp = None
        if response is not None:
            if selection is not None:
                raise ValueError("response is not implemented with the selection term")
            if any(np.asarray(response[k]).size != self.n_obj for k in RESPONSE_KEYS):
                raise ValueError("response arrays must match the sample")
            self.resp = {k: jnp.asarray(response[k], dtype=bd) for k in RESPONSE_KEYS}
            self.resp["x0"] = tuple(float(v) for v in response["x0"])
        self.dnodes = None
        if distance_nodes is not None:
            cfg = dict(distance_nodes)
            if cosmo_model != "FlatLambdaCDM":
                raise ValueError("distance nodes use a flat LambdaCDM reference; cosmo_model must be FlatLambdaCDM")
            bad = [l for l in ("Om0", "w0", "wa") if l in self.labels]
            if bad:
                raise ValueError(f"distance nodes replace the cosmology: {bad} must not be sampled")
            missing = [l for l in cfg["labels"] if l not in self.labels and l not in self.fixed]
            if missing:
                raise ValueError(f"distance-node labels neither sampled nor fixed: {missing}")
            rp = {"Om0": jnp.asarray(cfg["om0_ref"]), "H0": jnp.asarray(cfg["h0_ref"])}
            mu_r, sl_r, smz_r = (np.asarray(v, dtype=np.float64) for v in ref.distance_terms(rp))
            k, f = distance_nodes_interp(s["z"], cfg)
            self.dnodes = dict(cfg=cfg, mu_ref=jnp.asarray(mu_r, dtype=vd), sigma_lens=jnp.asarray(sl_r, dtype=vd),
                               sigma_mu_z=jnp.asarray(smz_r, dtype=vd), k=jnp.asarray(k, dtype=jnp.int32),
                               f=jnp.asarray(f, dtype=vd))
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

    def node_values(self, p):
        """D at all node redshifts (the fixed node 0), from the parameter dict p."""
        cfg = self.dnodes["cfg"]
        z0 = jnp.zeros((), dtype=self.vd)
        return jnp.stack([z0 if i == cfg["fixed_index"] else jnp.asarray(p[l], dtype=self.vd)
                          for i, l in enumerate(cfg["labels_all"])])

    def distance_offset(self, p):
        """D(z_i) per object (distance-node mode only)."""
        dn = self.dnodes
        d = self.node_values(p)
        if dn["cfg"].get("mode") == "bins":
            return d[dn["k"]]
        return (1.0 - dn["f"]) * d[dn["k"]] + dn["f"] * d[dn["k"] + 1]

    def mod_values(self, p):
        """Physical values of the obj_mods coefficients (a, b, h, gamma, delta; absent ones omitted)."""
        md = self.mods
        out = {}
        for lab in ("a", "b", "h", "gamma", "delta", "r", "kappa", "phi"):
            key = f"eiv_mod_{lab}_q"
            if key in md["labels"]:
                out[lab] = gauss_from_quantile(jnp.asarray(p[key], dtype=self.vd), md["prior_sd"][lab], xp=jnp)
        return out

    def _distance_terms(self, p):
        if self.dnodes is not None:
            dn = self.dnodes
            return dn["mu_ref"] + self.distance_offset(p), dn["sigma_lens"], dn["sigma_mu_z"]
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

    def node_terms(self, theta):
        """Per-object, per-node terms of the likelihood at theta: lnprior (N, nodes; unnormalized ln of h_ij), the conditional
        mean (sbar, tbar) of the observed (s, t) and its covariance (s_ss, s_tt, s_st per object), after every switch, plus
        what the selection term needs. Used by per_object and by catalog-level simulations."""
        vd, bd = self.vd, self.bd
        p = self._params(theta.astype(vd))
        mu, sigma_lens, sigma_mu_z = self._distance_terms(p)
        M0, alpha, beta = p["M0_agn"], p["alpha_agn"], p["beta_agn"]
        eta2 = jnp.exp(2.0 * p[E.EIV_LOG_ETA_PARAM])
        gamma = None
        mv = {}
        if self.mods is not None:  # per-object alpha, beta, eta, M0 (vectors); scalars stay scalars when unused
            md, mv = self.mods, self.mod_values(p)
            if md["group_alpha"]:
                alpha = alpha + (jnp.asarray(p["alpha_agn_g1"], dtype=vd) - alpha) * md["g1"]
            if md["group_intercept"]:
                M0 = M0 + jnp.asarray(p["eiv_dM0_g1"], dtype=vd) * md["g1"]
            if "a" in mv:
                alpha = alpha * jnp.exp(mv["a"] * md["u_alpha"])
            if "b" in mv:
                beta = beta + mv["b"] * md["u_beta"]
            if "h" in mv:
                eta2 = eta2 * jnp.exp(2.0 * mv["h"] * md["u_eta"])
            if "delta" in mv:
                M0 = M0 + mv["delta"] * md["x_m0"]
            gamma = mv.get("gamma")
        st2 = jnp.exp(2.0 * p[E.EIV_LOG_TAU_STD_PARAM])
        k2 = jnp.exp(2.0 * p.get(E.EIV_LOG_ERR_SCALE_PARAM, 0.0))
        tau0 = p[E.EIV_TAU0_PARAM]
        tau_l = p[E.EIV_TAU_LUM_PARAM]
        tau_z = p[E.EIV_TAU_Z_PARAM] if self.ref.tau_z_fixed is None else self.ref.tau_z_fixed
        v = self.v
        m_err2 = v["m_err2"]
        if "r" in mv:
            m_err2 = m_err2 * jnp.exp(2.0 * mv["r"] * self.mods["u_em"])
        v_mag = m_err2 + sigma_lens ** 2 + sigma_mu_z ** 2
        m_fit = v["m"]
        if self.dust is not None:
            c = jnp.stack([jnp.asarray(p[l], dtype=vd) for l in self.dust["labels"]])
            m_fit = m_fit + (1.0 - c[self.dust["group"]]) * self.dust["dA"]
        if self.robust is not None:
            u = jnp.clip(jnp.asarray(p["eiv_rob_u"], dtype=vd), 0.0, 1.0 - 1e-12)
            lam = self.robust["scale"] * jnp.sqrt(2.0) * jax.scipy.special.erfinv(u)
            v_mag = v_mag + lam ** 2 * self.robust["q"]
        dm_obs = m_fit - mu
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
        if self.tau_matt is None:
            tbar = tau0_b + tau_l_b * (cP[:, None] + offs) + (tau_z_b * b["zeta"])[:, None]
        else:
            tbar = (tau0_b + tau_l_b * self.tau_matt + tau_z_b * b["zeta"])[:, None] + 0.0 * offs
        col = lambda x: x[:, None] if jnp.ndim(x) == 1 else x  # noqa: E731
        sbar = (cM[:, None] + offs - col(beta_b) * tbar) / col(alpha_b)
        if self.logcosh:
            # The transition is one magnitude wide at the fixed luminosity pivot.
            d = cP[:, None] + offs
            bend = jnp.asarray(p[BEND_PARAM], dtype=bd)
            sbar = sbar + bend * (jnp.logaddexp(d, -d) - np.log(2.0)) / col(alpha_b)
        if gamma is not None:
            sbar = sbar + jnp.asarray(gamma, dtype=bd) * (0.5 * (cP[:, None] + offs)) ** 2
        if "phi" in mv:
            sbar = sbar + (mv["phi"] * self.mods["u_sbar"]).astype(bd)[:, None]
        kc = k2_b
        if "kappa" in mv:
            kc = k2_b * jnp.exp(2.0 * mv["kappa"] * self.mods["u_cov"]).astype(bd)
        ratio = beta_b / alpha_b
        if self.resp is None:
            s_ss = ratio * ratio * st2_b + eta2_b + kc * b["var_s"]
            s_tt = st2_b + kc * b["var_t"]
            s_st = -ratio * st2_b + kc * b["cov_st"]
        else:
            P_ss = ratio * ratio * st2_b + eta2_b
            sbar, tbar, s_ss, s_tt, s_st = response_moments(
                sbar, tbar, P_ss, st2_b + 0.0 * P_ss, -ratio * st2_b + 0.0 * P_ss, kc * b["var_s"], kc * b["var_t"],
                kc * b["cov_st"], self.resp)
        return dict(lnprior=lnprior, sbar=sbar, tbar=tbar, s_ss=s_ss, s_tt=s_tt, s_st=s_st, offs=offs, cM=cM, cP=cP,
                    alpha=alpha, alpha_b=alpha_b, beta_b=beta_b, tau0_b=tau0_b, tau_l_b=tau_l_b, tau_z_b=tau_z_b, st2_b=st2_b,
                    eta2_b=eta2_b, k2_b=k2_b, p=p)

    def per_object(self, theta):
        """Per-object ln p (dtype bd) and the validity flag, for one parameter point theta (ndim,)."""
        t = self.node_terms(theta)
        lnprior, sbar, tbar, s_ss, s_tt, s_st = (t[k] for k in ("lnprior", "sbar", "tbar", "s_ss", "s_tt", "s_st"))
        offs, cM, cP, alpha, p = t["offs"], t["cM"], t["cP"], t["alpha"], t["p"]
        alpha_b, beta_b, tau0_b, tau_l_b, tau_z_b, st2_b, eta2_b, k2_b = (t[k] for k in (
            "alpha_b", "beta_b", "tau0_b", "tau_l_b", "tau_z_b", "st2_b", "eta2_b", "k2_b"))
        b = self.b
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
                                        eta2_b, k2_b, means=(sbar, tbar) if self.logcosh else None)
        valid = det_ok & jnp.all(jnp.isfinite(alpha)) & jnp.all(jnp.abs(alpha) >= 1e-3)
        if self.logcosh:
            valid = valid & (jnp.abs(p[BEND_PARAM]) < 1)
        if self.cosmo_model == "Flatw0waCDM" and self.early_de_guard:
            valid = valid & (p["w0"] + p["wa"] < 0.0)
        return ll, valid

    # ------------------------------------------------------------------
    def _sel_blocked(self, lnprior, lnx, offs, cM, cP, alpha, beta, tau0, tau_l, tau_z, st2, eta2, k2, means=None):
        """Per-object selection terms (numerator - ln P(sel)), evaluated over blocks of objects with lax.map so that
        the GPU memory stays bounded (block size QVC_EIV_SEL_BLOCK, default 1024)."""
        b = self.b
        pad, blk, nb = self.sel_pad, self.sel_block, self.sel_nb
        r64 = self.ref.v  # float64 per-object inputs (C can be nearly singular: its 2 x 2 algebra needs float64)
        per = dict(lnprior=lnprior, lnx=lnx, offs=offs, cM=cM, cP=cP, zeta=r64["zeta"], s_obs=r64["s_obs"],
                   t_obs=r64["t_obs"], var_s=r64["var_s"], var_t=r64["var_t"], cov_st=r64["cov_st"])
        if means is not None:
            per["sbar"], per["tbar"] = means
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
            # P <= 1, so the integral is at most 1: a positive value can only be quadrature error
            return jnp.minimum(logsumexp(a.reshape(a.shape[:-2] + (-1,)), axis=-1), 0.0)
        l11, l21, l22 = E._chol2(jnp, c_ss, c_tt, c_st)
        ex = (Ellipsis, None, None)
        s = ms[ex] + jnp.asarray(l11)[ex] * g[:, None]
        t = mt[ex] + jnp.asarray(l21)[ex] * g[:, None] + jnp.asarray(l22)[ex] * g[None, :]
        a = self._sel_interp(s, t) + q["lnw2"]
        return jnp.minimum(logsumexp(a.reshape(a.shape[:-2] + (-1,)), axis=-1), 0.0)

    def _selection_mixture(self, lnq, s, t, ss, tt, st, start=None):
        """Integrate the curved means or match both moments of their Gaussian mixture."""
        if self.sel["lmode"] == "nodes":
            col = lambda v: v[:, None] if jnp.ndim(v) else v
            if start is not None:
                start = tuple(col(v) for v in start)
            return logsumexp(lnq + self._sel_gh(s, t, col(ss), col(tt), col(st), start=start), axis=1)
        q = jnp.exp(lnq)
        def avg(x):
            return jnp.sum(q * x, axis=1)
        sm, tm = avg(s), avg(t)
        ds, dt = s - sm[:, None], t - tm[:, None]
        return self._sel_gh(sm, tm, ss + avg(ds * ds), tt + avg(dt * dt), st + avg(ds * dt), start=start)

    def _log_p_sel(self, lnprior, offs, cM, cP, alpha, beta, tau0, tau_l, tau_z, st2, eta2):
        """Per-object ln P(sel | m, z) (as hubble_eiv_lf.eiv_selection_log_prob), bulk dtype.
        L - M0 = cM + offs, L - L_pivot = cP + offs."""
        b = self._ob
        ratio = beta / alpha
        c_ss = ratio * ratio * st2 + eta2
        c_tt = st2
        c_st = -ratio * st2
        lnq = lnprior - logsumexp(lnprior, axis=1, keepdims=True)
        if self.logcosh:
            return self._selection_mixture(lnq, b["sbar"], b["tbar"], c_ss, c_tt, c_st,
                                           start=(b["s_obs"], b["t_obs"]))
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
        if self.logcosh:
            mus = A11[:, None] * b["sbar"] + A12[:, None] * b["tbar"] + bs[:, None]
            mut = A21[:, None] * b["sbar"] + A22[:, None] * b["tbar"] + bt[:, None]
            return self._selection_mixture(lnq, mus, mut, S_ss, S_tt, S_st)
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
        if self.dnodes is not None:
            mu, sigma_lens, sigma_mu_z = (jnp.asarray(v, dtype=jnp.float64) for v in self._distance_terms(params))
        else:
            mu, sigma_lens, sigma_mu_z = p.distance_terms(params)
        s = p.v
        v_mag = s["m_err2"] + sigma_lens ** 2 + sigma_mu_z ** 2
        offs = jnp.sqrt(v_mag)[:, None] * p.g[None, :]
        lnprior = p.lnw[None, :] + p._interp(p.a_tab[:, None] + offs * p.inv_du)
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
