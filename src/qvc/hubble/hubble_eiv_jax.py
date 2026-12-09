"""JAX port of the latent-lf errors-in-variables AGN likelihood (``--eiv-mode latent-lf``).

Same model and numerical recipe as :func:`qvc.hubble.hubble_eiv_lf.eiv_lf_conditional` and
:func:`qvc.hubble.hubble_eiv_lf.eiv_distance_terms` (K-node Gauss-Hermite quadrature around m - mu(z),
bilinear interpolation of the float32 ln psi(z, u) table, the same clipping), written in jax.numpy so that
the log-likelihood can be jit-compiled and run on a GPU by the optional nested slice sampler
(:mod:`qvc.hubble.hubble_nss`).  This module is imported only when that sampler is selected; it enables
JAX's 64-bit mode on import.

The static per-object arrays are built with the numpy likelihood's own input builder
(:func:`qvc.hubble.hubble_eiv_lf._eiv_inputs` with mu = 0), so the sample, the pivots, the
luminosity-function table and its row weights are exactly those of the numpy likelihood.

Precision (``precision``):

* ``"float64"``: everything in float64.  Agrees with the numpy likelihood to rounding when both use the same
  distances (tested to 1e-8 in the total ln L).
* ``"mixed"``: every per-object quantity is float64: distances, m - mu, the magnitude variance, the 2x2
  covariance of the regressors given L with its log-determinant, and the regressor residuals, written as
  linear functions of the quadrature offset (L = m - mu + offset), so that the quantities that cancel are
  formed in float64.  Only the large objects x quadrature-nodes arrays (table interpolation, offsets times the
  residual slopes, the quadratic form and the two log-sum-exps) are float32; the per-object results and their
  sum are float64.  The error of the total is float32 rounding and grows with the number of objects: measured
  on synthetic samples over parameter points near the truth, standard deviation about 2e-5 for 1,500 objects
  and 3e-4 (largest 8e-4) for 21,000.  Mixed precision is meant for GPUs, where float32 arithmetic is several
  times faster than float64.

Distances: flat LambdaCDM / wCDM / w0waCDM without radiation (astropy's default Tcmb0 = 0 used by the fit).
``distance_mode="exact"`` (default): the comoving distance is the integral of 1/E(z) on a fixed grid
(8-point Gauss-Legendre per 0.01 interval, cumulated), evaluated at each redshift by cubic Hermite
interpolation with the exact derivative 1/E at the grid nodes (|Delta mu| < 1e-6 mag against astropy, tested).
``distance_mode="numpy_grid"``: the numpy likelihood's recipe (grid of step 0.002, linear interpolation), for
comparisons at the level of rounding.  The early-dark-energy guard (w0 + wa >= 0 rejected, Flatw0waCDM only, as
in ``hubble_likelihood.log_likelihood``) is an argument.
"""

from __future__ import annotations

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.scipy.special import logsumexp  # noqa: E402

from qvc.hubble import hubble_eiv_lf as E  # noqa: E402

C_KMS = 299792.458  # astropy.constants.c in km/s
COSMO_MODELS = ("FlatLambdaCDM", "FlatwCDM", "Flatw0waCDM")
PRECISIONS = ("float64", "mixed")
DISTANCE_MODES = ("exact", "numpy_grid")
DISTANCE_GRID_STEP = 0.01
_GL_NODES = 8
_LOG_2PI = float(np.log(2.0 * np.pi))
# Same lensing-scatter constants as hubble_eiv_lf.eiv_distance_terms' defaults.
LENS_AMP = 0.06
LENS_Z_REF = 1.0
LENS_POWER = 1.5


# ---------------------------------------------------------------------------
# Cosmology
# ---------------------------------------------------------------------------
def inv_efunc(z, cosmo_model, Om0, w0=-1.0, wa=0.0):
    """1/E(z) of the flat models (no radiation), as astropy's inv_efunc."""
    zp1 = 1.0 + z
    if cosmo_model == "FlatLambdaCDM":
        de = jnp.ones_like(z)
    elif cosmo_model == "FlatwCDM":
        de = jnp.exp(3.0 * (1.0 + w0) * jnp.log1p(z))
    elif cosmo_model == "Flatw0waCDM":
        de = jnp.exp(3.0 * (1.0 + w0 + wa) * jnp.log1p(z) - 3.0 * wa * z / zp1)
    else:
        raise ValueError(f"cosmo_model must be one of {COSMO_MODELS}, got {cosmo_model!r}.")
    return 1.0 / jnp.sqrt(Om0 * zp1**3 + (1.0 - Om0) * de)


class DistanceGrid:
    """Static quadrature layout for the comoving distance at a fixed set of redshifts.

    ``comoving(f)`` returns int_0^z f(z') dz' at every requested z for a callable f (1/E), by
    Gauss-Legendre integration over the grid intervals, cumulative sum, and cubic Hermite
    interpolation inside the last interval using f at the two grid nodes as the exact derivatives.
    """

    def __init__(self, z_eval, *, step=DISTANCE_GRID_STEP, n_gl=_GL_NODES):
        z_eval = np.asarray(z_eval, dtype=float)
        if np.any(~np.isfinite(z_eval)) or np.any(z_eval < 0.0):
            raise ValueError("DistanceGrid needs finite non-negative redshifts.")
        n_int = int(np.ceil(float(z_eval.max()) / step)) + 1
        edges = np.arange(n_int + 1) * step
        x, w = np.polynomial.legendre.leggauss(int(n_gl))
        half = 0.5 * step
        mid = 0.5 * (edges[:-1] + edges[1:])
        self.edges = jnp.asarray(edges)
        self.gl_nodes = jnp.asarray(mid[:, None] + half * x[None, :])
        self.gl_weights = jnp.asarray(half * w)
        k = np.clip(np.floor(z_eval / step).astype(np.int64), 0, n_int - 1)
        t = (z_eval - edges[k]) / step
        self.k = jnp.asarray(k)
        self.t = jnp.asarray(t)
        self.step = float(step)

    def comoving(self, f):
        per_int = jnp.sum(f(self.gl_nodes) * self.gl_weights[None, :], axis=1)
        cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(per_int)])
        fe = f(self.edges)
        k, t, h = self.k, self.t, self.step
        y0, y1 = cum[k], cum[k + 1]
        d0, d1 = fe[k] * h, fe[k + 1] * h
        t2, t3 = t * t, t * t * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        return h00 * y0 + h10 * d0 + h01 * y1 + h11 * d1


def distmod_from_dc(z, dc_mpc):
    return 5.0 * jnp.log10((1.0 + z) * dc_mpc) + 25.0


def jax_distmod(z, cosmo_model, H0, Om0, w0=-1.0, wa=0.0):
    """Distance modulus at the redshifts ``z`` (numpy array, static) for one parameter point."""
    z = np.asarray(z, dtype=float)
    grid = DistanceGrid(z)
    dc = grid.comoving(lambda zz: inv_efunc(zz, cosmo_model, Om0, w0, wa)) * (C_KMS / H0)
    return distmod_from_dc(jnp.asarray(z), dc)


# ---------------------------------------------------------------------------
# Static inputs
# ---------------------------------------------------------------------------
def eiv_static_inputs(agn_data, pivots):
    """Per-object arrays of the latent-lf likelihood that do not depend on the parameters (numpy, float64).

    Built with the numpy likelihood's own :func:`qvc.hubble.hubble_eiv_lf._eiv_inputs` (mu = 0), so
    selection, pivots, table, row weights and the redshift variable zeta of the tau_z term cannot drift from
    the numpy path.
    """
    z = np.asarray(agn_data["z"], dtype=float)
    z_err = np.asarray(agn_data["z_err"], dtype=float)
    zeros = np.zeros(z.size)
    inp = E._eiv_inputs({}, agn_data, mu_cosmo=zeros, sigma_lens=zeros, sigma_mu_z=zeros, pivots=pivots)
    m_err = np.asarray(agn_data["apparent_mag_2500_err"], dtype=float)
    j, fz = inp["lnpsi_rows"]
    has_err = np.isfinite(z_err) & (z_err > 0.0)
    err = np.where(has_err, z_err, 0.0)
    z_lo = np.maximum(z - err, 1e-8)
    z_hi = np.maximum(z + err, z_lo + 1e-8)
    return dict(
        z=z,
        z_lo=z_lo,
        z_hi=z_hi,
        has_z_err=has_err.astype(float),
        m=np.asarray(inp["dm_obs"], dtype=float),  # m - 0
        m_err2=m_err**2,
        m_att=np.asarray(inp["m_att"], dtype=float),
        s_obs=np.asarray(inp["s_obs"], dtype=float),
        t_obs=np.asarray(inp["t_obs"], dtype=float),
        var_s=np.asarray(inp["var_s"], dtype=float),
        var_t=np.asarray(inp["var_t"], dtype=float),
        cov_st=np.asarray(inp["cov_st"], dtype=float),
        zeta=np.asarray(inp["zeta"], dtype=float),
        lnpsi_table=np.asarray(inp["lnpsi_table"]).astype(float),
        row_j=np.asarray(j, dtype=np.int64),
        row_f=np.asarray(fz, dtype=float),
        u0=float(inp["u0"]),
        du=float(inp["du"]),
    )


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
class EivJaxLikelihood:
    """Jit-able latent-lf log-likelihood (AGN-only term) for one data set and one cosmology model.

    ``loglike(params)`` takes a dict of scalars with the labels of ``get_model_params`` (M0_agn, alpha_agn,
    beta_agn, H0, Om0, [w0, [wa]], eiv_log_eta, eiv_tau0, eiv_tau_lum, eiv_log_tau_std, [eiv_tau_z],
    [eiv_log_err_scale]) and returns the sum over objects of ln p(x_obs | m, z) (float64), -inf where the
    numpy code returns -inf inside the prior box (|alpha| < 1e-3, early-DE guard, non-positive-definite
    covariance).  Prior bounds are not checked here (the sampler keeps the points inside the box).

    As in the numpy likelihood, there is no magnitude scatter term (sigma_M), and the redshift term tau_z of
    the mean log timescale follows ``QVC_EIV_TAU_Z_FIXED`` (read at construction from
    ``hubble_eiv_lf.EIV_TAU_Z_FIXED``): fixed at 0 by default, fixed at a number, or sampled
    (``eiv_tau_z`` in ``params``) when it is ``free``.
    """

    def __init__(
        self,
        static,
        cosmo_model,
        *,
        early_de_guard=False,
        n_nodes=E.EIV_DEFAULT_NODES,
        precision="float64",
        distance_mode="exact",
    ):
        if cosmo_model not in COSMO_MODELS:
            raise ValueError(f"cosmo_model must be one of {COSMO_MODELS}, got {cosmo_model!r}.")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}.")
        if distance_mode not in DISTANCE_MODES:
            raise ValueError(f"distance_mode must be one of {DISTANCE_MODES}, got {distance_mode!r}.")
        self.cosmo_model = cosmo_model
        self.early_de_guard = bool(early_de_guard)
        self.precision = precision
        self.distance_mode = distance_mode
        self.tau_z_fixed = E.EIV_TAU_Z_FIXED  # None: eiv_tau_z is a parameter
        bd = jnp.float64 if precision == "float64" else jnp.float32  # objects x nodes bulk
        self.bd = bd
        g, lnw = E._gh_nodes(n_nodes)
        self.n_obj = int(np.asarray(static["z"]).size)
        z_all = np.concatenate([static["z"], static["z_lo"], static["z_hi"], [LENS_Z_REF]])
        if distance_mode == "exact":
            self.grid = DistanceGrid(z_all)
            self.interp_grid = None
        else:
            lo = max(1e-8, min(float(np.min(static["z_lo"])), LENS_Z_REF))
            hi = max(float(np.max(static["z_hi"])), LENS_Z_REF)
            n = int(np.ceil((hi - lo) / E.EIV_DISTANCE_GRID_STEP)) + 2
            nodes = np.linspace(lo, hi, n)
            self.grid = DistanceGrid(nodes)
            self.interp_grid = (jnp.asarray(nodes), jnp.asarray(z_all))
        # per-object vectors: float64
        self.v = {k: jnp.asarray(np.asarray(static[k], dtype=float)) for k in
                  ("z", "z_lo", "z_hi", "has_z_err", "m", "m_err2", "s_obs", "t_obs", "var_s", "var_t", "cov_st", "zeta")}
        u0, du = float(static["u0"]), float(static["du"])
        # table coordinate of m_att formed in float64, then cast
        self.a_tab = jnp.asarray((np.asarray(static["m_att"], dtype=float) - u0) / du, dtype=bd)
        self.inv_du = 1.0 / du
        self.b = {k: jnp.asarray(np.asarray(static[k], dtype=float), dtype=bd) for k in
                  ("row_f",)}
        self.row_j = jnp.asarray(np.asarray(static["row_j"]), dtype=jnp.int32)
        self.table = jnp.asarray(np.asarray(static["lnpsi_table"], dtype=float), dtype=bd)
        self.g = jnp.asarray(g, dtype=bd)
        self.lnw = jnp.asarray(lnw, dtype=bd)

    # -- pieces -------------------------------------------------------------
    def distance_terms(self, params):
        """mu(z), sigma_lens(z), sigma_mu_z(z) (float64) as hubble_eiv_lf.eiv_distance_terms."""
        n = self.n_obj
        w0 = params.get("w0", -1.0)
        wa = params.get("wa", 0.0)
        dc = self.grid.comoving(lambda zz: inv_efunc(zz, self.cosmo_model, params["Om0"], w0, wa))
        dc = dc * (C_KMS / params["H0"])
        if self.interp_grid is not None:
            dc = jnp.interp(self.interp_grid[1], self.interp_grid[0], dc)
        dc_z, dc_lo, dc_hi, dc_ref = dc[:n], dc[n: 2 * n], dc[2 * n: 3 * n], dc[3 * n]
        v = self.v
        mu = distmod_from_dc(v["z"], dc_z)
        ratio = jnp.clip(dc_z / dc_ref, 0.0, None)
        sigma_lens = LENS_AMP * ratio**LENS_POWER
        mu_lo = distmod_from_dc(v["z_lo"], dc_lo)
        mu_hi = distmod_from_dc(v["z_hi"], dc_hi)
        sigma_mu_z = jnp.where(v["has_z_err"] > 0.0, 0.5 * jnp.abs(mu_hi - mu_lo), 0.0)
        return mu, sigma_lens, sigma_mu_z

    def _interp(self, pos):
        """Bilinear interpolation as hubble_eiv_lf._interp_rows with rows=(j, f); pos in table units."""
        nrow, nu = self.table.shape
        pos = jnp.clip(pos, 0.0, nu - 1.000001)
        k = jnp.minimum(jax.lax.stop_gradient(jnp.floor(pos)).astype(jnp.int32), nu - 2)
        fu = pos - k
        j0 = self.row_j[:, None]
        j1 = jnp.minimum(self.row_j + 1, nrow - 1)[:, None]
        t = self.table
        a0, b0, a1, b1 = t[j0, k], t[j0, k + 1], t[j1, k], t[j1, k + 1]
        v0 = a0 + fu * (b0 - a0)
        v1 = a1 + fu * (b1 - a1)
        return v0 + self.b["row_f"][:, None] * (v1 - v0)

    def per_object_from_distances(self, params, mu, sigma_lens, sigma_mu_z):
        """Per-object ln p(x_obs | m, z) (float64) and the validity flag, given the distance terms."""
        bd = self.bd
        M0 = params["M0_agn"]
        alpha = params["alpha_agn"]
        beta = params["beta_agn"]
        eta2 = jnp.exp(2.0 * params[E.EIV_LOG_ETA_PARAM])
        st2 = jnp.exp(2.0 * params[E.EIV_LOG_TAU_STD_PARAM])
        k2 = jnp.exp(2.0 * params.get(E.EIV_LOG_ERR_SCALE_PARAM, 0.0))
        tau0 = params[E.EIV_TAU0_PARAM]
        tau_l = params[E.EIV_TAU_LUM_PARAM]
        v = self.v
        if self.tau_z_fixed is None:
            tau_z = params[E.EIV_TAU_Z_PARAM]
        else:
            tau_z = self.tau_z_fixed
        v_mag = v["m_err2"] + sigma_lens**2 + sigma_mu_z**2
        dm_obs = v["m"] - mu
        sd = jnp.sqrt(v_mag).astype(bd)
        # Per-object terms in float64: the 2x2 covariance of (s, t) given L, its log-determinant, and the
        # residuals written as linear functions of the quadrature offset (L = dm_obs + offs).  With the
        # factorization p(t) p(s | t), quad = rt^2 / s_tt + rc^2 / v_cond, rc = rs - (s_st / s_tt) rt.
        ratio = beta / alpha
        s_ss = ratio * ratio * st2 + eta2 + k2 * v["var_s"]
        s_tt = st2 + k2 * v["var_t"]
        s_st = -ratio * st2 + k2 * v["cov_st"]
        det = s_ss * s_tt - s_st * s_st
        det_ok = jnp.all(det > 0.0)
        det_safe = jnp.where(det > 0.0, det, 1.0)
        c_st = s_st / s_tt
        ln_norm = -0.5 * jnp.log(det_safe) - _LOG_2PI
        tbar0 = tau0 + tau_l * (dm_obs - E.EIV_TAU_LUM_PIVOT) + tau_z * v["zeta"]  # tbar at offs = 0
        rt0 = v["t_obs"] - tbar0  # rt = rt0 - tau_l offs
        rs0 = v["s_obs"] - (dm_obs - M0 - beta * tbar0) / alpha  # rs = rs0 + (ratio tau_l - 1 / alpha) offs
        rc0 = rs0 - c_st * rt0
        rc1 = ratio * tau_l - 1.0 / alpha + c_st * tau_l
        # objects x nodes bulk (float32 in mixed precision)
        offs = sd[:, None] * self.g[None, :]
        lnprior = self.lnw[None, :] + self._interp(self.a_tab[:, None] + offs * jnp.asarray(self.inv_du, bd))
        rt = rt0.astype(bd)[:, None] - jnp.asarray(tau_l, bd) * offs
        rc = rc0.astype(bd)[:, None] + rc1.astype(bd)[:, None] * offs
        quad = (1.0 / s_tt).astype(bd)[:, None] * rt * rt + (s_tt / det_safe).astype(bd)[:, None] * rc * rc
        ll = logsumexp(lnprior - 0.5 * quad, axis=1) - logsumexp(lnprior, axis=1)
        ll = ll.astype(jnp.float64) + ln_norm
        valid = det_ok & jnp.isfinite(alpha) & (jnp.abs(alpha) >= 1e-3)
        if self.cosmo_model == "Flatw0waCDM" and self.early_de_guard:
            valid = valid & (params["w0"] + params["wa"] < 0.0)
        return ll, valid

    def per_object(self, params):
        """Per-object ln p(x_obs | m, z) (float64) and the validity flag of the point."""
        return self.per_object_from_distances(params, *self.distance_terms(params))

    def loglike(self, params):
        ll, valid = self.per_object(params)
        total = jnp.sum(ll)
        return jnp.where(valid & jnp.isfinite(total), total, -jnp.inf)

    def loglike_vector(self, labels, fixed=None):
        """theta (array in ``labels`` order) -> ln L (float64), jit-compiled; ``fixed``: other parameters."""
        labels = list(labels)
        fixed = {k: float(v) for k, v in dict(fixed or {}).items()}

        def f(theta):
            p = {lab: theta[i] for i, lab in enumerate(labels)}
            p.update(fixed)
            return self.loglike(p)

        return jax.jit(f)
