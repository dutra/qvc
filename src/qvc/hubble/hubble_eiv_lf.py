"""Latent-luminosity errors-in-variables AGN likelihood (``--eiv-mode latent-lf``).

Model, per AGN at redshift z (x = (s, t) are log sigma_UV and log tau minus the
fit pivots; L is the true dereddened absolute magnitude):

    L                 ~ psi(L + mu(z) + Delta_att | z)         parent LF (the
                                                               completeness mock's LF)
    t | L, z          ~ N(tau0 + tau_L (L - L_ref) + tau_z zeta, s_t^2)
    s | L, t          ~ N((L - M0 - beta t) / alpha, eta^2)    scatter in x at fixed L
    m - mu(z) | L     ~ N(L, e_m^2 + sigma_lens^2 + sigma_muz^2)
    x_obs | x         ~ N(x, k^2 C_i)                          light-curve covariance

with zeta = log10((1 + z) / 2.5) and psi the parent luminosity function
expressed in the selection (attenuated) magnitude
u = L + mu(z) + Delta_att.  The intrinsic scatter of the relation is the
scatter eta of the variability at fixed luminosity; the magnitude has no
intrinsic scatter term (only its measurement, lensing and redshift-error
variances).  The redshift term tau_z of the mean timescale is fixed at 0 by
default (see EIV_TAU_Z_FIXED).  The selection depends on (m_att, z) only, so

    p(m_att, x_obs | z, selected) = p(m_att | z, selected) * p(x_obs | m_att, z).

The first factor contains none of the relation parameters and, because psi is
fixed in apparent magnitude at each z, none of the cosmological parameters
either.  The likelihood used here
is therefore the second factor, in which the completeness map cancels exactly:

    p(x_obs | m, z) = int dL p(L | m, z) N(x_obs; xbar(L), Sigma + k^2 C_i)
    p(L | m, z)     propto psi(u) N(u; m_att, v_i),   u = m_att + (L - (m - mu))

Both integrals over L are evaluated with K-node Gauss-Hermite quadrature on
the Gaussian N(u; m_att, v_i); the dependence on x is analytic.  xbar(L) and
Sigma follow from the two conditionals above:

    tbar = tau0 + tau_L (L - L_ref) + tau_z zeta,   sbar = (L - M0 - beta tbar) / alpha
    Sigma = [[(beta/alpha)^2 s_t^2 + eta^2, -(beta/alpha) s_t^2],
             [-(beta/alpha) s_t^2,           s_t^2]]

Optional selection on the variability (switch ``QVC_EIV_SELECTION_TABLE``,
off by default).  If the sample is also cut on a light-curve statistic
(e.g. a binned reduced chi2 >= c), the selection does not cancel.  With
P_i(pass | s, t) the probability that object i's light curve passes the cut
given its TRUE (s, t) (realization noise included), the per-object
likelihood of the selected sample is

    ln p(x_obs | m, z, sel) = ln p(x_obs | m, z) + ln N_i - ln P(sel | m, z)
    P(sel | m, z) = int dL p(L | m, z) int dx P_i(pass | x) N(x; xbar(L), Sigma)
    N_i = E[P_i(pass | x) | x_obs, m, z]

(Sigma without the measurement covariance: the noise of the light curve is
inside P_i).  ``QVC_EIV_SEL_NUMERATOR=data`` drops N_i (P(pass | x_obs)
treated as data only).  See :func:`eiv_selection_log_prob` and
:func:`eiv_selection_log_num`.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

EIV_MODE_NONE = "none"
EIV_MODE_LATENT_LF = "latent-lf"
EIV_MODES = (EIV_MODE_NONE, EIV_MODE_LATENT_LF)

EIV_LOG_ETA_PARAM = "eiv_log_eta"
EIV_TAU0_PARAM = "eiv_tau0"
EIV_TAU_LUM_PARAM = "eiv_tau_lum"
EIV_LOG_TAU_STD_PARAM = "eiv_log_tau_std"
EIV_LOG_ERR_SCALE_PARAM = "eiv_log_err_scale"
EIV_TAU_Z_PARAM = "eiv_tau_z"

EIV_HYPER_PRIORS = (
    (EIV_LOG_ETA_PARAM, (float(np.log(0.003)), float(np.log(0.5)))),
    (EIV_TAU0_PARAM, (-2.0, 2.0)),
    (EIV_TAU_LUM_PARAM, (-1.0, 1.0)),
    (EIV_LOG_TAU_STD_PARAM, (float(np.log(0.01)), float(np.log(2.0)))),
)
EIV_ERR_SCALE_PRIOR = (EIV_LOG_ERR_SCALE_PARAM, (float(np.log(0.25)), float(np.log(4.0))))
EIV_TAU_Z_PRIOR = (EIV_TAU_Z_PARAM, (-5.0, 5.0))
EIV_LATEX_LABELS = {
    EIV_LOG_ETA_PARAM: r"$\ln\eta_\sigma$",
    EIV_TAU0_PARAM: r"$\tau_0$",
    EIV_TAU_LUM_PARAM: r"$\tau_L$",
    EIV_LOG_TAU_STD_PARAM: r"$\ln s_\tau$",
    EIV_LOG_ERR_SCALE_PARAM: r"$\ln k_{\rm err}$",
    EIV_TAU_Z_PARAM: r"$\tau_z$",
}

EIV_TAU_LUM_PIVOT = -24.0  # L_ref (mag)
EIV_Z_PIVOT = 1.5  # zeta = log10((1 + z) / (1 + EIV_Z_PIVOT)) of the redshift term tau_z
EIV_TAU_Z_ENV = "QVC_EIV_TAU_Z_FIXED"
EIV_TAU_Z_FREE = "free"
EIV_DEFAULT_NODES = 24
EIV_DEFAULT_LF_MODEL = "wang2026_type1_lade_a"
EIV_ALPHA_NU_MEAN = -0.5  # parent continuum slope of the completeness mock
EIV_ALPHA_NU_SIGMA = 0.3
EIV_U_GRID = (10.0, 32.0, 0.05)  # attenuated apparent magnitude table (min, max, step)

EIV_LNPSI_COL = "eiv_lnpsi_table"
EIV_U0_COL = "eiv_lnpsi_u0"
EIV_DU_COL = "eiv_lnpsi_du"
EIV_Z0_COL = "eiv_lnpsi_z0"
EIV_DZ_COL = "eiv_lnpsi_dz"

_LOG_2PI = float(np.log(2.0 * np.pi))


# Variability-selection completeness term (off by default): path of an npz with arrays object_id (N),
# s_grid (ns), t_grid (nt) (regular grids of s = log10(sigma / 0.2), t = log10(tau_rf / 200), the pivoted
# regressors) and log_p_pass (N, ns, nt) = ln P_i(pass | s, t).  Unset or empty: no selection term.
EIV_SELECTION_ENV = "QVC_EIV_SELECTION_TABLE"
EIV_SELECTION_TABLE = os.environ.get(EIV_SELECTION_ENV, "").strip() or None
EIV_SELECTION_LOGP_FLOOR = float(os.environ.get("QVC_EIV_SELECTION_LOGP_FLOOR", "").strip() or -30.0)  # ln P floor
# Outside the grid: constant (edge values, default) or, with QVC_EIV_SELECTION_EXTRAP=1, linear extrapolation of ln P
# from the last two nodes (capped at ln P <= 0).
EIV_SELECTION_EXTRAP = os.environ.get("QVC_EIV_SELECTION_EXTRAP", "").strip() not in ("", "0")
EIV_SELECTION_GH = 9  # Gauss-Hermite nodes per axis of the (s, t) integral
# Quadrature of the (s, t) integral: "adaptive" (default; Gauss-Hermite around the Laplace mode of P x N, see
# _adaptive_gh_log) or "plain" (Gauss-Hermite on N(xbar, Sigma) itself, which fails when the population mean lies
# far in the low-P tail: it then underestimates P by orders of magnitude). QVC_EIV_SEL_QUAD overrides.
EIV_SELECTION_QUAD = os.environ.get("QVC_EIV_SEL_QUAD", "").strip() or "adaptive"
EIV_SELECTION_NEWTON = int(os.environ.get("QVC_EIV_SEL_NEWTON", "").strip() or 10)  # Newton iterations for the mode
EIV_SELECTION_MULTISTART = os.environ.get("QVC_EIV_SEL_MULTISTART", "").strip() not in ("0",)  # GH-node starts
# Numerator of the selected-sample likelihood. "true-x" (default): the selection acts on the TRUE (s, t) and is
# independent of the measurement noise of (s_obs, t_obs) given them, so the numerator is
# int dL p(L|m,z) N(x_obs; xbar(L), Sigma + k^2 C) int dx P_i(x) N(x; mu(L), S), S = (Sigma^-1 + (k^2 C)^-1)^-1,
# mu(L) = S (Sigma^-1 xbar(L) + (k^2 C)^-1 x_obs).  "data": P(pass | x_obs) treated as data only (numerator
# dropped). The true-x form ignores any correlation between the chi^2 realization (pass) and the measurement noise
# of (s_obs, t_obs), which come from the same light curve. "data" is only consistent when P_i(pass | x) is no
# sharper than a convolution with N(0, k^2 C), and runs away otherwise.
EIV_SELECTION_NUMERATOR = os.environ.get("QVC_EIV_SEL_NUMERATOR", "").strip() or "true-x"


def normalize_eiv_mode(mode):
    value = EIV_MODE_NONE if mode is None else str(mode).strip().lower().replace("_", "-")
    if value not in EIV_MODES:
        raise ValueError(f"Unknown eiv_mode {mode!r}; expected one of {EIV_MODES}.")
    return value


def eiv_is_active(mode):
    return normalize_eiv_mode(mode) != EIV_MODE_NONE


# Default likelihood of the AGN part of the Hubble fit. Pass eiv_mode="none" (CLI --eiv-mode none) for the
# forward likelihood.
EIV_DEFAULT_MODE = EIV_MODE_LATENT_LF


def resolve_eiv_mode(mode, *, only_sna=False):
    """eiv_mode with the default applied: None means latent-lf, or none for an SN-only fit (no AGN data)."""
    if mode is None:
        return EIV_MODE_NONE if only_sna else EIV_DEFAULT_MODE
    return normalize_eiv_mode(mode)


def _eiv_tau_z_fixed_from_env():
    """Value of the redshift term tau_z of the mean timescale from QVC_EIV_TAU_Z_FIXED.

    Unset or empty (the default): tau_z is fixed at 0 and is not a parameter.
    A number inside the tau_z prior bounds: tau_z is fixed at that value.
    ``free``: tau_z is a sampled hyperparameter (``eiv_tau_z``, uniform prior
    in EIV_TAU_Z_PRIOR), returned as None.
    """
    raw = os.environ.get(EIV_TAU_Z_ENV, "").strip()
    if not raw:
        return 0.0
    if raw.lower() == EIV_TAU_Z_FREE:
        return None
    low, high = EIV_TAU_Z_PRIOR[1]
    try:
        value = float(raw)
    except ValueError:
        value = np.nan
    if not (np.isfinite(value) and low <= value <= high):
        raise ValueError(
            f"{EIV_TAU_Z_ENV} must be empty, {EIV_TAU_Z_FREE!r} or a number in [{low:g}, {high:g}]; got {raw!r}."
        )
    return value


# None: tau_z is sampled; a number: tau_z is fixed at that value (0 by default).
EIV_TAU_Z_FIXED = _eiv_tau_z_fixed_from_env()


def eiv_tau_z_value(params):
    """tau_z of a parameter point: the fixed value, or the sampled ``eiv_tau_z`` when it is free."""
    if EIV_TAU_Z_FIXED is None:
        return float(params[EIV_TAU_Z_PARAM])
    if EIV_TAU_Z_PARAM in params and float(params[EIV_TAU_Z_PARAM]) != EIV_TAU_Z_FIXED:
        raise ValueError(
            f"eiv_tau_z is fixed at {EIV_TAU_Z_FIXED:g} ({EIV_TAU_Z_ENV}) but the parameter point "
            f"has {float(params[EIV_TAU_Z_PARAM]):g}."
        )
    return float(EIV_TAU_Z_FIXED)


def eiv_zeta(z):
    """Redshift variable of the tau_z term, zeta = log10((1 + z) / (1 + EIV_Z_PIVOT))."""
    return np.log10((1.0 + np.asarray(z, dtype=float)) / (1.0 + EIV_Z_PIVOT))


def eiv_params_at_redshift(params, z):
    """``params`` with the tau_z term folded into a per-object tau0 (tau0 + tau_z zeta).

    For the functions built on :func:`_x_mean_and_cov`, which accept a
    per-object tau0.  With tau_z = 0 (the default) ``params`` is returned
    unchanged.
    """
    tau_z = eiv_tau_z_value(params)
    if tau_z == 0.0:
        return params
    out = {k: v for k, v in params.items() if k != EIV_TAU_Z_PARAM}
    out[EIV_TAU0_PARAM] = np.asarray(params[EIV_TAU0_PARAM], dtype=float) + tau_z * eiv_zeta(z)
    return out


def eiv_hyper_priors(*, free_error_scale=False):
    """Ordered (label, bounds) of the extra latent-lf hyperparameters.

    ``eiv_tau_z`` is included only when it is free (QVC_EIV_TAU_Z_FIXED=free).
    """
    priors = list(EIV_HYPER_PRIORS)
    if EIV_TAU_Z_FIXED is None:
        priors.append(EIV_TAU_Z_PRIOR)
    if free_error_scale:
        priors.append(EIV_ERR_SCALE_PRIOR)
    return priors


def eiv_hyper_labels(*, free_error_scale=False):
    return [label for label, _ in eiv_hyper_priors(free_error_scale=free_error_scale)]


# ---------------------------------------------------------------------------
# Parent luminosity function in the selection magnitude
# ---------------------------------------------------------------------------
def lf_log_density_grid(
    lf_grid,
    z_nodes,
    u_nodes,
    *,
    mock_cosmology,
    alpha_nu_mean=EIV_ALPHA_NU_MEAN,
    alpha_nu_sigma=EIV_ALPHA_NU_SIGMA,
    n_alpha=21,
):
    """ln psi(u | z) on a (z, u) grid, up to a z-dependent constant.

    psi is the density in apparent (attenuated) m_2500 = M_2500 + DM_mock(z) of
    the parent LF that generates the completeness mock: the native-magnitude LF
    convolved with the Gaussian distribution of continuum slopes used by the
    mock generator.  Its shape at fixed z does not depend on the fitted
    cosmology.  Values outside the LF magnitude grid are extrapolated linearly
    in ln psi from the last two finite values.
    """
    z_nodes = np.asarray(z_nodes, dtype=float)
    u_nodes = np.asarray(u_nodes, dtype=float)
    native = np.asarray(lf_grid.native_magnitude_grid, dtype=float)
    interp = RegularGridInterpolator(
        (np.asarray(lf_grid.redshift_grid, dtype=float), native),
        np.asarray(lf_grid.phi_log10, dtype=float),
        bounds_error=False,
        fill_value=None,
    )
    g, w = np.polynomial.hermite_e.hermegauss(int(n_alpha))
    w = w / w.sum()
    colour = 2.5 * np.log10(2500.0 / float(lf_grid.reference_wavelength_angstrom))
    offset = float(lf_grid.native_to_monochromatic_ab_offset)
    dm = mock_cosmology.distmod(z_nodes).value
    out = np.empty((z_nodes.size, u_nodes.size))
    for j, (zj, dmj) in enumerate(zip(z_nodes, dm)):
        m_abs = u_nodes - dmj  # M_2500
        acc = np.zeros(u_nodes.size)
        for gq, wq in zip(g, w):
            alpha = alpha_nu_mean + alpha_nu_sigma * gq
            m_native = m_abs - offset - colour * alpha
            pts = np.column_stack([np.full(u_nodes.size, zj), np.clip(m_native, native[0], native[-1])])
            lp = interp(pts)
            # linear extrapolation of log10 phi outside the native grid
            lo = interp([[zj, native[0]], [zj, native[1]]])
            hi = interp([[zj, native[-2]], [zj, native[-1]]])
            slope_lo = (lo[1] - lo[0]) / (native[1] - native[0])
            slope_hi = (hi[1] - hi[0]) / (native[-1] - native[-2])
            lp = np.where(m_native < native[0], lo[0] + slope_lo * (m_native - native[0]), lp)
            lp = np.where(m_native > native[-1], hi[1] + slope_hi * (m_native - native[-1]), lp)
            acc += wq * 10.0 ** np.clip(lp, -300.0, 300.0)
        out[j] = np.log(np.clip(acc, 1e-300, None))
    return out


def build_eiv_lf_table(
    z,
    *,
    lf_model=EIV_DEFAULT_LF_MODEL,
    lf_grid=None,
    mock_cosmology=None,
    u_grid=EIV_U_GRID,
    z_step=0.01,
    alpha_nu_mean=EIV_ALPHA_NU_MEAN,
    alpha_nu_sigma=EIV_ALPHA_NU_SIGMA,
):
    """Compact (z, u) table of ln psi(u | z) covering the redshifts ``z``.

    Returns a dict with EIV_LNPSI_COL (n_z, n_u; float32, each row shifted to
    a maximum of zero, which cancels in the likelihood), EIV_Z0_COL,
    EIV_DZ_COL, EIV_U0_COL and EIV_DU_COL that is merged into ``agn_data``;
    the likelihood interpolates it bilinearly.  The table is kept small
    (about 0.5 MB) because ``agn_data`` is pickled to the sampler workers.
    """
    from qvc.hubble.completeness_mock_catalog import COSMO, build_completeness_lf

    z = np.asarray(z, dtype=float)
    mock_cosmology = COSMO if mock_cosmology is None else mock_cosmology
    u0, u1, du = (float(v) for v in u_grid)
    u_nodes = np.arange(u0, u1 + 0.5 * du, du)
    z_lo = max(0.0, np.floor((z.min() - 0.05) / z_step) * z_step)
    z_hi = np.ceil((z.max() + 0.05) / z_step) * z_step
    z_nodes = np.arange(z_lo, z_hi + 0.5 * z_step, z_step)
    if lf_grid is None:
        lf_grid = build_completeness_lf(
            lf_model,
            z_range=(max(z_nodes[0], 0.05), z_nodes[-1] + 0.05),
            target_cosmology=mock_cosmology,
        )
    table = lf_log_density_grid(
        lf_grid,
        z_nodes,
        u_nodes,
        mock_cosmology=mock_cosmology,
        alpha_nu_mean=alpha_nu_mean,
        alpha_nu_sigma=alpha_nu_sigma,
    )
    table = (table - table.max(axis=1, keepdims=True)).astype(np.float32)
    return {
        EIV_LNPSI_COL: table,
        EIV_Z0_COL: float(z_nodes[0]),
        EIV_DZ_COL: float(z_step),
        EIV_U0_COL: u0,
        EIV_DU_COL: du,
    }


def eiv_lf_row_weights(agn_data, z):
    """Row index j and weight f for linear interpolation of the table in z."""
    nz = np.asarray(agn_data[EIV_LNPSI_COL]).shape[0]
    pos = np.clip(
        (np.asarray(z, dtype=float) - float(agn_data[EIV_Z0_COL])) / float(agn_data[EIV_DZ_COL]),
        0.0,
        nz - 1.000001,
    )
    j = np.floor(pos).astype(np.int64)
    return j, pos - j


def _interp_rows(table, u0, du, u, rows=None):
    """Linear interpolation in u of ``table`` at ``u[i, :]``.

    ``rows=None``: row i of a per-object table.  ``rows=(j, f)``: bilinear
    interpolation between rows j[i] and j[i] + 1 of a (z, u) table.
    """
    nrow, nu = table.shape
    pos = np.clip((u - u0) / du, 0.0, nu - 1.000001)
    k = pos.astype(np.int64)
    fu = pos - k
    flat = table.reshape(-1)
    if rows is None:
        base = (np.arange(nrow, dtype=np.int64) * nu)[:, None]
        a = flat[base + k].astype(float)
        b = flat[base + k + 1].astype(float)
        return a + fu * (b - a)
    j, fz = rows
    base0 = (j * nu)[:, None]
    base1 = (np.minimum(j + 1, nrow - 1) * nu)[:, None]
    a0 = flat[base0 + k].astype(float)
    b0 = flat[base0 + k + 1].astype(float)
    a1 = flat[base1 + k].astype(float)
    b1 = flat[base1 + k + 1].astype(float)
    v0 = a0 + fu * (b0 - a0)
    v1 = a1 + fu * (b1 - a1)
    return v0 + fz[:, None] * (v1 - v0)


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
_GH_CACHE = {}
EIV_DISTANCE_GRID_STEP = 0.002


def eiv_distance_terms(z, z_err, cosmo, *, lens_amp=0.06, lens_z_ref=1.0, lens_power=1.5):
    """mu(z), sigma_lens(z) and sigma_mu(z_err) from one comoving-distance call.

    Same definitions as hubble_likelihood.sigma_lens_from_dc and
    sigma_mu_from_z_err (with no mean-redshift term), but the comoving
    distance is evaluated once on a fine redshift grid and interpolated
    linearly (relative error < 1e-7), which removes most of astropy's
    per-call overhead.  Flat cosmologies only (all models used here).
    """
    if abs(float(getattr(cosmo, "Ok0", 0.0))) > 1e-12:
        raise ValueError("eiv_distance_terms assumes a flat cosmology.")
    z = np.asarray(z, dtype=float)
    z_err = np.asarray(z_err, dtype=float)
    has_err = np.isfinite(z_err) & (z_err > 0.0)
    err = np.where(has_err, z_err, 0.0)
    z_lo = np.maximum(z - err, 1e-8)
    z_hi = np.maximum(z + err, z_lo + 1e-8)
    lo = max(1e-8, min(float(z_lo.min()), lens_z_ref))
    hi = max(float(z_hi.max()), lens_z_ref)
    n = int(np.ceil((hi - lo) / EIV_DISTANCE_GRID_STEP)) + 2
    grid = np.linspace(lo, hi, n)
    dc = cosmo.comoving_distance(grid).to_value("Mpc")

    def distmod(zz):
        return 5.0 * np.log10((1.0 + zz) * np.interp(zz, grid, dc)) + 25.0

    mu = distmod(z)
    ratio = np.clip(np.interp(z, grid, dc) / np.interp(lens_z_ref, grid, dc), 0.0, None)
    sigma_lens = lens_amp * ratio**lens_power
    sigma_mu_z = np.where(has_err, 0.5 * np.abs(distmod(z_hi) - distmod(z_lo)), 0.0)
    return mu, sigma_lens, sigma_mu_z


def _logsumexp_rows(a):
    m = np.max(a, axis=1)
    return m + np.log(np.sum(np.exp(a - m[:, None]), axis=1))


def _gh_nodes(k):
    k = int(k)
    if k not in _GH_CACHE:
        g, w = np.polynomial.hermite_e.hermegauss(k)
        _GH_CACHE[k] = (g, np.log(w / w.sum()))
    return _GH_CACHE[k]


def eiv_lf_conditional(
    params,
    *,
    dm_obs,
    m_att,
    v_mag,
    s_obs,
    t_obs,
    var_s,
    var_t,
    cov_st,
    lnpsi_table,
    u0,
    du,
    n_nodes=EIV_DEFAULT_NODES,
    return_details=False,
    lnpsi_rows=None,
    zeta=None,
):
    """Per-object ln p(x_obs | m, z) of the latent-lf model.

    dm_obs = m_dered - mu(z) (observed absolute magnitude), m_att is the
    selection magnitude, v_mag the total variance between m - mu and L,
    (s_obs, t_obs) the regressors minus the pivots and
    (var_s, var_t, cov_st) their (unscaled) measurement covariance.  ``zeta``
    (:func:`eiv_zeta` of the redshifts) is needed only when tau_z is not 0.
    ``lnpsi_table`` is a per-object table (one row per object) or, with
    ``lnpsi_rows=(j, f)`` from :func:`eiv_lf_row_weights`, the compact (z, u)
    table.
    """
    M0 = float(params["M0_agn"])
    alpha = float(params["alpha_agn"])
    beta = float(params["beta_agn"])
    eta2 = np.exp(2.0 * float(params[EIV_LOG_ETA_PARAM]))
    st2 = np.exp(2.0 * float(params[EIV_LOG_TAU_STD_PARAM]))
    k2 = np.exp(2.0 * float(params.get(EIV_LOG_ERR_SCALE_PARAM, 0.0)))
    tau0 = float(params[EIV_TAU0_PARAM])
    tau_l = float(params[EIV_TAU_LUM_PARAM])
    tau_z = eiv_tau_z_value(params)

    g, lnw = _gh_nodes(n_nodes)
    sd = np.sqrt(v_mag)
    offs = sd[:, None] * g[None, :]  # (N, K)
    lnprior = lnw[None, :] + _interp_rows(lnpsi_table, u0, du, m_att[:, None] + offs, rows=lnpsi_rows)
    L = dm_obs[:, None] + offs
    tbar = tau0 + tau_l * (L - EIV_TAU_LUM_PIVOT)
    if tau_z != 0.0:
        if zeta is None:
            raise ValueError("eiv_lf_conditional needs zeta when tau_z is not 0.")
        tbar = tbar + (tau_z * np.asarray(zeta, dtype=float))[:, None]
    sbar = (L - M0 - beta * tbar) / alpha
    ratio = beta / alpha
    s_ss = ratio * ratio * st2 + eta2 + k2 * var_s
    s_tt = st2 + k2 * var_t
    s_st = -ratio * st2 + k2 * cov_st
    det = s_ss * s_tt - s_st * s_st
    if np.any(~(det > 0.0)):
        raise ValueError("Non-positive-definite latent-lf regressor covariance.")
    rs = s_obs[:, None] - sbar
    rt = t_obs[:, None] - tbar
    quad = (s_tt[:, None] * rs * rs - 2.0 * s_st[:, None] * rs * rt + s_ss[:, None] * rt * rt) / det[:, None]
    lnx = -0.5 * quad - 0.5 * np.log(det)[:, None] - _LOG_2PI
    a = lnprior + lnx
    log_num = _logsumexp_rows(a)
    log_den = _logsumexp_rows(lnprior)
    ll = log_num - log_den
    if not return_details:
        return ll
    q = np.exp(lnprior - log_den[:, None])  # p(L | m) weights
    p = np.exp(a - log_num[:, None])  # p(L | m, x_obs) weights
    e_l_m = np.sum(q * L, axis=1)
    var_l_m = np.clip(np.sum(q * L * L, axis=1) - e_l_m**2, 0.0, None)
    e_l_mx = np.sum(p * L, axis=1)
    var_l_mx = np.clip(np.sum(p * L * L, axis=1) - e_l_mx**2, 0.0, None)
    return ll, dict(
        E_L_given_m=e_l_m,
        var_L_given_m=var_l_m,
        E_L_given_mx=e_l_mx,
        var_L_given_mx=var_l_mx,
    )


def _eiv_inputs(params, agn_data, *, mu_cosmo, sigma_lens, sigma_mu_z, pivots):
    """Arrays fed to :func:`eiv_lf_conditional` for one parameter point."""
    from qvc.hubble.hubble_completeness_refactored import COMPLETENESS_MAG_COL

    for key in (EIV_LNPSI_COL, EIV_Z0_COL, EIV_DZ_COL, EIV_U0_COL, EIV_DU_COL):
        if key not in agn_data:
            raise KeyError(
                f"latent-lf EIV mode requires the precomputed parent-LF table {key!r} in agn_data "
                "(see qvc.hubble.hubble_eiv_lf.build_eiv_lf_table)."
            )
    if COMPLETENESS_MAG_COL not in agn_data:
        raise KeyError(
            f"latent-lf EIV mode requires the selection magnitude {COMPLETENESS_MAG_COL!r} "
            "(the parent LF is defined in that magnitude); run with completeness enabled."
        )
    m = np.asarray(agn_data["apparent_mag_2500"], dtype=float)
    m_err = np.asarray(agn_data["apparent_mag_2500_err"], dtype=float)
    m_att = np.asarray(agn_data[COMPLETENESS_MAG_COL], dtype=float)
    z = np.asarray(agn_data["z"], dtype=float)
    v_mag = m_err**2 + np.asarray(sigma_lens) ** 2 + np.asarray(sigma_mu_z) ** 2
    es = np.asarray(agn_data["log_sigma_uv_std_psd"], dtype=float)
    et = np.asarray(agn_data["log_tau_uv_rf_std_psd"], dtype=float)
    return dict(
        dm_obs=m - np.asarray(mu_cosmo, dtype=float),
        m_att=m_att,
        v_mag=v_mag,
        s_obs=np.asarray(agn_data["log_sigma_uv"], dtype=float) - float(pivots[0]),
        t_obs=np.asarray(agn_data["log_tau_uv_rf"], dtype=float) - float(pivots[1]),
        var_s=es**2,
        var_t=et**2,
        cov_st=np.asarray(agn_data["log_sigma_uv_log_tau_uv_rf_cov_psd"], dtype=float),
        lnpsi_table=np.asarray(agn_data[EIV_LNPSI_COL]),
        lnpsi_rows=eiv_lf_row_weights(agn_data, z),
        u0=float(agn_data[EIV_U0_COL]),
        du=float(agn_data[EIV_DU_COL]),
        zeta=eiv_zeta(z),
    )


def eiv_lf_agn_loglike(params, agn_data, *, mu_cosmo, sigma_lens, sigma_mu_z, pivots, n_nodes=EIV_DEFAULT_NODES):
    """Sum of ln p(x_obs | m, z) and the (3, N) blob.

    Blob rows: [ones, dmi, sigma_sel] with dmi = (m - mu) - E[L | m, z] (the
    Eddington correction given the magnitude alone, so that the pipeline's
    debiased residual m - dmi - M_pred(x_obs) - mu = E[L | m] - M_pred(x_obs))
    and sigma_sel = sd(L | m, z).
    """
    alpha = float(params["alpha_agn"])
    if not np.isfinite(alpha) or abs(alpha) < 1e-3:
        return -np.inf, np.zeros((3, len(mu_cosmo)))
    inputs = _eiv_inputs(
        params, agn_data, mu_cosmo=mu_cosmo, sigma_lens=sigma_lens, sigma_mu_z=sigma_mu_z, pivots=pivots
    )
    ll, det = eiv_lf_conditional(params, n_nodes=n_nodes, return_details=True, **inputs)
    dmi = inputs["dm_obs"] - det["E_L_given_m"]
    blob = np.vstack([np.ones_like(dmi), dmi, np.sqrt(det["var_L_given_m"])])
    sel = _selection_for(agn_data)
    if sel is not None:
        lnsel = eiv_selection_log_prob(params, sel=sel, n_nodes=n_nodes, **inputs)
        total = np.sum(ll) - np.sum(lnsel)
        if EIV_SELECTION_NUMERATOR == "true-x":
            total = total + np.sum(eiv_selection_log_num(params, sel=sel, n_nodes=n_nodes, **inputs))
        return float(total), blob
    return float(np.sum(ll)), blob


# ---------------------------------------------------------------------------
# Luminosity predicted from the variability (L2500 figure)
# ---------------------------------------------------------------------------
EIV_PREDICTOR_Z_KERNEL = 0.05  # Gaussian kernel width in redshift of the sample luminosity prior
EIV_PREDICTOR_L_STEP = 0.02  # luminosity grid step (mag)
EIV_PREDICTOR_MIN_NEIGHBORS = 1.0  # minimum kernel-weighted number of population members (else NaN)


def _x_mean_and_cov(params, L, var_s, var_t, cov_st):
    """xbar(L) (each (n, G)) and the (n,) entries of Sigma + k^2 C_i of the latent-lf model.

    ``params[EIV_TAU0_PARAM]`` may be a per-object array (shape (n,)), which
    lets a model with extra per-object terms of the mean timescale be written
    as tau0_i + tau_L (L - L_ref).
    """
    M0 = float(params["M0_agn"])
    alpha = float(params["alpha_agn"])
    beta = float(params["beta_agn"])
    eta2 = np.exp(2.0 * float(params[EIV_LOG_ETA_PARAM]))
    st2 = np.exp(2.0 * float(params[EIV_LOG_TAU_STD_PARAM]))
    k2 = np.exp(2.0 * float(params.get(EIV_LOG_ERR_SCALE_PARAM, 0.0)))
    tau0 = np.broadcast_to(np.asarray(params[EIV_TAU0_PARAM], dtype=float), (L.shape[0],))
    tau_l = float(params[EIV_TAU_LUM_PARAM])
    tbar = tau0[:, None] + tau_l * (L - EIV_TAU_LUM_PIVOT)
    sbar = (L - M0 - beta * tbar) / alpha
    ratio = beta / alpha
    s_ss = ratio * ratio * st2 + eta2 + k2 * var_s
    s_tt = st2 + k2 * var_t
    s_st = -ratio * st2 + k2 * cov_st
    return sbar, tbar, s_ss, s_tt, s_st


def _ln_x_given_L(params, s_obs, t_obs, L, var_s, var_t, cov_st):
    """ln N2(x_obs; xbar(L), Sigma + k^2 C_i) for each object (rows) and L value (columns)."""
    sbar, tbar, s_ss, s_tt, s_st = _x_mean_and_cov(params, L, var_s, var_t, cov_st)
    det = s_ss * s_tt - s_st * s_st
    if np.any(~(det > 0.0)):
        raise ValueError("Non-positive-definite latent-lf regressor covariance.")
    rs = s_obs[:, None] - sbar
    rt = t_obs[:, None] - tbar
    quad = (s_tt[:, None] * rs * rs - 2.0 * s_st[:, None] * rs * rt + s_ss[:, None] * rt * rt) / det[:, None]
    return -0.5 * quad - 0.5 * np.log(det)[:, None] - _LOG_2PI


def eiv_luminosity_from_variability(
    params,
    *,
    s_obs,
    t_obs,
    var_s,
    var_t,
    cov_st,
    z,
    pop_z,
    pop_L_mean,
    pop_L_sd,
    self_index=None,
    z_kernel=EIV_PREDICTOR_Z_KERNEL,
    l_step=EIV_PREDICTOR_L_STEP,
    chunk=2048,
):
    """Posterior prediction of the luminosity from the variability: p(L | x_obs, z, in sample).

    This is the predictor of L given x = (s, t) for the L2500 figure.  The
    latent-lf model specifies x given L, so the direct inversion
    M_pred = M0 + alpha s_obs + beta t_obs is unbiased at fixed true L but,
    as a predictor of L from x, it is diluted (the luminosities against M_pred lie on a line much
    shallower than 1:1).  The model-consistent predictor is

        p(L | x_i, z_i, in sample) propto N2(x_i; xbar(L), Sigma + k^2 C_i) p(L | z_i, in sample),

    with xbar, Sigma, C_i and k exactly as in :func:`eiv_lf_conditional`.  The
    selection acts on (m_att, z) only and x is independent of m_att given L,
    so the luminosity prior is that of the selected sample at z_i.  It is
    estimated from the sample itself, with no selection function: the mixture
    of the per-object p(L | m_j, z_j) (Gaussian with mean ``pop_L_mean`` =
    E[L | m_j, z_j] and sd ``pop_L_sd`` = sd(L | m_j, z_j), as computed by the
    likelihood) of the other members, weighted by a Gaussian kernel of width
    ``z_kernel`` in redshift.  Object i's own magnitude is never used:
    ``self_index[i]`` (index of object i in the population, or -1) removes its
    own component (leave one out; population redshifts are binned at
    ``z_kernel / 4``, and the removed term uses the same binned kernel).

    Inputs: (s_obs, t_obs) minus the pivots, the unscaled light-curve
    covariance (var_s, var_t, cov_st), the redshift z of the objects to
    predict, and the population (pop_z, pop_L_mean, pop_L_sd).  Returns a dict
    with ``mean`` and ``sd`` of the predictive distribution (absolute
    magnitude) for each object.  Population members with a non-finite
    redshift, mean or sd are left out of the prior.  The result is NaN for an
    object with non-finite inputs or with fewer than
    ``EIV_PREDICTOR_MIN_NEIGHBORS`` kernel-weighted population members
    (its own component excluded), i.e. a redshift far from the sample.
    """
    s_obs, t_obs, var_s, var_t, cov_st, z = (
        np.asarray(a, dtype=float) for a in (s_obs, t_obs, var_s, var_t, cov_st, z)
    )
    pop_z, pop_m, pop_sd = (np.asarray(a, dtype=float) for a in (pop_z, pop_L_mean, pop_L_sd))
    n = z.size
    self_index = np.full(n, -1, dtype=np.int64) if self_index is None else np.asarray(self_index, dtype=np.int64)
    mean = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    # population: finite members only; self_index re-mapped to the kept members
    keep = np.isfinite(pop_z) & np.isfinite(pop_m) & np.isfinite(pop_sd)
    new_index = np.where(keep, np.cumsum(keep) - 1, -1)
    self_index = np.where(self_index >= 0, new_index[np.clip(self_index, 0, None)], -1)
    pop_z, pop_m, pop_sd = pop_z[keep], pop_m[keep], np.maximum(pop_sd[keep], l_step)
    tau0 = np.asarray(params[EIV_TAU0_PARAM], dtype=float)
    ok = np.isfinite(s_obs) & np.isfinite(t_obs) & np.isfinite(var_s) & np.isfinite(var_t) & np.isfinite(cov_st) & np.isfinite(z)
    if tau0.ndim > 0:
        ok &= np.isfinite(tau0)
    rows = np.flatnonzero(ok)
    if pop_z.size == 0 or rows.size == 0:
        return dict(mean=mean, sd=sd)
    lo = float(np.min(pop_m - 5.0 * pop_sd)) - 0.5
    hi = float(np.max(pop_m + 5.0 * pop_sd)) + 0.5
    grid = np.arange(lo, hi + 0.5 * l_step, l_step)

    def comp(mu_, sd_):
        return np.exp(-0.5 * ((grid[None, :] - mu_[:, None]) / sd_[:, None]) ** 2) / sd_[:, None]

    dzb = z_kernel / 4.0
    zr = z[rows]
    zb0 = float(min(pop_z.min(), zr.min())) - 4.0 * z_kernel
    nb = int(np.ceil((float(max(pop_z.max(), zr.max())) + 4.0 * z_kernel - zb0) / dzb)) + 1
    zc = zb0 + dzb * (np.arange(nb) + 0.5)
    pop_bin = np.clip(np.floor((pop_z - zb0) / dzb).astype(np.int64), 0, nb - 1)
    S = np.zeros((nb, grid.size))
    for a in range(0, pop_z.size, chunk):
        sl = slice(a, a + chunk)
        np.add.at(S, pop_bin[sl], comp(pop_m[sl], pop_sd[sl]))
    counts = np.bincount(pop_bin, minlength=nb).astype(float)

    for a in range(0, rows.size, chunk):
        r = rows[a:a + chunk]
        K = np.exp(-0.5 * ((z[r, None] - zc[None, :]) / z_kernel) ** 2)
        prior = K @ S
        neighbors = K @ counts
        own = self_index[r]
        has = own >= 0
        if np.any(has):
            j = own[has]
            k_own = K[np.flatnonzero(has), pop_bin[j]]
            prior[has] -= k_own[:, None] * comp(pop_m[j], pop_sd[j])
            neighbors[has] -= k_own
        enough = neighbors >= EIV_PREDICTOR_MIN_NEIGHBORS
        if not np.any(enough):
            continue
        r, prior = r[enough], np.clip(prior[enough], 0.0, None)
        p_chunk = dict(params)
        if tau0.ndim > 0:
            p_chunk[EIV_TAU0_PARAM] = tau0[r]
        lnx = _ln_x_given_L(p_chunk, s_obs[r], t_obs[r], np.broadcast_to(grid, (r.size, grid.size)),
                            var_s[r], var_t[r], cov_st[r])
        with np.errstate(divide="ignore"):
            lw = np.log(prior) + lnx
        lw_max = lw.max(axis=1, keepdims=True)
        good = np.isfinite(lw_max[:, 0])
        w = np.exp(lw[good] - lw_max[good])
        w /= w.sum(axis=1, keepdims=True)
        m1 = w @ grid
        mean[r[good]] = m1
        sd[r[good]] = np.sqrt(np.clip(w @ grid**2 - m1**2, 0.0, None))
    return dict(mean=mean, sd=sd)


# ---------------------------------------------------------------------------
# Distance modulus of each object (Hubble-diagram points)
# ---------------------------------------------------------------------------
EIV_DISTANCE_COARSE = (-20.0, 20.0, 0.1)  # mag: first pass, mu - mu_ref grid (min, max, step)
EIV_DISTANCE_N_SD = 8.0  # second pass spans the first-pass mean +- this many first-pass sd
EIV_DISTANCE_N_GRID = 801  # second-pass grid points per object
EIV_DISTANCE_EDGE_MASS_MAX = 1e-3  # above this, the likelihood is not contained in the window: no estimate (NaN)


def _distance_posterior(params, L_nodes, ln_w, delta, s_obs, t_obs, var_s, var_t, cov_st, chunk):
    """Normalized flat-prior posterior of mu - mu_ref on the per-object grid ``delta`` (n, G)."""
    n, k = L_nodes.shape
    g = delta.shape[1]
    w_all = np.empty((n, g))
    tau0 = params[EIV_TAU0_PARAM]
    for a in range(0, n, chunk):
        sl = slice(a, a + chunk)
        m = L_nodes[sl].shape[0]
        p_chunk = dict(params)
        if np.ndim(tau0) > 0:
            p_chunk[EIV_TAU0_PARAM] = np.asarray(tau0, dtype=float)[sl]
        L = (L_nodes[sl, None, :] - delta[sl, :, None]).reshape(m, g * k)
        lnl = _ln_x_given_L(p_chunk, s_obs[sl], t_obs[sl], L, var_s[sl], var_t[sl], cov_st[sl]).reshape(m, g, k)
        lnl = lnl + ln_w[sl, None, :]
        like = np.exp(lnl - lnl.max(axis=(1, 2), keepdims=True)).sum(axis=2)
        w_all[sl] = like / like.sum(axis=1, keepdims=True)
    return w_all


def eiv_distance_from_variability(
    params,
    *,
    L_nodes,
    ln_w,
    mu_ref,
    s_obs,
    t_obs,
    var_s,
    var_t,
    cov_st,
    coarse=EIV_DISTANCE_COARSE,
    n_sd=EIV_DISTANCE_N_SD,
    n_grid=EIV_DISTANCE_N_GRID,
    edge_mass_max=EIV_DISTANCE_EDGE_MASS_MAX,
    chunk=256,
):
    """Model estimate of each object's distance modulus from its own likelihood.

    For object i the latent-lf likelihood as a function of its distance
    modulus mu is

        L_i(mu) = p(x_i | m_i, z_i; mu) = int du p(u | m_i, z_i) N2(x_i; xbar(u - mu - Delta_att,i), Sigma + k^2 C_i),

    where u is the true attenuated apparent magnitude and
    p(u | m, z) propto psi(u | z) N(u; m_att, v_i) does not depend on mu (the
    parent LF is fixed in apparent magnitude).  With the quadrature nodes of
    :func:`eiv_lf_conditional` evaluated at a reference ``mu_ref``,
    L_k(mu_ref) = ``L_nodes[:, k]`` with normalized log weights ``ln_w``, the
    luminosity at any mu is L_k(mu) = L_k(mu_ref) - (mu - mu_ref).  The
    estimate is the mean of the normalized L_i(mu) under a flat prior in mu;
    ``err`` is half the 16-84% range and ``sd`` the standard deviation.  Two
    passes: a coarse grid ``coarse`` = (min, max, step) in mu - mu_ref locates
    each object's likelihood (mean c_i, sd s_i); the second pass uses
    ``n_grid`` points on c_i +- ``n_sd`` s_i.  The fitted cosmology enters only
    through mu_ref (grid placement and the negligible lensing and
    redshift-error terms in v_i), not through the estimate.

    In the Gaussian limit (flat psi, v_i -> 0, tau_L = 0) this is
    mu = m - [M0 + beta tau0 + alpha s + a_t (t - tau0)] with the per-object
    a_t = (beta s_t^2 - alpha k^2 C_st) / (s_t^2 + k^2 C_tt), which becomes
    the direct inversion m - M_pred when C_i -> 0.

    ``params[EIV_TAU0_PARAM]`` may be a per-object array.  Returns a dict of
    arrays: ``mu``, ``err``, ``sd`` and ``edge_mass``, the larger of the
    first-pass mass within 1 mag of the ends of the coarse window and the
    second-pass mass beyond 0.9 of its half width.  A large edge mass means
    the object's likelihood is not contained in the window (almost no
    information in x), so its flat-prior mean would be set by the window:
    ``mu``, ``err`` and ``sd`` are NaN when edge_mass > ``edge_mass_max``
    (default 1e-3: the shift of the mean from the truncation is then at most
    about edge_mass times the window half width, ~0.02 mag, below the error of
    a redshift bin).  Objects with non-finite inputs also get NaN.
    """
    L_nodes, ln_w = np.asarray(L_nodes, dtype=float), np.asarray(ln_w, dtype=float)
    mu_ref, s_obs, t_obs, var_s, var_t, cov_st = (
        np.asarray(a, dtype=float) for a in (mu_ref, s_obs, t_obs, var_s, var_t, cov_st)
    )
    n = mu_ref.size
    out = {key: np.full(n, np.nan) for key in ("mu", "err", "sd", "edge_mass")}
    tau0 = np.asarray(params[EIV_TAU0_PARAM], dtype=float)
    ok = (np.all(np.isfinite(L_nodes), axis=1) & np.all(np.isfinite(ln_w), axis=1) & np.isfinite(mu_ref)
          & np.isfinite(s_obs) & np.isfinite(t_obs) & np.isfinite(var_s) & np.isfinite(var_t) & np.isfinite(cov_st))
    if tau0.ndim > 0:
        ok &= np.isfinite(tau0)
    rows = np.flatnonzero(ok)
    if rows.size == 0:
        return out
    p_sub = dict(params)
    if tau0.ndim > 0:
        p_sub[EIV_TAU0_PARAM] = tau0[rows]
    L_nodes, ln_w = L_nodes[rows], ln_w[rows]
    args = (s_obs[rows], t_obs[rows], var_s[rows], var_t[rows], cov_st[rows], chunk)
    m = rows.size
    lo, hi, step = (float(v) for v in coarse)
    grid0 = np.arange(lo, hi + 0.5 * step, step)
    w = _distance_posterior(p_sub, L_nodes, ln_w, np.broadcast_to(grid0, (m, grid0.size)), *args)
    edge0 = w[:, (grid0 < lo + 1.0) | (grid0 > hi - 1.0)].sum(axis=1)
    c = w @ grid0
    sc = np.maximum(np.sqrt(np.clip(w @ grid0**2 - c**2, 0.0, None)), step)
    u = np.linspace(-n_sd, n_sd, int(n_grid))
    delta = c[:, None] + sc[:, None] * u[None, :]
    w = _distance_posterior(p_sub, L_nodes, ln_w, delta, *args)
    mean = np.sum(w * delta, axis=1)
    cdf = np.cumsum(w, axis=1)
    q16 = np.array([np.interp(0.16, cc, dd) for cc, dd in zip(cdf, delta)])
    q84 = np.array([np.interp(0.84, cc, dd) for cc, dd in zip(cdf, delta)])
    edge = np.maximum(edge0, w[:, np.abs(u) > 0.9 * n_sd].sum(axis=1))
    good = edge <= edge_mass_max
    out["edge_mass"][rows] = edge
    out["mu"][rows] = np.where(good, mu_ref[rows] + mean, np.nan)
    out["err"][rows] = np.where(good, 0.5 * (q84 - q16), np.nan)
    out["sd"][rows] = np.where(good, np.sqrt(np.clip(np.sum(w * delta**2, axis=1) - mean**2, 0.0, None)), np.nan)
    return out


def eiv_object_distance(params, agn_data, *, mu_cosmo, sigma_lens, sigma_mu_z, pivots, n_nodes=EIV_DEFAULT_NODES, **grid):
    """:func:`eiv_distance_from_variability` with the nodes and psi weights of the likelihood (``_eiv_inputs``)."""
    inputs = _eiv_inputs(
        params, agn_data, mu_cosmo=mu_cosmo, sigma_lens=sigma_lens, sigma_mu_z=sigma_mu_z, pivots=pivots
    )
    g, lnw = _gh_nodes(n_nodes)
    finite = np.isfinite(inputs["v_mag"]) & np.isfinite(inputs["m_att"]) & np.isfinite(inputs["dm_obs"])
    offs = np.sqrt(np.where(finite, inputs["v_mag"], 1.0))[:, None] * g[None, :]
    lnprior = lnw[None, :] + _interp_rows(
        inputs["lnpsi_table"], inputs["u0"], inputs["du"], np.where(finite, inputs["m_att"], 20.0)[:, None] + offs,
        rows=inputs["lnpsi_rows"]
    )
    lnprior = lnprior - _logsumexp_rows(lnprior)[:, None]
    lnprior[~finite] = np.nan  # no estimate for objects without a finite magnitude
    return eiv_distance_from_variability(
        eiv_params_at_redshift(params, agn_data["z"]),
        L_nodes=inputs["dm_obs"][:, None] + offs,
        ln_w=lnprior,
        mu_ref=np.asarray(mu_cosmo, dtype=float),
        s_obs=inputs["s_obs"],
        t_obs=inputs["t_obs"],
        var_s=inputs["var_s"],
        var_t=inputs["var_t"],
        cov_st=inputs["cov_st"],
        **grid,
    )


# ---------------------------------------------------------------------------
# Variability-selection completeness term
# ---------------------------------------------------------------------------
def _regular_grid(g, name):
    g = np.asarray(g, dtype=float)
    if g.ndim != 1 or g.size < 2 or not np.all(np.isfinite(g)):
        raise ValueError(f"selection table: {name} must be a finite 1-d grid with at least 2 nodes.")
    d = np.diff(g)
    if not (np.all(d > 0.0) and np.allclose(d, d[0], rtol=1e-5, atol=0.0)):
        raise ValueError(f"selection table: {name} must be regular and increasing.")
    return float(g[0]), float((g[-1] - g[0]) / (g.size - 1)), int(g.size)


def _ids_as_str(ids):
    ids = np.asarray(ids)
    if ids.dtype.kind == "f":
        if not np.all(np.isfinite(ids)) or np.any(ids != np.round(ids)):
            raise ValueError("selection table: non-integer float object ids.")
        ids = ids.astype(np.int64)
    return np.array([str(v).strip() for v in ids.tolist()])


def load_selection_table(path, object_ids, *, floor=None, extrapolate=None):
    """ln P_i(pass | s, t) tables aligned to ``object_ids`` (the likelihood's object order).

    Returns dict(log_p (N, ns, nt) float64, s0, ds, ns, t0, dt, nt, path).  Values that are not finite or are
    below ``floor`` are set to ``floor``; values above 0 to 0.  Every object of the sample must be in the file.
    Outside the grid the table is extended with its edge values (constant extrapolation).
    """
    floor = EIV_SELECTION_LOGP_FLOOR if floor is None else float(floor)
    extrapolate = EIV_SELECTION_EXTRAP if extrapolate is None else bool(extrapolate)
    with np.load(path, allow_pickle=False) as f:
        ids = _ids_as_str(f["object_id"])
        s0, ds, ns = _regular_grid(f["s_grid"], "s_grid")
        t0, dt, nt = _regular_grid(f["t_grid"], "t_grid")
        lp = np.asarray(f["log_p_pass"])
    if lp.shape != (ids.size, ns, nt):
        raise ValueError(f"selection table: log_p_pass has shape {lp.shape}, expected {(ids.size, ns, nt)}.")
    pos = {v: i for i, v in enumerate(ids)}
    if len(pos) != ids.size:
        raise ValueError("selection table: duplicate object ids.")
    want = _ids_as_str(object_ids)
    missing = [v for v in want if v not in pos]
    if missing:
        raise KeyError(f"selection table {path}: {len(missing)} of {want.size} objects missing (e.g. {missing[:3]}).")
    idx = np.array([pos[v] for v in want], dtype=np.int64)
    lp = lp[idx].astype(float)
    lp = np.clip(np.where(np.isfinite(lp), lp, floor), floor, 0.0)
    return dict(log_p=lp, s0=s0, ds=ds, ns=ns, t0=t0, dt=dt, nt=nt, path=str(path), object_id=want,
                extrapolate=extrapolate, floor=floor)


_SELECTION_CACHE = {}


def _selection_for(agn_data):
    """The aligned selection table of QVC_EIV_SELECTION_TABLE for this sample (None when the switch is off)."""
    if EIV_SELECTION_TABLE is None:
        return None
    ids = _ids_as_str(agn_data["object_id"])
    hit = _SELECTION_CACHE.get(EIV_SELECTION_TABLE)
    if hit is None or hit["object_id"].shape != ids.shape or not np.array_equal(hit["object_id"], ids):
        hit = load_selection_table(EIV_SELECTION_TABLE, ids)
        _SELECTION_CACHE.clear()
        _SELECTION_CACHE[EIV_SELECTION_TABLE] = hit
    return hit


def selection_interp(sel, s, t):
    """Bilinear interpolation of ln P_i(pass | s, t); s, t have shape (N, ...) (row i = object i)."""
    s = np.asarray(s, dtype=float)
    t = np.asarray(t, dtype=float)
    ns, nt = sel["ns"], sel["nt"]
    ps_raw = (s - sel["s0"]) / sel["ds"]
    pt_raw = (t - sel["t0"]) / sel["dt"]
    ps = np.clip(ps_raw, 0.0, ns - 1.0)
    pt = np.clip(pt_raw, 0.0, nt - 1.0)
    ks = np.clip(np.floor(ps), 0, ns - 2).astype(np.int64)
    kt = np.clip(np.floor(pt), 0, nt - 2).astype(np.int64)
    fs = ps - ks
    ft = pt - kt
    i = np.arange(s.shape[0]).reshape((-1,) + (1,) * (s.ndim - 1))
    lp = sel["log_p"]
    v00 = lp[i, ks, kt]
    v01 = lp[i, ks, kt + 1]
    v10 = lp[i, ks + 1, kt]
    v11 = lp[i, ks + 1, kt + 1]
    out = (1.0 - fs) * ((1.0 - ft) * v00 + ft * v01) + fs * ((1.0 - ft) * v10 + ft * v11)
    if not sel.get("extrapolate", False):
        return out
    # outside the grid: linear continuation along each axis from the edge point (edge gradients of the cell),
    # no bilinear cross term (which would grow quadratically)
    gs = (1.0 - ft) * (v10 - v00) + ft * (v11 - v01)
    gt = (1.0 - fs) * (v01 - v00) + fs * (v11 - v10)
    out = out + gs * (ps_raw - ps) + gt * (pt_raw - pt)
    return np.minimum(out, 0.0)


def _sel_tau_z_shift(params, zeta):
    """tau_z * zeta of the mean timescale (0 when tau_z is 0, the default)."""
    tau_z = eiv_tau_z_value(params)
    if tau_z == 0.0:
        return 0.0
    if zeta is None:
        raise ValueError("the selection term needs zeta when tau_z is not 0.")
    return tau_z * np.asarray(zeta, dtype=float)


def eiv_intrinsic_x_cov(params):
    """(S_ss, S_tt, S_st): the model covariance Sigma of the TRUE (s, t) at fixed L (no measurement term)."""
    ratio = float(params["beta_agn"]) / float(params["alpha_agn"])
    eta2 = np.exp(2.0 * float(params[EIV_LOG_ETA_PARAM]))
    st2 = np.exp(2.0 * float(params[EIV_LOG_TAU_STD_PARAM]))
    return ratio * ratio * st2 + eta2, st2, -ratio * st2


def _adaptive_gh_log(xp, f, ms, mt, c_ss, c_tt, c_st, g, lnw, hs, ht, n_iter=None, start=None, nd=None, multistart=None):
    """ln int exp(f(x)) N(x; m, C) dx by adaptive Gauss-Hermite (shared by numpy and JAX; xp = numpy or jax.numpy).

    The mode x* of f(x) + ln N(x; m, C) is found by Newton iterations from m with the Hessian of f from central
    differences at steps (hs, ht) (the table spacing), clipped to be negative semi-definite; the product rule is then
    applied on N(x; x*, S), S = (C^-1 - H)^-1, to the ratio exp(f) N(x; m, C) / N(x; x*, S).  With f constant this
    reduces to plain Gauss-Hermite on N(m, C); it stays accurate when m lies deep in the low-P tail, where most of the
    integral comes from the far tail of N(m, C).
    """
    n_iter = EIV_SELECTION_NEWTON if n_iter is None else n_iter
    multistart = EIV_SELECTION_MULTISTART if multistart is None else multistart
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


def _gh_2d_log(mean_s, mean_t, c_ss, c_tt, c_st, sel, n_gh, quad=None, start=None):
    """ln int P_i(pass | x) N(x; mean, C) dx (numpy).  quad="adaptive" (default, see _adaptive_gh_log) or "plain":
    n_gh x n_gh Gauss-Hermite product rule on N(mean, C) in its Cholesky basis (s first).
    mean_*: shape (N, ...); c_*: scalars or broadcastable to mean_*."""
    quad = EIV_SELECTION_QUAD if quad is None else quad
    g, lnw = _gh_nodes(n_gh)
    if quad == "adaptive":
        f = lambda s, t: selection_interp(sel, s, t)  # noqa: E731
        a = _adaptive_gh_log(np, f, np.asarray(mean_s, float), np.asarray(mean_t, float), np.asarray(c_ss, float),
                             np.asarray(c_tt, float), np.asarray(c_st, float), g, lnw, sel["ds"], sel["dt"], start=start)
    elif quad == "plain":
        l11 = np.sqrt(c_ss)
        l21 = c_st / l11
        l22 = np.sqrt(np.maximum(c_tt - l21 * l21, 0.0))
        ex = (Ellipsis, None, None)
        s = mean_s[ex] + np.asarray(l11)[ex] * g[:, None]
        t = mean_t[ex] + np.asarray(l21)[ex] * g[:, None] + np.asarray(l22)[ex] * g[None, :]
        a = selection_interp(sel, s, t) + lnw[:, None] + lnw[None, :]
    else:
        raise ValueError(f"quad must be 'adaptive' or 'plain', got {quad!r}.")
    flat = a.reshape(a.shape[:-2] + (-1,))
    m = np.max(flat, axis=-1)
    return m + np.log(np.sum(np.exp(flat - m[..., None]), axis=-1))


def eiv_selection_log_prob(
    params,
    *,
    sel,
    dm_obs,
    m_att,
    v_mag,
    zeta=None,
    lnpsi_table,
    u0,
    du,
    lnpsi_rows=None,
    n_nodes=EIV_DEFAULT_NODES,
    n_gh=EIV_SELECTION_GH,
    l_mode="nodes",
    quad=None,
    s_obs=None,
    t_obs=None,
    **_ignored,
):
    """Per-object ln P(sel | m, z) of the variability selection (numpy reference).

    P(sel | m, z) = int dL p(L | m, z) int dx P_i(pass | x) N(x; xbar(L), Sigma), with p(L | m, z) the
    normalized latent-luminosity posterior of :func:`eiv_lf_conditional` (same K nodes and psi weights),
    xbar(L) = (sbar, tbar)(L) and Sigma = :func:`eiv_intrinsic_x_cov`.

    l_mode="nodes": the x integral at each of the K L-nodes (exact recipe).
    l_mode="moment": xbar is linear in L, so the L-mixture of N(xbar(L), Sigma) is replaced by one Gaussian with
    the same mean and covariance, N(xbar(E[L]), Sigma + Var(L) g g^T), g = d xbar / dL (cheap GPU recipe; exact
    when p(L | m, z) is Gaussian).
    """
    M0 = float(params["M0_agn"])
    alpha = float(params["alpha_agn"])
    beta = float(params["beta_agn"])
    tau0 = float(params[EIV_TAU0_PARAM])
    tau_l = float(params[EIV_TAU_LUM_PARAM])
    tz = _sel_tau_z_shift(params, zeta)
    c_ss, c_tt, c_st = eiv_intrinsic_x_cov(params)
    g, lnw = _gh_nodes(n_nodes)
    offs = np.sqrt(v_mag)[:, None] * g[None, :]
    lnprior = lnw[None, :] + _interp_rows(lnpsi_table, u0, du, m_att[:, None] + offs, rows=lnpsi_rows)
    lnq = lnprior - _logsumexp_rows(lnprior)[:, None]
    L = dm_obs[:, None] + offs
    if l_mode == "nodes":
        tbar = tau0 + tau_l * (L - EIV_TAU_LUM_PIVOT) + np.atleast_1d(tz)[:, None]
        sbar = (L - M0 - beta * tbar) / alpha
        st0 = None if s_obs is None else (s_obs[:, None], t_obs[:, None])
        a = lnq + _gh_2d_log(sbar, tbar, c_ss, c_tt, c_st, sel, n_gh, quad, start=st0)
        return _logsumexp_rows(a)
    if l_mode == "moment":
        q = np.exp(lnq)
        el = np.sum(q * L, axis=1)
        vl = np.clip(np.sum(q * (L - el[:, None]) ** 2, axis=1), 0.0, None)
        tm = tau0 + tau_l * (el - EIV_TAU_LUM_PIVOT) + tz
        sm = (el - M0 - beta * tm) / alpha
        gs, gt = (1.0 - beta * tau_l) / alpha, tau_l
        st0 = None if s_obs is None else (s_obs, t_obs)
        return _gh_2d_log(sm, tm, c_ss + gs * gs * vl, c_tt + gt * gt * vl, c_st + gs * gt * vl, sel, n_gh, quad, start=st0)
    raise ValueError(f"l_mode must be 'nodes' or 'moment', got {l_mode!r}.")


def _sel_posterior_affine(xp, sig, cm, xo_s, xo_t):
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


def eiv_selection_log_num(
    params,
    *,
    sel,
    dm_obs,
    m_att,
    v_mag,
    s_obs,
    t_obs,
    var_s,
    var_t,
    cov_st,
    zeta=None,
    lnpsi_table,
    u0,
    du,
    lnpsi_rows=None,
    n_nodes=EIV_DEFAULT_NODES,
    n_gh=EIV_SELECTION_GH,
    l_mode="nodes",
    quad=None,
    **_ignored,
):
    """Per-object ln of the numerator factor E[P_i(pass | x) | x_obs, m, z] for selection on the TRUE (s, t):

    ln [int dL p(L | m, z, x_obs) int dx P_i(x) N(x; mu(L), S)], with p(L | m, z, x_obs) the latent-L posterior of
    the data term (weights psi N(m) N(x_obs; xbar(L), Sigma + k^2 C)) and S, mu(L) of :func:`_sel_posterior_affine`.
    ln L_i = ln p(x_obs | m, z) + this - ln P(sel | m, z).  l_mode as in :func:`eiv_selection_log_prob`.
    """
    M0 = float(params["M0_agn"])
    alpha = float(params["alpha_agn"])
    beta = float(params["beta_agn"])
    tau0 = float(params[EIV_TAU0_PARAM])
    tau_l = float(params[EIV_TAU_LUM_PARAM])
    tz = _sel_tau_z_shift(params, zeta)
    k2 = np.exp(2.0 * float(params.get(EIV_LOG_ERR_SCALE_PARAM, 0.0)))
    sig = eiv_intrinsic_x_cov(params)
    cm = (k2 * var_s, k2 * var_t, k2 * cov_st)
    g, lnw = _gh_nodes(n_nodes)
    offs = np.sqrt(v_mag)[:, None] * g[None, :]
    lnprior = lnw[None, :] + _interp_rows(lnpsi_table, u0, du, m_att[:, None] + offs, rows=lnpsi_rows)
    L = dm_obs[:, None] + offs
    tbar = tau0 + tau_l * (L - EIV_TAU_LUM_PIVOT) + np.atleast_1d(tz)[:, None]
    sbar = (L - M0 - beta * tbar) / alpha
    t_ss, t_tt, t_st = sig[0] + cm[0], sig[1] + cm[1], sig[2] + cm[2]
    det = t_ss * t_tt - t_st * t_st
    rs, rt = s_obs[:, None] - sbar, t_obs[:, None] - tbar
    lnx = -0.5 * (t_tt[:, None] * rs * rs - 2 * t_st[:, None] * rs * rt + t_ss[:, None] * rt * rt) / det[:, None]
    lnx = lnx - 0.5 * np.log(det)[:, None]
    a = lnprior + lnx
    lnq = a - _logsumexp_rows(a)[:, None]
    (S_ss, S_tt, S_st), (A11, A12, A21, A22), (bs, bt) = _sel_posterior_affine(np, sig, cm, s_obs, t_obs)
    if l_mode == "nodes":
        mus = A11[:, None] * sbar + A12[:, None] * tbar + bs[:, None]
        mut = A21[:, None] * sbar + A22[:, None] * tbar + bt[:, None]
        return _logsumexp_rows(lnq + _gh_2d_log(mus, mut, S_ss[:, None], S_tt[:, None], S_st[:, None], sel, n_gh, quad))
    if l_mode == "moment":
        q = np.exp(lnq)
        el = np.sum(q * L, axis=1)
        vl = np.clip(np.sum(q * (L - el[:, None]) ** 2, axis=1), 0.0, None)
        tm = tau0 + tau_l * (el - EIV_TAU_LUM_PIVOT) + tz
        sm = (el - M0 - beta * tm) / alpha
        gs, gt = (1.0 - beta * tau_l) / alpha, tau_l
        hs, ht = A11 * gs + A12 * gt, A21 * gs + A22 * gt
        return _gh_2d_log(A11 * sm + A12 * tm + bs, A21 * sm + A22 * tm + bt, S_ss + hs * hs * vl, S_tt + ht * ht * vl,
                          S_st + hs * ht * vl, sel, n_gh, quad)
    raise ValueError(f"l_mode must be 'nodes' or 'moment', got {l_mode!r}.")
