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
