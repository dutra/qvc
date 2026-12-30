"""
Experimental JAX/NumPyro nested-sampling Hubble fit pipeline.

This mirrors the main ``hubble_fit.py`` pipeline as closely as practical while:

- evaluating the AGN+SN likelihood in JAX
- using a JAX-native completeness interpolation path
- sampling with NumPyro's nested sampler when the optional dependencies are installed

``jax_cosmo`` is treated as optional here. If it imports cleanly it can be used
for future cosmology backends, but the current implementation uses an internal
JAX distance integral so the fitter remains runnable even when the environment's
``jax_cosmo`` install is incomplete.

It intentionally reuses the existing QVC data loading, cuts, completeness map
construction, and plotting utilities so that the inputs/outputs remain aligned
with the NumPy/Dynesty pipeline.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import config as jax_config
    from jax.scipy.linalg import solve_triangular
    from jax.scipy.special import ndtr as jax_ndtr
except Exception:  # pragma: no cover - optional dependency
    jax = None
    jnp = None
    jax_config = None
    solve_triangular = None
    jax_ndtr = None

try:  # pragma: no cover - optional dependency
    import jax_cosmo as jc
except Exception:
    jc = None

try:  # pragma: no cover - optional dependency
    import numpyro
    import numpyro.distributions as dist
    from numpyro.contrib.nested_sampling import NestedSampler
except Exception:
    numpyro = None
    dist = None
    NestedSampler = None

from qvc.hubble.hubble_completeness_refactored import (
    COMPLETENESS_FHOST_COL,
    COMPLETENESS_MAG_COL,
    COMPLETENESS_MAG_ERR_COL,
    VALID_COMPLETENESS_MAGNITUDES,
    Completeness2D,
    Completeness3D,
    Completeness4D,
    get_completeness_function_2d,
    get_completeness_function_3d_fhost,
    get_completeness_function_4d_fhost_alpha,
    make_dm_function,
    normalize_completeness_magnitude,
    prepare_completeness_magnitude_columns,
)
from qvc.hubble.hubble_fit import (
    model_plot_path,
    DEFAULT_COMPLETENESS_SIM_FILE,
    SPEED_CHOICES,
    VALID_COMPLETENESS_MODES,
    Z_RANGE_SEMANTICS,
    _annotate_agn_fit_membership,
    _compute_direct_full_sample_completeness_summaries,
    _select_agn_fit_selection,
    completeness_checkpoint_metadata,
    canonical_prior_bounds_json,
    estimate_sky_box_area_deg2,
    generate_fresh_completeness_sim_file,
    make_run_tag,
    model_output_name,
    normalize_speed,
    record_completeness_support_metadata,
    record_completeness_tail_metadata,
    resolve_completeness_redshift_support,
    _validate_agn_pivot_context_for_reference,
    validate_completeness_mode,
    z_pivot_agn,
    z_pivot_sna,
)
from qvc.hubble.hubble_likelihood import (
    _cached_magnitude_integration_grid,
    _magnitude_integration_grid,
    _validate_observed_magnitude_support,
    log_likelihood,
)
from qvc.hubble.hubble_model import (
    AGN_PIVOT_RULE,
    DEFAULT_PRIOR_PROFILE,
    PRIOR_PROFILE_CHOICES,
    AgnPivotContext,
    agn_model_req_errs,
    agn_model_req_obs,
    agn_model_req_params,
    build_agn_pivot_context,
    get_model_params,
    normalize_prior_profile,
    validate_agn_observable_uncertainties,
)
from qvc.hubble.hubble_plotting import (
    HubblePosteriorDrawSelection,
    get_hubble_posterior_sample_indices,
    plot_blr_line_lags_vs_l2500,
    plot_completeness_diagnostics,
    plot_cosmo_corner,
    plot_delta_m_flux_recal_vs_redshift,
    plot_full_residuals_debiased_partial_controls,
    plot_hubble,
    plot_L2500_vs_sigma_tau_separate,
    plot_catalog_quantity_vs_sigma_tau_separate,
    plot_predicted_L2500_vs_sigmahat,
    plot_redshift_histograms,
    plot_sigma_uv_mpred_correction,
)
from qvc.hubble.cuts import (
    COMPLETENESS_MAGNITUDE_SUPPORT_MODES,
    DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE,
    COMPLETENESS_MAG_2500_MAX,
    COMPLETENESS_MAG_2500_MIN,
    COMPLETENESS_Z_MAX,
    COMPLETENESS_Z_MIN,
    CUT_TIER_CHOICES,
    SDSS_TARGET_SELECTION_CHOICES,
    normalize_cut_tier,
    normalize_sdss_target_selection,
)
from qvc.hubble.hubble_utils import (
    compute_age_universe_with_error,
    display_results_summary,
    get_qvc_result_dir,
    load_agn_data,
    load_pantheon_data,
    reduced_chi_squared,
    report_pivots,
    save_chains,
)


if jax_config is not None:  # pragma: no branch
    jax_config.update("jax_enable_x64", True)


def _require_jax_stack() -> None:
    missing = []
    if jax is None or jnp is None:
        missing.append("jax")
    if numpyro is None or dist is None or NestedSampler is None:
        missing.append("numpyro.contrib.nested_sampling")
    if missing:
        raise ImportError(
            "hubble_fit_jax.py requires optional dependencies that are not installed: "
            + ", ".join(missing)
        )


def _trapz_jax(y: jnp.ndarray, x: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    return jnp.trapezoid(y, x=x, axis=axis)


def _normal_logpdf(x: jnp.ndarray, loc: jnp.ndarray, scale: jnp.ndarray) -> jnp.ndarray:
    scale = jnp.maximum(scale, 1e-12)
    z = (x - loc) / scale
    return -0.5 * z**2 - jnp.log(scale) - 0.5 * jnp.log(2.0 * jnp.pi)


def _sigma_lens_from_dc_jax(z: jnp.ndarray, dc: jnp.ndarray, amp: float = 0.06, z_ref: float = 1.0, power: float = 1.5) -> jnp.ndarray:
    z = jnp.asarray(z)
    dc_ref = jnp.interp(jnp.asarray([z_ref]), z, dc, left=dc[0], right=dc[-1])[0]
    ratio = jnp.clip(dc / jnp.maximum(dc_ref, 1e-12), 0.0)
    return amp * ratio**power


def _convert_wpwa_to_w0(params: dict[str, Any], zp: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    ap = 1.0 / (1.0 + zp)
    wp = params["wp"]
    wa = params["wa"]
    w0 = wp - (1.0 - ap) * wa
    return w0, wa


def _ez_inv_flat_jax(z: jnp.ndarray, params: dict[str, Any], cosmo_model: str, zp: float) -> jnp.ndarray:
    Om0 = params["Om0"]
    Ode0 = 1.0 - Om0
    if cosmo_model == "FlatLambdaCDM":
        w0 = -1.0
        wa = 0.0
    elif cosmo_model == "FlatwCDM":
        w0 = params["w0"]
        wa = 0.0
    elif cosmo_model == "Flatw0waCDM":
        w0 = params["w0"]
        wa = params["wa"]
    elif cosmo_model == "FlatwpwaCDM":
        w0, wa = _convert_wpwa_to_w0(params, zp)
    else:
        raise ValueError(f"Unsupported cosmo_model={cosmo_model!r} for JAX pipeline.")
    zp1 = 1.0 + z
    de = zp1 ** (3.0 * (1.0 + w0 + wa)) * jnp.exp(-3.0 * wa * z / zp1)
    ez2 = Om0 * zp1**3 + Ode0 * de
    return jax.lax.rsqrt(jnp.maximum(ez2, 1e-18))


def _comoving_distance_jax(
    z: jnp.ndarray,
    params: dict[str, Any],
    cosmo_model: str,
    zp: float,
) -> jnp.ndarray:
    """Return line-of-sight comoving distance in Mpc."""
    z = jnp.asarray(z)
    H0 = params["H0"]
    c_kms = 299792.458

    def one_distance(zi):
        grid = jnp.linspace(0.0, jnp.maximum(zi, 1e-8), 256)
        integrand = _ez_inv_flat_jax(grid, params, cosmo_model, zp)
        return (c_kms / H0) * _trapz_jax(integrand, grid, axis=0)

    return jax.vmap(one_distance)(z)


def _distance_modulus_from_redshifts_jax(
    z_distance: jnp.ndarray,
    z_photon: jnp.ndarray,
    params: dict[str, Any],
    cosmo_model: str,
    zp: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return distance modulus using separate distance and photon redshifts."""
    z_distance = jnp.asarray(z_distance)
    z_photon = jnp.asarray(z_photon)
    dc = _comoving_distance_jax(z_distance, params, cosmo_model, zp)
    dl = dc * (1.0 + z_photon)
    mu = 5.0 * jnp.log10(jnp.maximum(dl, 1e-12)) + 25.0
    return mu, dc


def _distance_modulus_jax(z: jnp.ndarray, params: dict[str, Any], cosmo_model: str, zp: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return distance modulus and comoving distance for a single redshift."""
    return _distance_modulus_from_redshifts_jax(
        z,
        z,
        params,
        cosmo_model,
        zp,
    )


def _sigma_mu_from_z_err_jax(
    z: jnp.ndarray,
    z_err: jnp.ndarray,
    params: dict[str, Any],
    cosmo_model: str,
    zp: float,
) -> jnp.ndarray:
    z = jnp.asarray(z)
    z_err = jnp.asarray(z_err)
    z_lo = jnp.maximum(z - z_err, 1e-8)
    z_hi = jnp.maximum(z + z_err, z_lo + 1e-8)
    mu_lo, _ = _distance_modulus_jax(z_lo, params, cosmo_model, zp)
    mu_hi, _ = _distance_modulus_jax(z_hi, params, cosmo_model, zp)
    sigma_mu = 0.5 * jnp.abs(mu_hi - mu_lo)
    return jnp.where(jnp.isfinite(z_err) & (z_err > 0.0), sigma_mu, 0.0)


def _prepare_completeness_for_jax(
    completeness_params, *, selection_magnitude=None, selection_redshift=None
):
    if completeness_params is None:
        return None
    model = completeness_params[0]
    magnitude_grid = np.asarray(completeness_params[1], dtype=float)
    magnitude_support = getattr(
        model,
        "magnitude_support",
        (float(magnitude_grid[0]), float(magnitude_grid[-1])),
    )
    integration_grid = _cached_magnitude_integration_grid(
        model, magnitude_grid, magnitude_support
    )
    if selection_magnitude is not None:
        _validate_observed_magnitude_support(selection_magnitude, magnitude_support)
    if selection_redshift is not None:
        redshift = np.asarray(selection_redshift, dtype=float)
        outside = np.isfinite(redshift) & (
            (redshift < model.z_centers[0]) | (redshift > model.z_centers[-1])
        )
        if np.any(outside):
            raise ValueError(
                "JAX completeness redshifts lie outside the strict interpolation "
                f"range [{model.z_centers[0]}, {model.z_centers[-1]}]."
            )
    support_payload = {
        "magnitude_support": jnp.asarray(magnitude_support),
        "redshift_support": jnp.asarray(
            getattr(model, "redshift_support", (model.z_centers[0], model.z_centers[-1]))
        ),
        "integration_mag_grid": jnp.asarray(integration_grid),
        "map_magnitude_bounds": jnp.asarray([model.mag_min, model.mag_max]),
        "faint_tail_decay": jnp.asarray(
            model.faint_tail_decay
            if getattr(model, "faint_tail_decay", None) is not None
            else np.zeros_like(model.z_centers, dtype=float)
        ),
        "has_magnitude_tails": bool(
            getattr(model, "magnitude_support_mode", "hard-cut") == "tails"
        ),
    }
    if isinstance(model, Completeness3D):
        cube = jnp.asarray(model._interp.values)
        return {
            **support_payload,
            "mode": "3d_fhost",
            "mag_centers": jnp.asarray(model.mag_centers),
            "z_centers": jnp.asarray(model.z_centers),
            "fhost_centers": jnp.asarray(model.fhost_centers),
            "cube": cube,
            "sigma": jnp.asarray(float(completeness_params[-2])),
        }
    if isinstance(model, Completeness4D):
        cube = jnp.asarray(model._interp.values)
        return {
            **support_payload,
            "mode": "4d_fhost_alpha",
            "mag_centers": jnp.asarray(model.mag_centers),
            "z_centers": jnp.asarray(model.z_centers),
            "fhost_centers": jnp.asarray(model.fhost_centers),
            "alpha_centers": jnp.asarray(model.alpha_centers),
            "cube": cube,
            "sigma": jnp.asarray(float(completeness_params[-3])),
        }
    if isinstance(model, Completeness2D):
        cmap = jnp.asarray(model._interp.values)
        return {
            **support_payload,
            "mode": "2d",
            "mag_centers": jnp.asarray(model.mag_centers),
            "z_centers": jnp.asarray(model.z_centers),
            "cube": cmap,
            "sigma": jnp.asarray(float(completeness_params[-1])),
        }
    raise TypeError(f"Unsupported completeness model type: {type(model)!r}")


def _interp_regular_2d(x, y, x_grid, y_grid, values):
    dx = x_grid[1] - x_grid[0]
    dy = y_grid[1] - y_grid[0]
    ux = (x - x_grid[0]) / dx
    uy = (y - y_grid[0]) / dy
    valid = (
        jnp.isfinite(ux) & jnp.isfinite(uy)
        & (ux >= 0.0) & (ux <= (x_grid.shape[0] - 1))
        & (uy >= 0.0) & (uy <= (y_grid.shape[0] - 1))
    )
    ix = jnp.clip(jnp.floor(ux).astype(jnp.int32), 0, x_grid.shape[0] - 2)
    iy = jnp.clip(jnp.floor(uy).astype(jnp.int32), 0, y_grid.shape[0] - 2)
    tx = jnp.clip(ux - ix, 0.0, 1.0)
    ty = jnp.clip(uy - iy, 0.0, 1.0)
    v00 = values[ix, iy]
    v10 = values[ix + 1, iy]
    v01 = values[ix, iy + 1]
    v11 = values[ix + 1, iy + 1]
    interp = (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )
    return jnp.where(valid, jnp.clip(interp, 0.0, 1.0), 0.0)


def _interp_regular_3d(x, y, z, x_grid, y_grid, z_grid, values):
    dx = x_grid[1] - x_grid[0]
    dy = y_grid[1] - y_grid[0]
    dz = z_grid[1] - z_grid[0]
    ux = (x - x_grid[0]) / dx
    uy = (y - y_grid[0]) / dy
    uz = (z - z_grid[0]) / dz
    valid = (
        jnp.isfinite(ux)
        & jnp.isfinite(uy)
        & (ux >= 0.0) & (ux <= (x_grid.shape[0] - 1))
        & (uy >= 0.0) & (uy <= (y_grid.shape[0] - 1))
        & (uz >= 0.0) & (uz <= (z_grid.shape[0] - 1))
    )
    ix = jnp.clip(jnp.floor(ux).astype(jnp.int32), 0, x_grid.shape[0] - 2)
    iy = jnp.clip(jnp.floor(uy).astype(jnp.int32), 0, y_grid.shape[0] - 2)
    iz = jnp.clip(jnp.floor(uz).astype(jnp.int32), 0, z_grid.shape[0] - 2)
    tx = jnp.clip(ux - ix, 0.0, 1.0)
    ty = jnp.clip(uy - iy, 0.0, 1.0)
    tz = jnp.clip(uz - iz, 0.0, 1.0)

    c000 = values[ix, iy, iz]
    c100 = values[ix + 1, iy, iz]
    c010 = values[ix, iy + 1, iz]
    c110 = values[ix + 1, iy + 1, iz]
    c001 = values[ix, iy, iz + 1]
    c101 = values[ix + 1, iy, iz + 1]
    c011 = values[ix, iy + 1, iz + 1]
    c111 = values[ix + 1, iy + 1, iz + 1]
    interp = (
        c000 * (1 - tx) * (1 - ty) * (1 - tz)
        + c100 * tx * (1 - ty) * (1 - tz)
        + c010 * (1 - tx) * ty * (1 - tz)
        + c110 * tx * ty * (1 - tz)
        + c001 * (1 - tx) * (1 - ty) * tz
        + c101 * tx * (1 - ty) * tz
        + c011 * (1 - tx) * ty * tz
        + c111 * tx * ty * tz
    )
    return jnp.where(valid, jnp.clip(interp, 0.0, 1.0), 0.0)


def _interp_regular_4d(x, y, z, w, x_grid, y_grid, z_grid, w_grid, values):
    dx = x_grid[1] - x_grid[0]
    dy = y_grid[1] - y_grid[0]
    dz = z_grid[1] - z_grid[0]
    dw = w_grid[1] - w_grid[0]
    ux = (x - x_grid[0]) / dx
    uy = (y - y_grid[0]) / dy
    uz = (z - z_grid[0]) / dz
    uw = (w - w_grid[0]) / dw
    valid = (
        jnp.isfinite(ux)
        & jnp.isfinite(uy)
        & (ux >= 0.0) & (ux <= (x_grid.shape[0] - 1))
        & (uy >= 0.0) & (uy <= (y_grid.shape[0] - 1))
        & (uz >= 0.0) & (uz <= (z_grid.shape[0] - 1))
        & (uw >= 0.0) & (uw <= (w_grid.shape[0] - 1))
    )
    ix = jnp.clip(jnp.floor(ux).astype(jnp.int32), 0, x_grid.shape[0] - 2)
    iy = jnp.clip(jnp.floor(uy).astype(jnp.int32), 0, y_grid.shape[0] - 2)
    iz = jnp.clip(jnp.floor(uz).astype(jnp.int32), 0, z_grid.shape[0] - 2)
    iw = jnp.clip(jnp.floor(uw).astype(jnp.int32), 0, w_grid.shape[0] - 2)
    tx = jnp.clip(ux - ix, 0.0, 1.0)
    ty = jnp.clip(uy - iy, 0.0, 1.0)
    tz = jnp.clip(uz - iz, 0.0, 1.0)
    tw = jnp.clip(uw - iw, 0.0, 1.0)

    out = 0.0
    for ox in (0, 1):
        wx = tx if ox else (1.0 - tx)
        for oy in (0, 1):
            wy = ty if oy else (1.0 - ty)
            for oz in (0, 1):
                wz = tz if oz else (1.0 - tz)
                for ow in (0, 1):
                    ww = tw if ow else (1.0 - tw)
                    out = out + (
                        values[ix + ox, iy + oy, iz + oz, iw + ow]
                        * wx * wy * wz * ww
                    )
    return jnp.where(valid, jnp.clip(out, 0.0, 1.0), 0.0)


def _piecewise_linear_gaussian_mass_jax(nodes, p_det, mean, sigma):
    """Exact int N(m; mean, sigma) p(m) dm for p linear between nodes (last axis).

    Same closed form as the NumPy likelihood's
    ``_piecewise_linear_gaussian_moments``, so both are independent of the
    map's bin size and agree to rounding.
    """
    t = (nodes - mean) / sigma
    tail = jax_ndtr(-jnp.abs(t))
    cdf = jnp.where(t < 0.0, tail, 1.0 - tail)
    upper = jnp.where(t > 0.0, tail, 1.0 - tail)
    pdf = jnp.exp(-0.5 * t * t) / jnp.sqrt(2.0 * jnp.pi)
    a, b = t[..., :-1], t[..., 1:]
    j0 = jnp.where(a > 0.0, upper[..., :-1] - upper[..., 1:], cdf[..., 1:] - cdf[..., :-1])
    j1 = pdf[..., :-1] - pdf[..., 1:]
    p_det = jnp.broadcast_to(p_det, t.shape)
    width = b - a
    positive = width > 0.0
    slope = jnp.where(
        positive, (p_det[..., 1:] - p_det[..., :-1]) / jnp.where(positive, width, 1.0), 0.0
    )
    offset = p_det[..., :-1] - slope * a
    return jnp.sum(offset * j0 + slope * j1, axis=-1)


def _completeness_loglike_jax(m_model, mu_err, z, completeness, f_host_2500_psf, alpha_lambda):
    if completeness is None:
        return 0.0
    m_grid = completeness.get("integration_mag_grid", completeness["mag_centers"])
    map_m_grid = m_grid
    sigma = completeness["sigma"]
    sig = jnp.sqrt(mu_err[:, None] ** 2 + sigma**2)
    if completeness["mode"] == "4d_fhost_alpha":
        p_det = _interp_regular_4d(
            map_m_grid[None, :],
            z[:, None],
            f_host_2500_psf[:, None],
            alpha_lambda[:, None],
            completeness["mag_centers"],
            completeness["z_centers"],
            completeness["fhost_centers"],
            completeness["alpha_centers"],
            completeness["cube"],
        )
    elif completeness["mode"] == "3d_fhost":
        p_det = _interp_regular_3d(
            map_m_grid[None, :],
            z[:, None],
            f_host_2500_psf[:, None],
            completeness["mag_centers"],
            completeness["z_centers"],
            completeness["fhost_centers"],
            completeness["cube"],
        )
    else:
        p_det = _interp_regular_2d(
            map_m_grid[None, :],
            z[:, None],
            completeness["mag_centers"],
            completeness["z_centers"],
            completeness["cube"],
        )
    Z = _piecewise_linear_gaussian_mass_jax(m_grid[None, :], p_det, m_model[:, None], sig)
    if completeness.get("has_magnitude_tails", False):
        support = completeness["magnitude_support"]
        map_bounds = completeness["map_magnitude_bounds"]
        edge_magnitudes = map_bounds[None, :]
        if completeness["mode"] == "4d_fhost_alpha":
            edge_probability = _interp_regular_4d(
                edge_magnitudes,
                z[:, None],
                f_host_2500_psf[:, None],
                alpha_lambda[:, None],
                completeness["mag_centers"], completeness["z_centers"],
                completeness["fhost_centers"], completeness["alpha_centers"],
                completeness["cube"],
            )
        elif completeness["mode"] == "3d_fhost":
            edge_probability = _interp_regular_3d(
                edge_magnitudes,
                z[:, None],
                f_host_2500_psf[:, None],
                completeness["mag_centers"], completeness["z_centers"],
                completeness["fhost_centers"], completeness["cube"],
            )
        else:
            edge_probability = _interp_regular_2d(
                edge_magnitudes,
                z[:, None],
                completeness["mag_centers"], completeness["z_centers"],
                completeness["cube"],
            )
        sigma_1d = jnp.sqrt(mu_err**2 + completeness["sigma"] ** 2)
        a = (support[0] - m_model) / sigma_1d
        b = (map_bounds[0] - m_model) / sigma_1d
        Z = Z + edge_probability[:, 0] * (jax_ndtr(b) - jax_ndtr(a))
        decay = jnp.interp(z, completeness["z_centers"], completeness["faint_tail_decay"])
        shifted = m_model - decay * sigma_1d**2
        amplitude = edge_probability[:, 1] * jnp.exp(
            jnp.clip(
                decay * (map_bounds[1] - m_model)
                + 0.5 * (decay * sigma_1d) ** 2,
                -700.0,
                700.0,
            )
        )
        faint_a = (map_bounds[1] - shifted) / sigma_1d
        faint_b = (support[1] - shifted) / sigma_1d
        Z = Z + amplitude * (jax_ndtr(faint_b) - jax_ndtr(faint_a))
    return jnp.sum(jnp.log(jnp.clip(Z, 1e-300)))


def _prepare_agn_arrays(
    agn_data: dict[str, np.ndarray],
    *,
    agn_pivot_context: AgnPivotContext,
) -> dict[str, jnp.ndarray]:
    if agn_pivot_context is None:
        raise ValueError("AGN array preparation requires an explicit AgnPivotContext.")
    out = {k: jnp.asarray(v) for k, v in agn_data.items() if k != "object_id"}
    out["object_id"] = np.asarray(agn_data["object_id"]).astype(str)
    obs = jnp.stack([out[k] for k in agn_model_req_obs], axis=0)
    err_numpy = np.stack(
        [np.asarray(agn_data[k], dtype=float) for k in agn_model_req_errs],
        axis=0,
    )
    validate_agn_observable_uncertainties(
        err_numpy,
        object_ids=out["object_id"],
    )
    err = jnp.asarray(err_numpy)
    pivots = jnp.asarray(
        agn_pivot_context.as_array(
            use_alpha_lambda_term=False,
            use_eta_sigma_term=False,
        )
    )
    out["_obs_arr"] = obs
    out["_err_arr"] = err
    out["_pivot_arr"] = pivots
    return out


def _prepare_pantheon_arrays(pantheon_data: dict[str, np.ndarray], L, lower, logdet):
    required = {
        "zHD",
        "zHEL",
        "m_b_corr",
        "IS_CALIBRATOR",
        "CEPH_DIST",
        "MU_SH0ES_ERR_DIAG",
    }
    missing = required - set(pantheon_data)
    if missing:
        raise KeyError(
            "Pantheon JAX likelihood is missing required fields "
            f"{sorted(missing)}; zHEL has no zHD fallback."
        )

    z_hd = np.asarray(pantheon_data["zHD"], dtype=float)
    z_hel = np.asarray(pantheon_data["zHEL"], dtype=float)
    if z_hd.shape != z_hel.shape:
        raise ValueError(
            "Pantheon zHD and zHEL must have identical shapes; "
            f"got {z_hd.shape} and {z_hel.shape}."
        )
    if not np.all(np.isfinite(z_hd)):
        raise ValueError("Pantheon zHD must contain only finite values.")
    if not np.all(np.isfinite(z_hel)):
        raise ValueError("Pantheon zHEL must contain only finite values.")

    return {
        "zHD": jnp.asarray(z_hd),
        "zHEL": jnp.asarray(z_hel),
        "m_b_corr": jnp.asarray(pantheon_data["m_b_corr"]),
        "IS_CALIBRATOR": jnp.asarray(np.asarray(pantheon_data["IS_CALIBRATOR"], dtype=bool)),
        "CEPH_DIST": jnp.asarray(pantheon_data["CEPH_DIST"]),
        "MU_SH0ES_ERR_DIAG": jnp.asarray(pantheon_data["MU_SH0ES_ERR_DIAG"]),
        "_sna_L": jnp.asarray(L),
        "_sna_lower": bool(lower),
        "_sna_logdet": jnp.asarray(float(logdet)),
    }


def _agn_model_jax(params_vec, obs_arr, pivot_arr):
    M0_agn, alpha_agn, beta_agn = params_vec
    log_sigma_uv = obs_arr[agn_model_req_obs.index("log_sigma_uv")]
    log_tau_uv = obs_arr[agn_model_req_obs.index("log_tau_uv_rf")]
    sig_piv = pivot_arr[agn_model_req_obs.index("log_sigma_uv")]
    tau_piv = pivot_arr[agn_model_req_obs.index("log_tau_uv_rf")]
    return M0_agn + alpha_agn * (log_sigma_uv - sig_piv) + beta_agn * (log_tau_uv - tau_piv)


def _agn_model_err_jax(params_vec, err_arr):
    _, alpha_agn, beta_agn = params_vec
    sig_std = err_arr[agn_model_req_errs.index("log_sigma_uv_std_psd")]
    tau_std = err_arr[agn_model_req_errs.index("log_tau_uv_rf_std_psd")]
    cov = err_arr[agn_model_req_errs.index("log_sigma_uv_log_tau_uv_rf_cov_psd")]
    var = (alpha_agn * sig_std) ** 2 + (beta_agn * tau_std) ** 2 + 2.0 * alpha_agn * beta_agn * cov
    return jnp.sqrt(jnp.maximum(var, 0.0))


def _pack_param_dict(theta: jnp.ndarray, model_labels: list[str]) -> dict[str, jnp.ndarray]:
    return {k: theta[i] for i, k in enumerate(model_labels)}


def _log_likelihood_jax(
    theta: jnp.ndarray,
    *,
    model_labels: list[str],
    cosmo_model: str,
    agn_data_jax: dict[str, Any],
    pantheon_jax: dict[str, Any],
    completeness_jax: dict[str, Any] | None,
    only_sna: bool,
    only_agn: bool,
    use_ceph_dist_calibration: bool,
    early_de_guard: bool,
) -> jnp.ndarray:
    params = _pack_param_dict(theta, model_labels)
    if early_de_guard and cosmo_model == "Flatw0waCDM":
        early_de_ok = params["w0"] + params["wa"] < 0.0
    else:
        early_de_ok = True

    if only_agn:
        ll_sn = 0.0
    else:
        z_sn_hd = pantheon_jax["zHD"]
        z_sn_hel = pantheon_jax["zHEL"]
        is_cal = pantheon_jax["IS_CALIBRATOR"]
        mu_sn, _ = _distance_modulus_from_redshifts_jax(
            z_sn_hd,
            z_sn_hel,
            params,
            cosmo_model,
            z_pivot_agn,
        )
        if use_ceph_dist_calibration:
            mu_sn = jnp.where(is_cal, pantheon_jax["CEPH_DIST"], mu_sn)
        res_sn = pantheon_jax["m_b_corr"] - (mu_sn + params["M0_sn"])
        y = solve_triangular(pantheon_jax["_sna_L"], res_sn, lower=pantheon_jax["_sna_lower"])
        ll_sn = -0.5 * jnp.dot(y, y) - 0.5 * pantheon_jax["_sna_logdet"] - 0.5 * res_sn.shape[0] * jnp.log(2.0 * jnp.pi)
    if only_sna:
        return jnp.where(early_de_ok, ll_sn, -jnp.inf)

    agn_param_vec = jnp.stack([params[k] for k in agn_model_req_params], axis=0)
    M_pred = _agn_model_jax(agn_param_vec, agn_data_jax["_obs_arr"], agn_data_jax["_pivot_arr"])
    M_pred_err = _agn_model_err_jax(agn_param_vec, agn_data_jax["_err_arr"])
    z_agn = agn_data_jax["z"]
    mu_cosmo, dc = _distance_modulus_jax(z_agn, params, cosmo_model, z_pivot_agn)
    sigma_lens = _sigma_lens_from_dc_jax(z_agn, dc)
    sigma_mu_z = _sigma_mu_from_z_err_jax(
        z_agn,
        agn_data_jax["z_err"],
        params,
        cosmo_model,
        z_pivot_agn,
    )
    mu_err = jnp.sqrt(
        agn_data_jax["apparent_mag_2500_err"] ** 2
        + M_pred_err**2
        + sigma_mu_z**2
        + sigma_lens**2
        + jnp.exp(params["log_f"]) ** 2
    )
    mu_pred = agn_data_jax["apparent_mag_2500"] - M_pred
    ll_agn = jnp.sum(_normal_logpdf(mu_pred - mu_cosmo, 0.0, mu_err))

    m_model = M_pred + mu_cosmo
    if completeness_jax is not None:
        selection_magnitude = agn_data_jax[COMPLETENESS_MAG_COL]
        selection_magnitude_error = agn_data_jax[COMPLETENESS_MAG_ERR_COL]
        attenuation_offset = (
            selection_magnitude - agn_data_jax["apparent_mag_2500"]
        )
        selection_model_magnitude = m_model + attenuation_offset
        non_magnitude_variance = jnp.maximum(
            mu_err**2 - agn_data_jax["apparent_mag_2500_err"] ** 2,
            0.0,
        )
        selection_total_error = jnp.sqrt(
            non_magnitude_variance + selection_magnitude_error**2
        )
        f_host_2500_psf = agn_data_jax.get(COMPLETENESS_FHOST_COL)
        ll_comp = _completeness_loglike_jax(
            selection_model_magnitude,
            selection_total_error,
            z_agn,
            completeness_jax,
            f_host_2500_psf,
            agn_data_jax.get("alpha_lambda"),
        )
    else:
        ll_comp = 0.0
    return jnp.where(early_de_ok, ll_sn + ll_agn - ll_comp, -jnp.inf)


def _build_numpyro_nested_model(model_labels, priors, loglike_fn):
    _require_jax_stack()

    def model():
        theta = []
        for label in model_labels:
            low, high = priors[label]
            theta.append(
                numpyro.sample(
                    label,
                    dist.Uniform(
                        low=jnp.asarray(low, dtype=jnp.float64),
                        high=jnp.asarray(high, dtype=jnp.float64),
                    ),
                )
            )
        theta = jnp.stack(theta, axis=0)
        numpyro.factor("log_like", loglike_fn(theta))

    return model


def _run_numpyro_nested(model, model_labels, *, seed: int, num_live_points: int, max_samples: int, dlogz: float):
    key = jax.random.PRNGKey(seed)
    constructor_kwargs = {"num_live_points": num_live_points, "verbose": True}
    termination_kwargs = {"dlogZ": dlogz}
    if max_samples is not None:
        termination_kwargs["max_samples"] = max_samples

    ns = NestedSampler(
        model,
        constructor_kwargs=constructor_kwargs,
        termination_kwargs=termination_kwargs,
    )
    ns.run(key)

    sample_key = jax.random.PRNGKey(seed + 1)
    flat_samples = None
    results = getattr(ns, "_results", None)
    total_num_samples = None
    if results is not None and hasattr(results, "total_num_samples"):
        total_num_samples = int(np.asarray(results.total_num_samples))
    for kwargs in (
        {"rng_key": sample_key, "num_samples": total_num_samples, "group_by_chain": False},
        {"rng_key": sample_key, "num_samples": total_num_samples},
        {"rng_key": sample_key, "group_by_chain": False},
        {"rng_key": sample_key},
        {},
    ):
        try:
            if kwargs.get("num_samples") is None:
                continue
            samples = ns.get_samples(**kwargs)
            flat_samples = np.column_stack([np.asarray(samples[label]) for label in model_labels])
            break
        except TypeError:
            continue
    if flat_samples is None and hasattr(ns, "get_weighted_samples"):
        weighted_samples, _ = ns.get_weighted_samples()
        flat_samples = np.column_stack([np.asarray(weighted_samples[label]) for label in model_labels])
    if flat_samples is None and results is not None and hasattr(results, "samples"):
        flat_samples = np.column_stack([np.asarray(results.samples[label]) for label in model_labels])
    if flat_samples is None:
        raise RuntimeError("Could not extract posterior samples from NumPyro NestedSampler.")

    logZ = None
    logZerr = None
    if results is not None:
        for key_name in ("log_Z_mean", "logZ", "log_z", "log_evidence"):
            if hasattr(results, key_name):
                arr = np.asarray(getattr(results, key_name))
                logZ = float(arr[-1] if arr.ndim > 0 else arr)
                break
        for key_name in ("log_Z_uncert", "logZerr", "log_z_err", "log_evidence_err"):
            if hasattr(results, key_name):
                arr = np.asarray(getattr(results, key_name))
                logZerr = float(arr[-1] if arr.ndim > 0 else arr)
                break
    extra_fields = None
    for getter in ("get_extra_fields",):
        if hasattr(ns, getter):
            try:
                extra_fields = getattr(ns, getter)()
            except TypeError:
                extra_fields = None
            if extra_fields:
                break
    if isinstance(extra_fields, dict):
        for key_name in ("logZ", "log_z", "log_evidence"):
            if key_name in extra_fields:
                arr = np.asarray(extra_fields[key_name])
                logZ = float(arr[-1] if arr.ndim > 0 else arr)
                break
        for key_name in ("logZerr", "log_z_err", "log_evidence_err"):
            if key_name in extra_fields:
                arr = np.asarray(extra_fields[key_name])
                logZerr = float(arr[-1] if arr.ndim > 0 else arr)
                break
    return ns, flat_samples, logZ, logZerr


def _nested_speed_preset(speed: str, ndim: int) -> tuple[int, int, float]:
    """Match the Dynesty speed presets as closely as practical for NumPyro."""
    speed = normalize_speed(speed)
    if speed == "fastest":
        return 20, 10_000, 10.0
    if speed == "production":
        return max(1000, 50 * ndim), 500_000, 0.01
    # NumPyro has no Dynesty batch/effective-sample controls; reuse quick.
    if speed in {"quicker", "quick"}:
        return 25, 10_000, 0.01
    if speed == "medium":
        return 175, 75_000, 0.01
    if speed == "standard":
        return 250, 100_000, 0.01
    raise ValueError(f"Unknown speed preset: {speed!r}")


def _compute_numpy_blobs_from_samples(
    flat_samples,
    *,
    model_labels,
    agn_data,
    pantheon_data,
    _sna_L,
    _sna_Lower,
    _sna_LogdetCov,
    cosmo_model,
    completeness_params,
    z_pivot_agn,
    agn_pivot_context: AgnPivotContext,
    only_sna,
    only_agn,
    disable_ceph_dist_calibration,
    use_planck_h0_prior,
    use_planck_om_prior,
    prior_profile=DEFAULT_PRIOR_PROFILE,
    early_de_guard=False,
):
    logls = []
    blobs = []
    for theta in np.asarray(flat_samples, dtype=float):
        logl, blob = log_likelihood(
            theta,
            agn_data=agn_data,
            pantheon_data=pantheon_data,
            _sna_L=_sna_L,
            _sna_Lower=_sna_Lower,
            _sna_LogdetCov=_sna_LogdetCov,
            cosmo_model=cosmo_model,
            completeness_params=completeness_params,
            z_pivot_agn=z_pivot_agn,
            agn_pivot_context=agn_pivot_context,
            agn_calibrators_data=None,
            use_planck_h0_prior=use_planck_h0_prior,
            use_planck_om_prior=use_planck_om_prior,
            prior_profile=prior_profile,
            use_ceph_dist_calibration=not disable_ceph_dist_calibration,
            early_de_guard=early_de_guard,
            only_sna=only_sna,
            only_agn=only_agn,
            use_full_cov=True,
            eiv_mode="none",  # the JAX backend has only the forward likelihood
        )
        logls.append(float(logl))
        blobs.append(np.asarray(blob, dtype=float))
    logls = np.asarray(logls, dtype=float)
    blobs = np.asarray(blobs, dtype=float)
    return logls, blobs


def run_single_jax(
    df_agn,
    df_agn_all,
    df_pantheon,
    _sna_L,
    _sna_Lower,
    _sna_LogdetCov,
    *,
    cosmo_model="Flatw0waCDM",
    completeness=True,
    plot_completeness=False,
    z_range=(0.44, 3.16),
    speed="fastest",
    prefix="default_jax",
    completeness_sim_file=DEFAULT_COMPLETENESS_SIM_FILE,
    completeness_mode="2d",
    completeness_magnitude="dereddened",
    only_sna=False,
    N=None,
    uniform_redshift_distribution=False,
    disable_ceph_dist_calibration=False,
    use_planck_h0_prior=False,
    use_planck_om_prior=False,
    prior_profile=DEFAULT_PRIOR_PROFILE,
    only_agn=False,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_redshift_log_f_term=False,
    early_de_guard=False,
    seed=42,
    agn_pivot_context=None,
    df_agn_completeness_parent=None,
):
    _require_jax_stack()
    if use_alpha_lambda_term:
        raise NotImplementedError("run_single_jax does not support --fit_alpha_lambda_term yet.")
    if use_redshift_mean_term:
        raise NotImplementedError("JAX fitting does not support mean redshift evolution.")
    if use_eta_sigma_term:
        raise NotImplementedError("run_single_jax does not support --fit_eta_sigma_term yet.")
    if use_redshift_log_f_term:
        raise NotImplementedError("run_single_jax does not support --fit_redshift_log_f_term yet.")
    validate_completeness_mode(completeness_mode)
    completeness_magnitude = normalize_completeness_magnitude(
        completeness_magnitude
    )
    if completeness:
        df_agn = prepare_completeness_magnitude_columns(
            df_agn,
            completeness_magnitude,
        )
        df_agn_all = prepare_completeness_magnitude_columns(
            df_agn_all,
            completeness_magnitude,
        )
    speed = normalize_speed(speed)
    prior_profile = normalize_prior_profile(prior_profile)
    if only_sna and only_agn:
        raise ValueError("only_sna and only_agn cannot both be True.")
    use_planck_h0_prior = use_planck_h0_prior or disable_ceph_dist_calibration

    run_tag = make_run_tag(
        cosmo_model,
        only_sna,
        speed,
        N,
        z_range,
        only_agn=only_agn,
        completeness=completeness,
        completeness_mode=completeness_mode,
        completeness_magnitude=completeness_magnitude,
        completeness_magnitude_support_mode=df_agn.attrs.get(
            "completeness_magnitude_support_mode", "hard-cut"
        ),
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        use_alpha_lambda_term=False,
        use_eta_sigma_term=False,
        pivot_rule=(
            agn_pivot_context.rule
            if agn_pivot_context is not None
            else AGN_PIVOT_RULE
        ),
    )
    plot_path = model_plot_path(prefix, cosmo_model, only_sna=only_sna, only_agn=only_agn)
    os.makedirs(plot_path, exist_ok=True)
    print("Saving plots to", plot_path)
    if completeness:
        print(
            "Completeness magnitude: "
            f"{completeness_magnitude} "
            f"({df_agn.attrs['completeness_magnitude_source']})."
        )

    df_agn_fit = _select_agn_fit_selection(
        df_agn,
        z_range=z_range,
        N=N,
        uniform_redshift_distribution=uniform_redshift_distribution,
    )
    if df_agn_completeness_parent is None:
        df_agn_completeness_parent = df_agn
    elif completeness:
        df_agn_completeness_parent = prepare_completeness_magnitude_columns(
            df_agn_completeness_parent, completeness_magnitude
        )
    df_agn_plot = _annotate_agn_fit_membership(df_agn, df_agn_fit, z_range)
    completeness_z_range = (
        resolve_completeness_redshift_support(df_agn_completeness_parent, z_range)
        if completeness
        else None
    )
    if completeness:
        record_completeness_support_metadata(
            (df_agn, df_agn_all, df_agn_completeness_parent),
            magnitude_support=(
                COMPLETENESS_MAG_2500_MIN,
                COMPLETENESS_MAG_2500_MAX,
            ),
            redshift_support=(COMPLETENESS_Z_MIN, COMPLETENESS_Z_MAX),
        )
    if uniform_redshift_distribution:
        plot_redshift_histograms(df_pantheon, df_agn_fit, xscale="linear", plot_path=plot_path, only_agn=only_agn)
    else:
        plot_redshift_histograms(df_pantheon, df_agn, xscale="log", plot_path=plot_path, only_agn=only_agn)

    if only_sna:
        if agn_pivot_context is not None:
            raise ValueError("SNe-only JAX runs must not receive AGN pivot metadata.")
    else:
        if agn_pivot_context is None:
            agn_pivot_context = build_agn_pivot_context(
                df_agn_fit,
                z_range,
                use_alpha_lambda_term=False,
                use_eta_sigma_term=False,
            )
        _validate_agn_pivot_context_for_reference(
            agn_pivot_context,
            df_agn_fit,
            z_range=z_range,
            use_alpha_lambda_term=False,
            use_eta_sigma_term=False,
            require_reference_ids=True,
        )
    plot_delta_m_flux_recal_vs_redshift(df_agn_fit, plot_path=plot_path)
    if not only_sna:
        report_pivots(df_agn_fit, agn_pivot_context=agn_pivot_context)

    if completeness:
        magnitude_support_mode = df_agn.attrs.get(
            "completeness_magnitude_support_mode", "hard-cut"
        )
        if completeness_sim_file is None:
            completeness_area_deg2 = estimate_sky_box_area_deg2(df_agn_all)
            completeness_sim_file = generate_fresh_completeness_sim_file(
                plot_path,
                area_deg2=completeness_area_deg2,
                seed=seed,
                z_range=completeness_z_range,
                completeness_magnitude=completeness_magnitude,
            )
        if completeness_mode == "4d_fhost_alpha":
            completeness_params = get_completeness_function_4d_fhost_alpha(
                df_agn_completeness_parent,
                sim_file=completeness_sim_file,
                plot=plot_completeness,
                plot_path=plot_path,
                df_agn_fhost_population=df_agn_all,
                z_range=completeness_z_range,
                magnitude_support_mode=magnitude_support_mode,
            )
        elif completeness_mode == "3d_fhost":
            completeness_params = get_completeness_function_3d_fhost(
                df_agn_completeness_parent,
                sim_file=completeness_sim_file,
                plot=plot_completeness,
                plot_path=plot_path,
                df_agn_fhost_population=df_agn_all,
                z_range=completeness_z_range,
                magnitude_support_mode=magnitude_support_mode,
            )
        else:
            completeness_params = get_completeness_function_2d(
                df_agn_completeness_parent,
                sim_file=completeness_sim_file,
                plot=plot_completeness,
                plot_path=plot_path,
                z_range=completeness_z_range,
                magnitude_support_mode=magnitude_support_mode,
            )
        record_completeness_tail_metadata(
            (df_agn, df_agn_all, df_agn_completeness_parent),
            completeness_params[0],
        )
    else:
        completeness_params = None

    agn_fields = agn_model_req_params + agn_model_req_obs + agn_model_req_errs
    agn_fields += ("apparent_mag_2500", "apparent_mag_2500_err", "z", "z_err", "object_id")
    if completeness:
        agn_fields += (COMPLETENESS_MAG_COL, COMPLETENESS_MAG_ERR_COL)
    if COMPLETENESS_FHOST_COL in df_agn_fit.columns:
        agn_fields += (COMPLETENESS_FHOST_COL,)
    if "alpha_lambda" in df_agn_fit.columns:
        agn_fields += ("alpha_lambda",)
    agn_data = {col: df_agn_fit[col].values for col in agn_fields if col in df_agn_fit.columns}

    pantheon_fields = ["zHD", "zHEL", "m_b_corr", "IS_CALIBRATOR", "CEPH_DIST", "MU_SH0ES_ERR_DIAG"]
    pantheon_data = {col: df_pantheon[col].values for col in pantheon_fields if col in df_pantheon.columns}

    if only_sna:
        agn_data_jax = {}
    else:
        agn_data_jax = _prepare_agn_arrays(
            agn_data,
            agn_pivot_context=agn_pivot_context,
        )
    pantheon_jax = _prepare_pantheon_arrays(pantheon_data, _sna_L, _sna_Lower, _sna_LogdetCov)
    completeness_jax = _prepare_completeness_for_jax(
        completeness_params,
        selection_magnitude=(
            agn_data.get(COMPLETENESS_MAG_COL)
            if completeness_params is not None
            else None
        ),
        selection_redshift=(agn_data.get("z") if completeness_params is not None else None),
    )

    priors, model_labels, _ = get_model_params(
        cosmo_model,
        only_sna=only_sna,
        only_agn=only_agn,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
    )
    prior_bounds_json = canonical_prior_bounds_json(priors)
    loglike_fn = jax.jit(
        lambda theta: _log_likelihood_jax(
            theta,
            model_labels=model_labels,
            cosmo_model=cosmo_model,
            agn_data_jax=agn_data_jax,
            pantheon_jax=pantheon_jax,
            completeness_jax=completeness_jax,
            only_sna=only_sna,
            only_agn=only_agn,
            use_ceph_dist_calibration=not disable_ceph_dist_calibration,
            early_de_guard=early_de_guard,
        )
    )
    model = _build_numpyro_nested_model(model_labels, priors, loglike_fn)

    num_live_points, max_samples, dlogz = _nested_speed_preset(speed, len(model_labels))
    print(
        "Running NumPyro nested sampler with Dynesty-matched speed preset "
        f"{speed!r}: {num_live_points=} {max_samples=} {dlogz=}"
    )
    _, flat_samples, logZ, logZerr = _run_numpyro_nested(
        model,
        model_labels,
        seed=seed,
        num_live_points=num_live_points,
        max_samples=max_samples,
        dlogz=dlogz,
    )

    logls, blobs = _compute_numpy_blobs_from_samples(
        flat_samples,
        model_labels=model_labels,
        agn_data=agn_data,
        pantheon_data=pantheon_data,
        _sna_L=_sna_L,
        _sna_Lower=_sna_Lower,
        _sna_LogdetCov=_sna_LogdetCov,
        cosmo_model=cosmo_model,
        completeness_params=completeness_params,
        z_pivot_agn=z_pivot_agn,
        agn_pivot_context=agn_pivot_context,
        only_sna=only_sna,
        only_agn=only_agn,
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        early_de_guard=early_de_guard,
    )
    idx_max_weight = int(np.argmax(logls))
    integrals_max_w = blobs[idx_max_weight, 0, :]
    dmi_max_w = blobs[idx_max_weight, 1, :]
    dmi_posterior_median = np.median(blobs[:, 1, :], axis=0)
    dmi_posterior_sigma = 0.5 * (
        np.percentile(blobs[:, 1, :], 84, axis=0)
        - np.percentile(blobs[:, 1, :], 16, axis=0)
    )
    posterior_sample_indices = get_hubble_posterior_sample_indices(
        len(flat_samples)
    )
    dmi_posterior_draws = HubblePosteriorDrawSelection(
        values=blobs[posterior_sample_indices, 1, :],
        sample_indices=posterior_sample_indices,
        object_ids=tuple(
            str(value) for value in df_agn_fit["object_id"].to_numpy()
        ),
    )
    dmi_selection_sigma_posterior_median = None
    if blobs.ndim == 3 and blobs.shape[1] >= 3:
        dmi_selection_sigma_posterior_median = np.median(blobs[:, 2, :], axis=0)

    checkpoint_folder = get_qvc_result_dir() / "hubble_posteriors" / prefix
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    output_name = model_output_name(cosmo_model, only_sna=only_sna, only_agn=only_agn)
    checkpoint_file = str(checkpoint_folder / f"{output_name}_jax.h5")
    checkpoint_payload = dict(
        run_tag=run_tag,
        flat_samples=flat_samples,
        model_labels=np.asarray(model_labels, dtype=str),
        prior_profile=prior_profile,
        prior_bounds_json=prior_bounds_json,
        early_de_guard=bool(early_de_guard),
        dmi_max_w=dmi_max_w,
        dmi_posterior_median=dmi_posterior_median,
        dmi_posterior_sigma=dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median=dmi_selection_sigma_posterior_median,
        sigma_clip_pass_stage="single",
        logZ=logZ if logZ is not None else np.nan,
        logZerr=logZerr if logZerr is not None else np.nan,
        integrals_max_w=integrals_max_w,
        cut_tier=str(df_agn.attrs.get("cut_tier", "")),
        cut_configuration_json=str(df_agn.attrs.get("cut_configuration_json", "")),
        z_range_semantics=Z_RANGE_SEMANTICS,
    )
    if completeness:
        checkpoint_payload.update(
            completeness_checkpoint_metadata(completeness_sim_file)
        )
    if not only_sna:
        checkpoint_payload.update(
            object_id_fit_selection=agn_data["object_id"],
            agn_pivot_observable_names=agn_pivot_context.observable_names,
            agn_pivot_values=agn_pivot_context.values,
            agn_pivot_z_range=agn_pivot_context.z_range,
            agn_pivot_reference_object_ids=agn_pivot_context.reference_object_ids,
            agn_pivot_rule=agn_pivot_context.rule,
        )
    save_chains(checkpoint_file, **checkpoint_payload)

    display_results_summary(
        flat_samples,
        cosmo_model,
        z_pivot_agn,
        sigma_sel_posterior_median=dmi_selection_sigma_posterior_median,
    )
    age, age_err = compute_age_universe_with_error(flat_samples, cosmo_model, max_eval=200)

    if only_sna:
        print("Skipping AGN-specific post-processing and plots for SNe-only run.")
        return flat_samples, model_labels, logZ, logZerr, age, age_err

    (
        dmi_posterior_median_full,
        dmi_posterior_sigma_full,
        dmi_selection_sigma_full,
        dmi_posterior_draws_full,
    ) = _compute_direct_full_sample_completeness_summaries(
        flat_samples,
        df_agn_fit_selection=df_agn_fit,
        df_agn_plot_sample=df_agn_plot,
        df_pantheon=df_pantheon,
        _sna_L=_sna_L,
        _sna_Lower=_sna_Lower,
        _sna_LogdetCov=_sna_LogdetCov,
        cosmo_model=cosmo_model,
        completeness_params=completeness_params,
        z_pivot_agn=z_pivot_agn,
        agn_pivot_context=agn_pivot_context,
        use_full_cov=True,
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        only_agn=only_agn,
        early_de_guard=early_de_guard,
        dmi_draw_indices=posterior_sample_indices,
    )
    debias_magnitude = (
        agn_data[COMPLETENESS_MAG_COL]
        if completeness
        else agn_data["apparent_mag_2500"]
    )
    dm_interp = make_dm_function(
        debias_magnitude,
        agn_data["z"],
        dmi_posterior_median,
        f_host_2500_psf=agn_data.get(COMPLETENESS_FHOST_COL),
        alpha_lambda=agn_data.get("alpha_lambda"),
    )
    dmi_selection_sigma_interp = None
    if dmi_selection_sigma_posterior_median is not None:
        dmi_selection_sigma_interp = make_dm_function(
            agn_data[COMPLETENESS_MAG_COL],
            agn_data["z"],
            dmi_selection_sigma_posterior_median,
            f_host_2500_psf=agn_data.get(COMPLETENESS_FHOST_COL),
            alpha_lambda=agn_data.get("alpha_lambda"),
        )

    plot_cosmo_corner(
        None,
        flat_samples,
        cosmo_model,
        z_pivot_sna,
        z_pivot_agn,
        show=False,
        plot_path=plot_path,
        speed=f"{speed}_jax",
        only_agn=only_agn,
    )
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_plot,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=False,
        show_residuals=False,
        show=False,
        plot_path=plot_path,
        df_calibrators=None,
        z_range=z_range,
        agn_pivot_context=agn_pivot_context,
    )
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_plot,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=False,
        show_residuals=True,
        show=False,
        plot_path=plot_path,
        df_calibrators=None,
        z_range=z_range,
        agn_pivot_context=agn_pivot_context,
    )
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_plot,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=False,
        show=False,
        plot_path=plot_path,
        df_calibrators=None,
        z_range=z_range,
        agn_pivot_context=agn_pivot_context,
    )
    L_residuals_debiased, L_pred_std_debiased = plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_plot,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=True,
        show=False,
        plot_path=plot_path,
        df_calibrators=None,
        z_range=z_range,
        agn_pivot_context=agn_pivot_context,
    )
    plot_L2500_vs_sigma_tau_separate(
        flat_samples,
        df_agn_plot,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=False,
        show=False,
        plot_path=plot_path,
        z_range=z_range,
        agn_pivot_context=agn_pivot_context,
    )
    plot_L2500_vs_sigma_tau_separate(
        flat_samples,
        df_agn_plot,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=True,
        show=False,
        plot_path=plot_path,
        z_range=z_range,
        agn_pivot_context=agn_pivot_context,
    )
    plot_catalog_quantity_vs_sigma_tau_separate(
        df_agn_plot,
        y_col="LOGMBH",
        yerr_col="LOGMBH_ERR",
        y_label=r"$\log M_{\rm BH}$",
        filename="MBH_vs_sigma_tau_separate.pdf",
        plot_path=plot_path,
        show=False,
        z_range=z_range,
    )
    plot_catalog_quantity_vs_sigma_tau_separate(
        df_agn_plot,
        y_col="LOGLEDD_RATIO",
        yerr_col="LOGLEDD_RATIO_ERR",
        y_label=r"$\log (L/L_{\rm Edd})$",
        filename="Eddington_ratio_vs_sigma_tau_separate.pdf",
        plot_path=plot_path,
        show=False,
        z_range=z_range,
    )
    plot_blr_line_lags_vs_l2500(
        flat_samples,
        df_agn_plot,
        cosmo_model,
        z_pivot_agn,
        dm_interp,
        dmi_values=dmi_posterior_median_full,
        plot_path=plot_path,
        show=False,
    )
    alpha_agn_idx = model_labels.index("alpha_agn")
    alpha_agn_median = float(np.nanmedian(flat_samples[:, alpha_agn_idx]))
    plot_sigma_uv_mpred_correction(
        df_agn_plot,
        alpha_agn_median,
        plot_path=plot_path,
        show=False,
        filename="sigma_uv_mpred_correction_postcut.pdf",
    )
    fit_stat_mask = df_agn_plot["is_fit_selection"].to_numpy(dtype=bool)
    chisq_red_L2500, _ = reduced_chi_squared(
        np.asarray(L_residuals_debiased)[fit_stat_mask],
        np.asarray(L_pred_std_debiased)[fit_stat_mask],
        n_params=len(model_labels) - 1,
    )
    print(f"Reduced chi-squared (debiased) M2500: {chisq_red_L2500:.3f}")
    if not only_sna:
        from qvc.hubble.paper_diagnostics import write_hubble_diagnostics
        write_hubble_diagnostics(df_agn_fit, plot_path, completeness_params)

    r = plot_hubble(
        flat_samples,
        df_agn_plot,
        df_pantheon,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        show_true=False,
        show=False,
        debias=True,
        dm_interp=dm_interp,
        plot_path=plot_path,
        cosmo_model_samples={},
        verbose=True,
        residuals_sigma_clip=None,
        df_calibrators=None,
        dmi_values=dmi_posterior_median_full,
        dmi_sigma=dmi_posterior_sigma_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        z_range=z_range,
        only_agn=only_agn,
        dmi_posterior_draws=dmi_posterior_draws_full,
        posterior_sample_indices=posterior_sample_indices,
        agn_pivot_context=agn_pivot_context,
    )
    (
        debiased_residuals,
        _debiased_clipping_sigma,
        _,
        mu_pred_std_debiased,
        mu_pred_std_debiased_with_scatter,
    ) = r
    plot_full_residuals_debiased_partial_controls(
        df_agn_plot,
        debiased_residuals,
        plot_path=plot_path,
        z_range=z_range,
        show=False,
    )
    n_agn_params = sum(label != "M0_sn" for label in model_labels)
    hubble_chi2_mask = (
        df_agn_plot["is_fit_selection"].to_numpy(dtype=bool)
        & np.isfinite(debiased_residuals)
        & np.isfinite(mu_pred_std_debiased)
        & np.isfinite(mu_pred_std_debiased_with_scatter)
        & (mu_pred_std_debiased > 0.0)
        & (mu_pred_std_debiased_with_scatter > 0.0)
    )
    if np.count_nonzero(hubble_chi2_mask) > n_agn_params:
        chisq_red_hubble_debiased_full, _ = reduced_chi_squared(
            debiased_residuals[hubble_chi2_mask],
            mu_pred_std_debiased_with_scatter[hubble_chi2_mask],
            n_params=n_agn_params,
        )
        chisq_red_hubble_debiased_data_only, _ = reduced_chi_squared(
            debiased_residuals[hubble_chi2_mask],
            mu_pred_std_debiased[hubble_chi2_mask],
            n_params=n_agn_params,
        )
    else:
        chisq_red_hubble_debiased_full = np.nan
        chisq_red_hubble_debiased_data_only = np.nan
    print(
        "Reduced chi-squared (debiased) Hubble, full: "
        f"{chisq_red_hubble_debiased_full:.3f}"
    )
    print(
        "Reduced chi-squared (debiased) Hubble, data only: "
        f"{chisq_red_hubble_debiased_data_only:.3f}"
    )

    if plot_completeness and completeness:
        plot_completeness_diagnostics(
            dmi_posterior_median,
            agn_data["z"],
            agn_data[COMPLETENESS_MAG_COL] if completeness else agn_data["apparent_mag_2500"],
            integrals_max_w,
            plot_path=plot_path,
            z_range=z_range,
        )
    return flat_samples, model_labels, logZ, logZerr, age, age_err


def main():
    parser = argparse.ArgumentParser(description="Experimental JAX/NumPyro nested-sampling Hubble-fit pipeline.", allow_abbrev=True)
    parser.add_argument("agn_data_filepath", type=str, help="Path to AGN data file")
    parser.add_argument("--cosmo_model", type=str, default="Flatw0waCDM", choices=["FlatLambdaCDM", "FlatwCDM", "Flatw0waCDM", "FlatwpwaCDM"])
    parser.add_argument("--plot-completeness", action="store_true", default=False, help="Generate completeness diagnostic plots.")
    parser.add_argument("--speed", type=str, choices=SPEED_CHOICES, default="production")
    spectra_group = parser.add_mutually_exclusive_group(required=True)
    spectra_group.add_argument("--spectra_fit_csv", type=str, nargs="+")
    spectra_group.add_argument("--spectra_fit_h5", type=str, nargs="+")
    parser.add_argument(
        "--allow-legacy-v3-host-capture-metadata",
        action="store_true",
        default=False,
        help=(
            "Allow a spectra v3 catalog to omit the historical host-capture "
            "model and FWHM attributes, assuming the standard SDSS values."
        ),
    )
    parser.add_argument(
        "--sdss-target-selection",
        "--sdss_target_selection",
        dest="sdss_target_selection",
        type=normalize_sdss_target_selection,
        choices=SDSS_TARGET_SELECTION_CHOICES,
        default="all",
        help=(
            "Tier-0 SDSS targeting population to fit. It is bypassed only by "
            "--cut-tier none."
        ),
    )
    parser.add_argument(
        "--magnitude-convention",
        type=str,
        choices=["dereddened", "attenuated"],
        required=True,
        help=(
            "Choose which spectral 2500-A magnitude populates the Hubble-workflow "
            "apparent_mag_2500 aliases. This option is required."
        ),
    )
    parser.add_argument("--prefix", type=str, default="default_jax")
    parser.add_argument("--z_range", type=float, nargs=2, default=[0.44, 3.16])
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--only_sna", action="store_true", default=False)
    parser.add_argument("--only_agn", action="store_true", default=False)
    parser.add_argument("--uniform_redshift_distribution", action="store_true", default=False)
    parser.add_argument("--disable_completeness", action="store_true", default=False)
    parser.add_argument("--disable_ceph_dist_calibration", action="store_true", default=False)
    parser.add_argument("--use_planck_h0_prior", action="store_true", default=False)
    parser.add_argument("--use_planck_om_prior", action="store_true", default=False)
    parser.add_argument(
        "--prior-profile",
        choices=PRIOR_PROFILE_CHOICES,
        default=DEFAULT_PRIOR_PROFILE,
        help=(
            "Named top-hat prior profile. centered_lcdm uses "
            "M0_agn=[-26,-18], w0=[-3,1], and wa=[-30,30] where applicable."
        ),
    )
    parser.add_argument(
        "--early-de-guard",
        action="store_true",
        default=False,
        help="Reject Flatw0waCDM samples with w0 + wa >= 0. Disabled by default.",
    )
    parser.add_argument(
        "--completeness_sim_file",
        type=str,
        default=DEFAULT_COMPLETENESS_SIM_FILE,
        help="Optional mock catalog HDF5 override. If omitted, generate a fresh mock catalog for each run.",
    )
    parser.add_argument("--completeness_mode", type=str, choices=list(VALID_COMPLETENESS_MODES), default="2d")
    parser.add_argument(
        "--completeness_magnitude",
        type=str,
        choices=list(VALID_COMPLETENESS_MAGNITUDES),
        default="dereddened",
    )
    parser.add_argument(
        "--completeness-magnitude-support-mode",
        choices=list(COMPLETENESS_MAGNITUDE_SUPPORT_MODES),
        default=DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE,
    )
    parser.add_argument("--correct-sigma-uv-host", action="store_true", default=False)
    parser.add_argument(
        "--cut-tier",
        dest="cut_tier",
        type=normalize_cut_tier,
        choices=CUT_TIER_CHOICES,
        default="2",
        help="Maximum AGN cut tier: none, 0 (eligibility), 1 (fit quality), or 2 (science parameters).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.speed = normalize_speed(args.speed)
    if args.only_sna and args.only_agn:
        raise ValueError("--only_sna and --only_agn cannot be used together.")
    effective_use_planck_h0_prior = args.use_planck_h0_prior or args.disable_ceph_dist_calibration

    _require_jax_stack()
    df_pantheon, _sna_LogdetCov, _sna_L, _sna_Lower = load_pantheon_data()
    agn_plot_path = f"plots/hubble/{args.prefix}"
    loaded_agn = load_agn_data(
        args.agn_data_filepath,
        cut_tier=args.cut_tier,
        spectra_fit_csv=args.spectra_fit_csv,
        spectra_fit_h5=args.spectra_fit_h5,
        allow_legacy_v3_host_capture_metadata=(
            args.allow_legacy_v3_host_capture_metadata
        ),
        sdss_target_selection=args.sdss_target_selection,
        magnitude_convention=args.magnitude_convention,
        completeness_magnitude=args.completeness_magnitude,
        completeness_magnitude_support_mode=(
            args.completeness_magnitude_support_mode
        ),
        correct_sigma_uv_host=args.correct_sigma_uv_host,
        enforce_completeness_support=not args.disable_completeness,
        return_completeness_parent=not args.disable_completeness,
        z_range=tuple(args.z_range),
        plot_path=agn_plot_path,
    )
    if args.disable_completeness:
        df_agn, df_agn_all = loaded_agn
        df_agn_completeness_parent = df_agn
    else:
        df_agn, df_agn_all, df_agn_completeness_parent = loaded_agn
    run_single_jax(
        df_agn,
        df_agn_all,
        df_pantheon,
        _sna_L,
        _sna_Lower,
        _sna_LogdetCov,
        cosmo_model=args.cosmo_model,
        plot_completeness=args.plot_completeness,
        completeness=not args.disable_completeness,
        z_range=tuple(args.z_range),
        speed=args.speed,
        prefix=args.prefix,
        completeness_sim_file=args.completeness_sim_file,
        completeness_mode=args.completeness_mode,
        completeness_magnitude=args.completeness_magnitude,
        only_sna=args.only_sna,
        only_agn=args.only_agn,
        N=args.N,
        uniform_redshift_distribution=args.uniform_redshift_distribution,
        disable_ceph_dist_calibration=args.disable_ceph_dist_calibration,
        use_planck_h0_prior=effective_use_planck_h0_prior,
        use_planck_om_prior=args.use_planck_om_prior,
        prior_profile=args.prior_profile,
        early_de_guard=args.early_de_guard,
        seed=args.seed,
        df_agn_completeness_parent=df_agn_completeness_parent,
    )


if __name__ == "__main__":
    main()
