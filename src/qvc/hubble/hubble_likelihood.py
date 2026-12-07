
from scipy.linalg import cho_solve
from astropy.cosmology import FlatwCDM, Flatw0waCDM, FlatLambdaCDM, FlatwpwaCDM
import numpy as np
from scipy.special import logsumexp, ndtr

#from qvc.hubble.hubble_utils import loglike_cmb_theta_simple
from qvc.hubble.hubble_model import (
    DEFAULT_PRIOR_PROFILE,
    get_model_params,
    M_model_agn,
    M_model_agn_err,
    agn_model_pack_params,
    agn_model_pack_obs,
    evaluate_log_f,
    get_agn_model_spec,
)
from qvc.hubble.hubble_completeness_refactored import (
    COMPLETENESS_FHOST_COL,
    COMPLETENESS_GROUP_COL,
    COMPLETENESS_MAG_COL,
    COMPLETENESS_MAG_ERR_COL,
)
from qvc.hubble.hubble_eiv_lf import (
    EIV_MODE_NONE,
    eiv_distance_terms,
    eiv_is_active,
    eiv_lf_agn_loglike,
    normalize_eiv_mode,
    resolve_eiv_mode,
)
from qvc.light_curve.posterior_draws import (
    LIGHT_CURVE_LOG_SIGMA_DRAW_COL,
    LIGHT_CURVE_LOG_TAU_RF_DRAW_COL,
    LIGHT_CURVE_POSTERIOR_VALID_COUNT_COL,
)

_LOG_2PI = np.log(2.0 * np.pi)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)

SELECTION_ATTENUATION_MODES = ("fixed-offset", "joint-posterior")
LIGHT_CURVE_UNCERTAINTY_MODES = ("covariance", "posterior-draws")
JOINT_DEREDDENED_MAG_DRAWS_COL = "m_2500_dereddened_draws"
JOINT_ATTENUATED_MAG_DRAWS_COL = "m_2500_attenuated_model_draws"
JOINT_POSTERIOR_VALID_COUNT_COL = "joint_posterior_valid_count"


def normalize_selection_attenuation_mode(mode):
    normalized = str(mode).strip().lower()
    if normalized not in SELECTION_ATTENUATION_MODES:
        raise ValueError(
            f"Invalid selection_attenuation_mode={mode!r}; expected one of "
            f"{SELECTION_ATTENUATION_MODES}."
        )
    return normalized


def normalize_light_curve_uncertainty_mode(mode):
    normalized = str(mode).strip().lower()
    if normalized not in LIGHT_CURVE_UNCERTAINTY_MODES:
        raise ValueError(
            f"Invalid light_curve_uncertainty_mode={mode!r}; expected one of "
            f"{LIGHT_CURVE_UNCERTAINTY_MODES}."
        )
    return normalized


def _normal_logpdf_sum(residuals, sigma):
    residuals = np.asarray(residuals, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return float(np.sum(-0.5 * (residuals / sigma) ** 2 - np.log(sigma) - 0.5 * _LOG_2PI))


def _light_curve_posterior_draw_arrays(agn_data):
    required = {
        LIGHT_CURVE_LOG_SIGMA_DRAW_COL,
        LIGHT_CURVE_LOG_TAU_RF_DRAW_COL,
        LIGHT_CURVE_POSTERIOR_VALID_COUNT_COL,
    }
    missing = sorted(required - set(agn_data))
    if missing:
        raise KeyError(
            "posterior-draws light-curve uncertainty requires aligned HDF5 "
            f"fields {missing}."
        )

    def matrix(column):
        raw = np.asarray(agn_data[column])
        if raw.ndim == 1 and raw.dtype == object:
            raw = np.stack(raw)
        return np.asarray(raw, dtype=float)

    sigma_draws = matrix(LIGHT_CURVE_LOG_SIGMA_DRAW_COL)
    tau_draws = matrix(LIGHT_CURVE_LOG_TAU_RF_DRAW_COL)
    counts_raw = np.asarray(
        agn_data[LIGHT_CURVE_POSTERIOR_VALID_COUNT_COL]
    )
    if sigma_draws.ndim != 2 or tau_draws.shape != sigma_draws.shape:
        raise ValueError(
            "Paired light-curve sigma/tau posterior draws must have identical "
            "2D shapes."
        )
    n_objects, n_draws = sigma_draws.shape
    if counts_raw.shape != (n_objects,):
        raise ValueError(
            "Light-curve posterior valid counts must share the draw object axis."
        )
    if (
        not np.all(np.isfinite(counts_raw))
        or not np.all(counts_raw == np.floor(counts_raw))
    ):
        raise ValueError(
            "Light-curve posterior valid counts must be exact integers."
        )
    counts = counts_raw.astype(int)
    if np.any((counts <= 0) | (counts > n_draws)):
        raise ValueError(
            "Light-curve posterior valid counts are outside the stored draw axis."
        )
    valid = np.arange(n_draws)[None, :] < counts[:, None]
    if np.any(~np.isfinite(sigma_draws[valid])) or np.any(
        ~np.isfinite(tau_draws[valid])
    ):
        raise ValueError(
            "Valid light-curve sigma/tau posterior draws must be finite."
        )
    return sigma_draws, tau_draws, counts


def _agn_magnitude_posterior_draws(
    M_pred,
    params_arr,
    obs_arr,
    sigma_draws,
    tau_draws,
    *,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
):
    """Replace scalar sigma/tau coordinates with paired posterior draws."""
    req_params, req_obs, _ = get_agn_model_spec(
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=(
            use_f_agn_psf_2500_flux_fraction_term
        ),
    )
    pidx = {name: index for index, name in enumerate(req_params)}
    oidx = {name: index for index, name in enumerate(req_obs)}
    M_pred = np.asarray(M_pred, dtype=float)
    sigma_draws = np.asarray(sigma_draws, dtype=float)
    tau_draws = np.asarray(tau_draws, dtype=float)
    expected = (M_pred.size, sigma_draws.shape[1])
    if sigma_draws.shape != expected or tau_draws.shape != expected:
        raise ValueError(
            "Light-curve posterior draw matrices must have one row per AGN; "
            f"expected {expected}, got {sigma_draws.shape} and {tau_draws.shape}."
        )
    return (
        M_pred[:, None]
        + params_arr[pidx["alpha_agn"]]
        * (
            sigma_draws
            - np.asarray(obs_arr[oidx["log_sigma_uv"]], dtype=float)[:, None]
        )
        + params_arr[pidx["beta_agn"]]
        * (
            tau_draws
            - np.asarray(obs_arr[oidx["log_tau_uv_rf"]], dtype=float)[:, None]
        )
    )


def _normal_logpdf_posterior_draw_mixture(residual_draws, sigma, counts):
    residual_draws = np.asarray(residual_draws, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    counts = np.asarray(counts, dtype=int)
    if residual_draws.ndim != 2:
        raise ValueError("residual_draws must be a two-dimensional array.")
    if sigma.shape != (residual_draws.shape[0],) or counts.shape != sigma.shape:
        raise ValueError(
            "sigma and counts must have one value per posterior-draw row."
        )
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise ValueError("Posterior-mixture Gaussian sigmas must be finite and positive.")
    valid = np.arange(residual_draws.shape[1])[None, :] < counts[:, None]
    terms = (
        -0.5 * (residual_draws / sigma[:, None]) ** 2
        - np.log(sigma[:, None])
        - 0.5 * _LOG_2PI
    )
    terms = np.where(valid, terms, -np.inf)
    return float(np.sum(logsumexp(terms, axis=1) - np.log(counts)))


def _attenuated_selection_inputs(
    agn_data,
    *,
    hubble_magnitude,
    hubble_magnitude_error,
    hubble_model_magnitude,
    hubble_total_error,
):
    """Express the selection integral in the configured 2500-A magnitude."""
    missing = {
        COMPLETENESS_MAG_COL,
        COMPLETENESS_MAG_ERR_COL,
    } - set(agn_data)
    if missing:
        raise KeyError(
            "Completeness likelihood requires explicitly prepared magnitude "
            f"fields {sorted(missing)}."
        )
    selection_magnitude = np.asarray(
        agn_data[COMPLETENESS_MAG_COL],
        dtype=float,
    )
    selection_magnitude_error = np.asarray(
        agn_data[COMPLETENESS_MAG_ERR_COL],
        dtype=float,
    )
    hubble_magnitude = np.asarray(hubble_magnitude, dtype=float)
    hubble_magnitude_error = np.asarray(hubble_magnitude_error, dtype=float)
    hubble_model_magnitude = np.asarray(hubble_model_magnitude, dtype=float)
    hubble_total_error = np.asarray(hubble_total_error, dtype=float)

    attenuation_offset = selection_magnitude - hubble_magnitude
    selection_model_magnitude = hubble_model_magnitude + attenuation_offset
    non_magnitude_variance = np.clip(
        hubble_total_error**2 - hubble_magnitude_error**2,
        0.0,
        None,
    )
    selection_total_error = np.sqrt(
        non_magnitude_variance + selection_magnitude_error**2
    )
    return (
        selection_magnitude,
        selection_magnitude_error,
        selection_model_magnitude,
        selection_total_error,
    )


def _array_cache_token(arr):
    if arr is None:
        return None
    arr = np.asarray(arr)
    return (id(arr), arr.shape, arr.dtype.str)


def _validate_magnitude_support(magnitude_support):
    """Return a finite, ordered hard-selection interval."""

    values = np.asarray(magnitude_support, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError(
            "magnitude_support must contain exactly two finite numeric bounds."
        )
    lower, upper = (float(value) for value in values)
    if lower >= upper:
        raise ValueError(
            "magnitude_support must satisfy lower < upper; "
            f"got ({lower}, {upper})."
        )
    return lower, upper


def _validate_observed_magnitude_support(m_obs, magnitude_support):
    """Require selected observed magnitudes to lie within the hard support."""

    values = np.asarray(m_obs, dtype=float)
    lower, upper = _validate_magnitude_support(magnitude_support)
    outside = ~np.isfinite(values) | (values < lower) | (values > upper)
    if np.any(outside):
        raise ValueError(
            "All observed selection magnitudes must lie within the hard "
            f"support ({lower}, {upper}); found "
            f"{int(np.count_nonzero(outside))} outside."
        )
    return values


def _magnitude_integration_grid(m_grid, magnitude_support):
    """Insert exact physical cut edges around the calibrated center grid."""

    centers = np.asarray(m_grid, dtype=float)
    if (
        centers.ndim != 1
        or centers.size < 2
        or not np.all(np.isfinite(centers))
        or np.any(np.diff(centers) <= 0.0)
    ):
        raise ValueError(
            "m_grid must be finite, strictly increasing, and contain at least two points."
        )
    lower, upper = _validate_magnitude_support(magnitude_support)
    calibrated_lower = centers[0] - 0.5 * (centers[1] - centers[0])
    calibrated_upper = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    tolerance = 32.0 * np.finfo(float).eps * max(
        1.0, abs(lower), abs(upper), abs(calibrated_lower), abs(calibrated_upper)
    )
    if lower < calibrated_lower - tolerance or upper > calibrated_upper + tolerance:
        raise ValueError(
            "magnitude_support must lie within the calibrated magnitude-bin edges; "
            f"got ({lower}, {upper}) versus ({calibrated_lower}, {calibrated_upper})."
        )
    interior = centers[(centers > lower) & (centers < upper)]
    return np.concatenate(([lower], interior, [upper]))


def _cached_magnitude_integration_grid(completeness_model, m_grid, magnitude_support):
    support = _validate_magnitude_support(magnitude_support)
    map_lower = float(getattr(completeness_model, "mag_min", np.asarray(m_grid)[0]))
    map_upper = float(getattr(completeness_model, "mag_max", np.asarray(m_grid)[-1]))
    core_support = (max(support[0], map_lower), min(support[1], map_upper))
    if core_support[0] >= core_support[1]:
        raise ValueError("Magnitude selection support does not overlap the completeness map.")
    key = (_array_cache_token(m_grid), support, core_support)
    cache = getattr(completeness_model, "_likelihood_magnitude_grid_cache", None)
    if cache is None:
        cache = {}
        setattr(completeness_model, "_likelihood_magnitude_grid_cache", cache)
    if key not in cache:
        cache[key] = _magnitude_integration_grid(m_grid, core_support)
    return cache[key]


def completeness_group_index_for_data(agn_data, completeness_model, mask=None):
    """Per-object completeness-group index, required by grouped models only."""
    if not getattr(completeness_model, "requires_group_index", False):
        return None
    try:
        values = agn_data[COMPLETENESS_GROUP_COL]
    except KeyError as exc:
        raise KeyError(
            "The completeness model has one map per target-selection group; "
            f"the AGN data must carry {COMPLETENESS_GROUP_COL!r}."
        ) from exc
    values = np.asarray(values)
    return values if mask is None else values[mask]


def _selection_integration_nodes(completeness_model, integration_grid, z, group_index=None):
    """Integration nodes truncated exactly at each object's hard faint cut.

    Models that carry a redshift-dependent hard cut (the bright-subsample cut)
    expose ``selection_cut_magnitude(z, group_index=...)``.  The integrand is
    then ``p_map(m, z) * 1[m <= cut]``.  Evaluating the trapezoid on the shared
    map grid would ramp the integrand linearly from the last node inside the
    cut to the first node outside it, an error of up to half a map bin that
    depends on where the cut falls between nodes (hence on redshift).  Here
    every node fainter than the cut is moved onto the cut itself, so the last
    interval ends exactly at the cut (the map is linear between its centres,
    so that interval is integrated as accurately as any other) and the
    remaining intervals have zero width.  The number of nodes, and hence the
    per-call cost, is unchanged.  Returns an array of shape (1, G) when the
    model has no hard cut and (N, G) otherwise; nodes are cached per
    (grid, redshift array, group array).
    """
    grid = np.asarray(integration_grid, dtype=float)
    cut_function = getattr(completeness_model, "selection_cut_magnitude", None)
    cache = getattr(completeness_model, "_likelihood_node_cache", None)
    if cache is None:
        cache = {}
        setattr(completeness_model, "_likelihood_node_cache", cache)
    if cut_function is None:
        # Shared nodes; cached so the p_det cache sees a stable array.
        key = (_array_cache_token(grid),)
        if key not in cache:
            cache[key] = grid[None, :]
        return cache[key]
    key = (_array_cache_token(grid), _array_cache_token(z), _array_cache_token(group_index))
    if key not in cache:
        cut = np.asarray(
            cut_function(np.asarray(z, dtype=float), group_index=group_index), dtype=float
        ).reshape(-1)
        # Nudge the terminal node just inside the cut so the cut mask (m <= cut)
        # keeps it regardless of rounding.
        inside = np.nextafter(cut, -np.inf)
        nodes = np.minimum(grid[None, :], inside[:, None])
        cache[key] = np.maximum(nodes, grid[0])
    return cache[key]


def _piecewise_linear_gaussian_moments(nodes, p_det, mean, sigma):
    """Exact Gaussian moments of a piecewise-linear selection function.

    Returns ``(Z, M1, M2)`` with ``Mk = int N(m; mean, sigma) p(m) m^k dm``
    integrated along the last axis, where ``p`` is linear between consecutive
    ``nodes`` (as is the bilinearly interpolated completeness map between its
    centres) and zero outside ``[nodes[0], nodes[-1]]``.  Each interval is
    integrated in closed form, so the result does not depend on the node
    spacing; zero-width intervals (nodes collapsed onto a hard cut) contribute
    nothing.  ``nodes``/``p_det`` broadcast against ``mean[..., None]``.
    """
    mean = np.asarray(mean, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    t = (nodes - mean) / sigma
    tail = ndtr(-np.abs(t))  # one CDF evaluation; exact in both tails
    cdf = np.where(t < 0.0, tail, 1.0 - tail)
    upper = np.where(t > 0.0, tail, 1.0 - tail)
    pdf = np.exp(-0.5 * t * t) * _INV_SQRT_2PI
    a, b = t[..., :-1], t[..., 1:]
    pdf_a, pdf_b = pdf[..., :-1], pdf[..., 1:]
    # J_k = int_a^b t^k phi(t) dt.  J_0 uses the upper-tail CDF where both
    # ends are positive, so far-tail intervals keep full relative precision.
    j0 = np.where(
        a > 0.0, upper[..., :-1] - upper[..., 1:], cdf[..., 1:] - cdf[..., :-1]
    )
    j1 = pdf_a - pdf_b
    a_pdf_a, b_pdf_b = a * pdf_a, b * pdf_b
    j2 = j0 + a_pdf_a - b_pdf_b
    j3 = 2.0 * j1 + a * a_pdf_a - b * b_pdf_b
    p_det = np.broadcast_to(p_det, t.shape)
    width = b - a
    positive = width > 0.0
    slope = np.where(positive, (p_det[..., 1:] - p_det[..., :-1]) / np.where(positive, width, 1.0), 0.0)
    offset = p_det[..., :-1] - slope * a
    t0 = np.sum(offset * j0 + slope * j1, axis=-1)
    t1 = np.sum(offset * j1 + slope * j2, axis=-1)
    t2 = np.sum(offset * j2 + slope * j3, axis=-1)
    mean = mean[..., 0]
    sigma = np.broadcast_to(sigma[..., 0], mean.shape)
    return (
        t0,
        mean * t0 + sigma * t1,
        mean * mean * t0 + 2.0 * mean * sigma * t1 + sigma * sigma * t2,
    )


def _normal_interval_moments(mean, sigma, lower, upper, probability=1.0):
    """Gaussian-weighted raw moments on one finite constant-probability interval."""
    mean, sigma, probability = np.broadcast_arrays(
        np.asarray(mean, dtype=float),
        np.asarray(sigma, dtype=float),
        np.asarray(probability, dtype=float),
    )
    if upper <= lower:
        zeros = np.zeros_like(mean)
        return zeros, zeros, zeros
    a = (float(lower) - mean) / sigma
    b = (float(upper) - mean) / sigma
    phi_a = np.exp(-0.5 * a**2) * _INV_SQRT_2PI
    phi_b = np.exp(-0.5 * b**2) * _INV_SQRT_2PI
    mass = ndtr(b) - ndtr(a)
    first = mean * mass + sigma * (phi_a - phi_b)
    second = (
        (mean**2 + sigma**2) * mass
        + sigma * ((mean + float(lower)) * phi_a - (mean + float(upper)) * phi_b)
    )
    return probability * mass, probability * first, probability * second


def _exponential_interval_moments(
    mean, sigma, lower, upper, boundary_probability, decay, *, anchor
):
    """Gaussian-weighted raw moments for a finite exponential faint tail."""
    mean, sigma, boundary_probability, decay = np.broadcast_arrays(
        np.asarray(mean, dtype=float),
        np.asarray(sigma, dtype=float),
        np.asarray(boundary_probability, dtype=float),
        np.asarray(decay, dtype=float),
    )
    shifted = mean - decay * sigma**2
    amplitude = boundary_probability * np.exp(
        np.clip(decay * (float(anchor) - mean) + 0.5 * (decay * sigma) ** 2, -745.0, 709.0)
    )
    mass, first, second = _normal_interval_moments(
        shifted, sigma, lower, upper, probability=amplitude
    )
    return mass, first, second


def _selection_tail_moments(
    completeness_model,
    mean,
    sigma,
    z,
    *,
    f_host_2500_psf=None,
    alpha_lambda=None,
    group_index=None,
):
    """Return separate finite bright/faint contributions for a selection model."""
    mean = np.asarray(mean, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = np.asarray(z, dtype=float)
    if getattr(completeness_model, "magnitude_support_mode", "hard-cut") != "tails":
        zeros = tuple(np.zeros_like(mean) for _ in range(3))
        return zeros, zeros
    support = _validate_magnitude_support(completeness_model.magnitude_support)
    map_lower = float(completeness_model.mag_min)
    map_upper = float(completeness_model.mag_max)
    edge_probability = _cached_completeness_pdet(
        completeness_model,
        np.asarray([map_lower, map_upper]),
        z,
        f_host_2500_psf=f_host_2500_psf,
        alpha_lambda=alpha_lambda,
        group_index=group_index,
    )
    edge_shape = (edge_probability.shape[0],) + (1,) * max(mean.ndim - 1, 0)
    bright_probability = edge_probability[:, 0].reshape(edge_shape)
    faint_probability = edge_probability[:, 1].reshape(edge_shape)
    bright_upper = min(map_lower, support[1])
    bright = _normal_interval_moments(
        mean, sigma, support[0], bright_upper, bright_probability
    ) if support[0] < bright_upper else tuple(np.zeros_like(mean) for _ in range(3))
    faint_lower = max(map_upper, support[0])
    if faint_lower < support[1] and getattr(completeness_model, "faint_tail_decay", None) is not None:
        decay = np.interp(z, completeness_model.z_centers, completeness_model.faint_tail_decay)
        decay = decay.reshape((decay.shape[0],) + (1,) * max(mean.ndim - 1, 0))
        faint = _exponential_interval_moments(
            mean,
            sigma,
            faint_lower,
            support[1],
            faint_probability,
            decay,
            anchor=map_upper,
        )
    else:
        faint = tuple(np.zeros_like(mean) for _ in range(3))
    return bright, faint


def _component_diagnostics(raw_moments, reference):
    z_value, first, second = (np.asarray(value, dtype=float) for value in raw_moments)
    reference = np.asarray(reference, dtype=float)
    valid = z_value > 1e-298
    safe = np.clip(z_value, 1e-300, None)
    expectation = np.where(valid, first / safe, reference)
    expectation2 = np.where(valid, second / safe, reference**2)
    return {
        "Z": z_value,
        "dmi": expectation - reference,
        "sigma_sel": np.sqrt(np.clip(expectation2 - expectation**2, 0.0, None)),
    }


def _store_selection_component_diagnostics(model, *, core, bright, faint, reference):
    model._last_selection_components = {
        name: _component_diagnostics(moments, reference)
        for name, moments in (("core", core), ("bright", bright), ("faint", faint))
    }
    model._last_tail_contributions = {
        "bright_Z": model._last_selection_components["bright"]["Z"],
        "faint_Z": model._last_selection_components["faint"]["Z"],
    }


def warn_if_selection_tails_dominate(selection_components, *, threshold=0.5):
    """Warn once for a completed fit when tails dominate its normalization.

    This deliberately lives outside the likelihood hot path.  Completeness
    models are serialized for multiprocessing, so an instance-level
    ``warned`` flag does not suppress messages across nested-sampling calls.
    """

    if not selection_components:
        return 0
    try:
        bright = np.asarray(selection_components["bright"]["Z"], dtype=float)
        core = np.asarray(selection_components["core"]["Z"], dtype=float)
        faint = np.asarray(selection_components["faint"]["Z"], dtype=float)
    except KeyError:
        return 0
    total = bright + core + faint
    tail_fraction = (bright + faint) / np.clip(total, 1e-300, None)
    count = int(np.count_nonzero(np.isfinite(tail_fraction) & (tail_fraction > threshold)))
    if count:
        print(
            "[WARNING] Completeness magnitude tails contribute more than "
            f"{100.0 * threshold:g}% of Z_i for {count} object(s) at the "
            "highest-weight posterior sample."
        )
    return count


def _cached_completeness_pdet(
    completeness_model,
    m_grid,
    z,
    *,
    f_host_2500_psf=None,
    alpha_lambda=None,
    group_index=None,
):
    """Evaluate edge-clamped p(detect), caching across sampler calls.

    ``m_grid`` is either a shared 1D grid or per-object nodes of shape
    (N, G) or (1, G).  ``group_index`` selects each object's map for grouped
    completeness models.
    """

    mode = getattr(completeness_model, "mode", "2d")
    key = (
        mode,
        _array_cache_token(m_grid),
        _array_cache_token(z),
        _array_cache_token(f_host_2500_psf),
        _array_cache_token(alpha_lambda),
        _array_cache_token(group_index),
    )
    cache = getattr(completeness_model, "_likelihood_pdet_cache", None)
    if cache is None:
        cache = {}
        setattr(completeness_model, "_likelihood_pdet_cache", cache)
    if key in cache:
        return cache[key]

    map_m_grid = np.asarray(m_grid, dtype=float)
    if map_m_grid.ndim == 1:
        map_m_grid = map_m_grid[None, :]
    group_kwargs = (
        {"group_index": group_index}
        if getattr(completeness_model, "requires_group_index", False)
        else {}
    )

    if mode == "4d_fhost_alpha":
        if f_host_2500_psf is None or alpha_lambda is None:
            raise ValueError("f_host_2500_psf and alpha_lambda are required for 4D host/color completeness.")
        p_det = completeness_model(
            map_m_grid,
            z[:, None],
            np.asarray(f_host_2500_psf)[:, None],
            np.asarray(alpha_lambda)[:, None],
            **group_kwargs,
        )
    elif mode == "3d_fhost":
        if f_host_2500_psf is None:
            raise ValueError("f_host_2500_psf is required for 3D host-aware completeness.")
        p_det = completeness_model(
            map_m_grid, z[:, None], np.asarray(f_host_2500_psf)[:, None], **group_kwargs
        )
    else:
        p_det = completeness_model(map_m_grid, z[:, None], **group_kwargs)

    p_det = np.asarray(p_det, dtype=float)
    cache[key] = p_det
    return p_det


def completeness_loglike(
    m_obs,
    m_obs_err,
    m_model,
    mu_err,
    z,
    completeness_model,
    m_grid,
    magnitude_support,
    sigma_completeness=0.0,
    tiny=1e-300,
    f_host_2500_psf=None,
    alpha_lambda=None,
    group_index=None,
):
    """
    Compute log-likelihood contribution from magnitude-limited sample selection.

    m_obs   : array (N_obj,) observed apparent magnitudes
    m_model : array (N_obj,) model-predicted apparent magnitudes
    mu_err  : array (N_obj,) Gaussian sigma for each magnitude
    z       : array (N_obj,) redshifts
    m_grid  : array (N_grid,) magnitude grid (e.g., the map's mag_centers)
    sigma_completeness : float, optional physical scatter in the selection variable.
        This should not be set from the completeness-map smoothing bandwidth.
    group_index : array (N_obj,), optional per-object map index for grouped
        completeness models.
    """
    m_grid = np.asarray(m_grid, dtype=float)
    magnitude_support = _validate_magnitude_support(magnitude_support)
    integration_grid = _cached_magnitude_integration_grid(
        completeness_model, m_grid, magnitude_support
    )
    _validate_observed_magnitude_support(m_obs, magnitude_support)
    z      = np.asarray(z)
    m_model = np.asarray(m_model)
    mu_err  = np.asarray(mu_err)

    # shared pieces
    sig = np.sqrt(mu_err[:, None]**2 + float(sigma_completeness)**2)   # (N,1)

    nodes = _selection_integration_nodes(
        completeness_model, integration_grid, z, group_index
    )  # (1,G) or (N,G), exact at each object's hard cut
    p_det = _cached_completeness_pdet(
        completeness_model,
        nodes,
        z,
        f_host_2500_psf=f_host_2500_psf,
        alpha_lambda=alpha_lambda,
        group_index=group_index,
    )

    # Model-centered selection factor Z_i and its first two moments, exact
    # for the piecewise-linear map (independent of the map's bin size).
    Z, m_Z, m2_Z = _piecewise_linear_gaussian_moments(
        nodes, p_det, m_model[:, None], sig
    )
    core = (Z.copy(), m_Z.copy(), m2_Z.copy())

    bright, faint = _selection_tail_moments(
        completeness_model,
        m_model,
        sig[:, 0],
        z,
        f_host_2500_psf=f_host_2500_psf,
        alpha_lambda=alpha_lambda,
        group_index=group_index,
    )
    Z_bright, m_Z_bright, m2_Z_bright = bright
    Z_faint, m_Z_faint, m2_Z_faint = faint
    Z += Z_bright + Z_faint
    m_Z += m_Z_bright + m_Z_faint
    m2_Z += m2_Z_bright + m2_Z_faint
    _store_selection_component_diagnostics(
        completeness_model,
        core=core,
        bright=bright,
        faint=faint,
        reference=m_model,
    )
    Z = np.clip(Z, tiny, None)                                          # guard denom

    # Debias for plotting (the scatter is mostly in M, not Malmquist)
    # If the selection integral is effectively zero, the conditional
    # expectation is undefined. In that case keep the debias correction at
    # zero instead of manufacturing huge magnitude shifts from tiny/tiny.
    valid_Z = Z > (100.0 * tiny)
    E = np.where(valid_Z, m_Z / Z, m_model)
    E2 = np.where(valid_Z, m2_Z / Z, m_model**2)
    dmi_obs = E - m_model
    sigma_sel = np.sqrt(np.clip(E2 - E**2, 0.0, None))

    blob = np.vstack([Z.astype(float), dmi_obs.astype(float), sigma_sel.astype(float)])
    loglike_terms = np.log(Z)

    return np.sum(loglike_terms), blob


def completeness_loglike_posterior_draws(
    m_obs,
    m_obs_err,
    m_model_draws,
    reference_m_model,
    mu_err,
    draw_counts,
    z,
    completeness_model,
    m_grid,
    magnitude_support,
    sigma_completeness=0.0,
    tiny=1e-300,
    f_host_2500_psf=None,
    alpha_lambda=None,
    draw_chunk_size=8,
    group_index=None,
):
    """Selection normalization marginalized over empirical model draws."""
    del m_obs_err  # Retained for the same calling contract as completeness_loglike.
    m_grid = np.asarray(m_grid, dtype=float)
    magnitude_support = _validate_magnitude_support(magnitude_support)
    integration_grid = _cached_magnitude_integration_grid(
        completeness_model, m_grid, magnitude_support
    )
    _validate_observed_magnitude_support(m_obs, magnitude_support)
    z = np.asarray(z, dtype=float)
    centers = np.asarray(m_model_draws, dtype=float)
    reference = np.asarray(reference_m_model, dtype=float)
    mu_err = np.asarray(mu_err, dtype=float)
    counts = np.asarray(draw_counts, dtype=int)
    if centers.ndim != 2:
        raise ValueError("m_model_draws must be a two-dimensional array.")
    n_objects, n_draws = centers.shape
    if (
        reference.shape != (n_objects,)
        or mu_err.shape != (n_objects,)
        or counts.shape != (n_objects,)
        or z.shape != (n_objects,)
    ):
        raise ValueError(
            "Posterior-draw completeness inputs must share the object axis."
        )
    if np.any((counts <= 0) | (counts > n_draws)):
        raise ValueError("Posterior-draw completeness counts are invalid.")
    if np.any(~np.isfinite(mu_err)) or np.any(mu_err <= 0.0):
        raise ValueError(
            "Posterior-draw completeness errors must be finite and positive."
        )

    nodes = _selection_integration_nodes(
        completeness_model, integration_grid, z, group_index
    )
    p_det = _cached_completeness_pdet(
        completeness_model,
        nodes,
        z,
        f_host_2500_psf=f_host_2500_psf,
        alpha_lambda=alpha_lambda,
        group_index=group_index,
    )
    sigma = np.sqrt(mu_err**2 + float(sigma_completeness) ** 2)
    Z_raw = np.zeros(n_objects, dtype=float)
    m_Z = np.zeros(n_objects, dtype=float)
    m2_Z = np.zeros(n_objects, dtype=float)
    draw_axis = np.arange(n_draws)[None, :]
    chunk_size = max(1, int(draw_chunk_size))
    for start in range(0, n_draws, chunk_size):
        stop = min(start + chunk_size, n_draws)
        valid = draw_axis[:, start:stop] < counts[:, None]
        moments = _piecewise_linear_gaussian_moments(
            nodes[:, None, :],
            p_det[:, None, :],
            centers[:, start:stop, None],
            sigma[:, None, None],
        )
        Z_raw += np.sum(np.where(valid, moments[0], 0.0), axis=1)
        m_Z += np.sum(np.where(valid, moments[1], 0.0), axis=1)
        m2_Z += np.sum(np.where(valid, moments[2], 0.0), axis=1)
    Z_raw /= counts
    m_Z /= counts
    m2_Z /= counts
    core = (Z_raw.copy(), m_Z.copy(), m2_Z.copy())
    bright, faint = _selection_tail_moments(
        completeness_model,
        centers,
        sigma[:, None],
        z,
        f_host_2500_psf=f_host_2500_psf,
        alpha_lambda=alpha_lambda,
        group_index=group_index,
    )
    valid_draws = draw_axis < counts[:, None]
    bright = tuple(np.sum(np.where(valid_draws, value, 0.0), axis=1) / counts for value in bright)
    faint = tuple(np.sum(np.where(valid_draws, value, 0.0), axis=1) / counts for value in faint)
    Z_raw += bright[0] + faint[0]
    m_Z += bright[1] + faint[1]
    m2_Z += bright[2] + faint[2]
    _store_selection_component_diagnostics(
        completeness_model,
        core=core,
        bright=bright,
        faint=faint,
        reference=reference,
    )
    Z = np.clip(Z_raw, tiny, None)
    usable = Z_raw > (100.0 * tiny)
    expectation = np.where(usable, m_Z / Z, reference)
    expectation2 = np.where(usable, m2_Z / Z, reference**2)
    blob = np.vstack(
        [
            Z.astype(float),
            (expectation - reference).astype(float),
            np.sqrt(
                np.clip(expectation2 - expectation**2, 0.0, None)
            ).astype(float),
        ]
    )
    return float(np.sum(np.log(Z))), blob


def _joint_attenuation_draw_arrays(agn_data, hubble_magnitude):
    required = {
        JOINT_DEREDDENED_MAG_DRAWS_COL,
        JOINT_ATTENUATED_MAG_DRAWS_COL,
        JOINT_POSTERIOR_VALID_COUNT_COL,
    }
    missing = sorted(required - set(agn_data))
    if missing:
        raise KeyError(
            "joint-posterior attenuation selection requires aligned spectra "
            f"v3 fields {missing}."
        )

    def matrix(column):
        raw = np.asarray(agn_data[column])
        if raw.ndim == 1 and raw.dtype == object:
            raw = np.stack(raw)
        return np.asarray(raw, dtype=float)

    dereddened = matrix(JOINT_DEREDDENED_MAG_DRAWS_COL)
    attenuated = matrix(JOINT_ATTENUATED_MAG_DRAWS_COL)
    counts_raw = np.asarray(agn_data[JOINT_POSTERIOR_VALID_COUNT_COL])
    hubble_magnitude = np.asarray(hubble_magnitude, dtype=float)
    if dereddened.ndim != 2 or attenuated.shape != dereddened.shape:
        raise ValueError("Paired joint-posterior magnitude draws must have identical 2D shapes.")
    n_objects, n_draws = dereddened.shape
    if counts_raw.shape != (n_objects,) or hubble_magnitude.shape != (n_objects,):
        raise ValueError("Joint-posterior fields must share the Hubble object axis.")
    if not np.all(np.isfinite(counts_raw)) or not np.all(counts_raw == np.floor(counts_raw)):
        raise ValueError("Joint-posterior valid counts must be exact integers.")
    counts = counts_raw.astype(int)
    if np.any((counts <= 0) | (counts > n_draws)):
        raise ValueError("Joint-posterior valid counts are outside the stored draw axis.")
    valid = np.arange(n_draws)[None, :] < counts[:, None]
    if np.any(~np.isfinite(dereddened[valid])) or np.any(~np.isfinite(attenuated[valid])):
        raise ValueError("Valid joint-posterior magnitude draws must be finite.")
    if np.any(attenuated[valid] < dereddened[valid] - 1e-12):
        raise ValueError("Attenuated magnitude draws cannot be brighter than paired dereddened draws.")
    return dereddened, attenuated, counts


def joint_posterior_completeness_loglike_for_data(
    *, completeness_params, agn_data, hubble_magnitude,
    hubble_magnitude_error, hubble_model_magnitude, hubble_total_error, z,
):
    """Marginalize the simple 2D selection integral over paired spectra-v3 draws."""
    model, m_grid = completeness_params[:2]
    m_grid = np.asarray(m_grid, dtype=float)
    magnitude_support = getattr(
        model, "magnitude_support", (float(m_grid[0]), float(m_grid[-1]))
    )
    integration_grid = _cached_magnitude_integration_grid(
        model, m_grid, magnitude_support
    )
    _validate_observed_magnitude_support(
        agn_data[COMPLETENESS_MAG_COL], magnitude_support
    )
    hubble_magnitude = np.asarray(hubble_magnitude, dtype=float)
    model_magnitude = np.asarray(hubble_model_magnitude, dtype=float)
    total_error = np.asarray(hubble_total_error, dtype=float)
    magnitude_error = np.asarray(hubble_magnitude_error, dtype=float)
    external_error = np.sqrt(np.clip(total_error**2 - magnitude_error**2, 0.0, None))
    if np.any(~np.isfinite(external_error)) or np.any(external_error <= 0.0):
        raise ValueError("Joint-posterior external errors must be finite and positive.")
    dereddened, attenuated, counts = _joint_attenuation_draw_arrays(
        agn_data, hubble_magnitude
    )
    valid = np.arange(dereddened.shape[1])[None, :] < counts[:, None]
    epsilon = dereddened - hubble_magnitude[:, None]
    attenuation = attenuated - dereddened
    centers = model_magnitude[:, None] + epsilon + attenuation
    z = np.asarray(z, dtype=float)
    group_index = completeness_group_index_for_data(agn_data, model)
    nodes = _selection_integration_nodes(model, integration_grid, z, group_index)
    p_det = _cached_completeness_pdet(model, nodes, z, group_index=group_index)
    sigma = external_error[:, None, None]
    selection_z, selection_mz, selection_m2z = _piecewise_linear_gaussian_moments(
        nodes[:, None, :], p_det[:, None, :], centers[:, :, None], sigma
    )
    # Moments of the Hubble magnitude m - attenuation (attenuation fixed per draw).
    component_z = np.where(valid, selection_z, 0.0)
    component_mz = np.where(valid, selection_mz - attenuation * selection_z, 0.0)
    component_m2z = np.where(
        valid,
        selection_m2z - 2.0 * attenuation * selection_mz + attenuation**2 * selection_z,
        0.0,
    )
    core_components = (component_z.copy(), component_mz.copy(), component_m2z.copy())
    bright, faint = _selection_tail_moments(
        model,
        centers,
        external_error[:, None],
        z,
        group_index=group_index,
    )
    tail_z = bright[0] + faint[0]
    tail_selection_mz = bright[1] + faint[1]
    tail_selection_m2z = bright[2] + faint[2]
    bright_hubble = (
        bright[0],
        bright[1] - attenuation * bright[0],
        bright[2] - 2.0 * attenuation * bright[1] + attenuation**2 * bright[0],
    )
    faint_hubble = (
        faint[0],
        faint[1] - attenuation * faint[0],
        faint[2] - 2.0 * attenuation * faint[1] + attenuation**2 * faint[0],
    )
    component_z += tail_z
    component_mz += tail_selection_mz - attenuation * tail_z
    component_m2z += (
        tail_selection_m2z
        - 2.0 * attenuation * tail_selection_mz
        + attenuation**2 * tail_z
    )
    component_z = np.where(valid, component_z, 0.0)
    component_mz = np.where(valid, component_mz, 0.0)
    component_m2z = np.where(valid, component_m2z, 0.0)
    norm = counts.astype(float)
    averaged_components = []
    for moments in (core_components, bright_hubble, faint_hubble):
        averaged_components.append(
            tuple(
                np.sum(np.where(valid, value, 0.0), axis=1) / norm
                for value in moments
            )
        )
    _store_selection_component_diagnostics(
        model,
        core=averaged_components[0],
        bright=averaged_components[1],
        faint=averaged_components[2],
        reference=model_magnitude,
    )
    z_raw = np.sum(component_z, axis=1) / norm
    mz = np.sum(component_mz, axis=1) / norm
    m2z = np.sum(component_m2z, axis=1) / norm
    z_safe = np.clip(z_raw, 1e-300, None)
    usable = z_raw > 1e-298
    expectation = np.where(usable, mz / z_safe, model_magnitude)
    expectation2 = np.where(usable, m2z / z_safe, model_magnitude**2)
    blob = np.vstack([
        z_safe,
        expectation - model_magnitude,
        np.sqrt(np.clip(expectation2 - expectation**2, 0.0, None)),
    ])
    return float(np.sum(np.log(z_safe))), blob



# --- Log-likelihood ---
def empty_blob(N_obj):
    # FIX: always return (3, N_obj) float array
    return np.zeros((3, N_obj), dtype=float)


def pantheon_distance_modulus(cosmo, z_hd, z_hel):
    """Return the Pantheon+ distance modulus for separate HD/heliocentric z.

    Pantheon+ uses the Hubble-diagram redshift for the comoving-distance
    integral and the heliocentric redshift for the photon redshift factor:

        D_L = (1 + z_hel) D_C(z_hd).

    All cosmologies supported by this pipeline are flat, so ``D_C`` is also
    the transverse comoving distance.
    """
    z_hd = np.asarray(z_hd, dtype=float)
    z_hel = np.asarray(z_hel, dtype=float)
    if z_hd.shape != z_hel.shape:
        raise ValueError(
            "Pantheon zHD and zHEL must have identical shapes; "
            f"got {z_hd.shape} and {z_hel.shape}."
        )
    if not np.all(np.isfinite(z_hd)):
        raise ValueError("Pantheon zHD must contain only finite values.")
    if not np.all(np.isfinite(z_hel)):
        raise ValueError("Pantheon zHEL must contain only finite values.")

    dc_mpc = np.asarray(cosmo.comoving_distance(z_hd).value, dtype=float)
    dl_mpc = (1.0 + z_hel) * dc_mpc
    if not np.all(np.isfinite(dl_mpc)) or np.any(dl_mpc <= 0.0):
        raise ValueError(
            "Pantheon mixed-redshift luminosity distances must be finite and positive."
        )
    return 5.0 * np.log10(dl_mpc) + 25.0


def log_likelihood_pantheon_cephdist(params, pantheon_data, _sna_L, _sna_Lower, _sna_LogdetCov,
                                     cosmo, use_full_cov, use_ceph_dist_calibration=True):
    """
    Uses only SNe with (zHD > 0.01) OR IS_CALIBRATOR == True.
    For calibrators, replaces cosmological μ with Cepheid host distances.
    """
    # --- selection mask ---
    # also applied when loading pantheon data in hubble_utils.py
    is_calib_bool = np.asarray(pantheon_data['IS_CALIBRATOR'], dtype=bool)
    mask = (pantheon_data['zHD'] > 0.01) | is_calib_bool

    # --- subset data ---
    zHD = pantheon_data['zHD'][mask]
    try:
        zHEL = pantheon_data['zHEL'][mask]
    except KeyError as exc:
        raise KeyError(
            "Pantheon likelihood requires the zHEL field; "
            "zHD is not a valid fallback for the photon redshift factor."
        ) from exc
    m_b_corr = pantheon_data['m_b_corr'][mask]
    is_calib_sel = is_calib_bool[mask]

    # --- cosmological / Cepheid μ ---
    sn_mu_model = pantheon_distance_modulus(cosmo, zHD, zHEL)
    if use_ceph_dist_calibration:
        sn_mu_model[is_calib_sel] = pantheon_data['CEPH_DIST'][mask][is_calib_sel]

    # --- residuals ---
    res_snia = m_b_corr - (sn_mu_model + params['M0_sn'])

    # --- likelihood ---
    if use_full_cov:
        # Expect Cholesky & logdet for the *masked* subset
        n = res_snia.size
        if _sna_L is None or _sna_LogdetCov is None:
            raise ValueError("Full-cov mode requires _sna_L and _sna_LogdetCov for the masked subset.")
        # basic dimension check to catch mismatches early
        if _sna_L.shape[0] != n or _sna_L.shape[1] != n:
            raise ValueError(
                f"Covariance Cholesky shape {_sna_L.shape} does not match masked data length {n}. "
                "Pass the covariance for the same mask."
            )
        quad_form = res_snia.T @ cho_solve((_sna_L, _sna_Lower), res_snia)
        ll_snia = -0.5 * quad_form - 0.5 * _sna_LogdetCov - 0.5 * n * np.log(2 * np.pi)
    else:
        sigma = pantheon_data['MU_SH0ES_ERR_DIAG'][mask]
        ll_snia = _normal_logpdf_sum(res_snia, sigma)

    return ll_snia

# --- Weak-lensing scatter from comoving distance (Shah+2022 arxiv:2203.09865) ---
def sigma_lens_from_dc(z, cosmo, amp=0.06, z_ref=1.0, power=3/2):
    """
    Return sigma_lens (mag) = amp * [dC(z)/dC(z_ref)]**power
    using comoving distances from the provided cosmology.
    """
    z = np.atleast_1d(z)
    dc   = cosmo.comoving_distance(z).value        # Mpc (units cancel in the ratio)
    dc_1 = float(cosmo.comoving_distance(z_ref).value)
    ratio = np.clip(dc / dc_1, 0.0, None)
    return amp * ratio**power


def sigma_mu_from_z_err(z, z_err, cosmo, gamma_mean_z=0.0):
    """
    Project redshift uncertainty onto distance-modulus uncertainty with a
    central finite difference in z.
    """
    z = np.asarray(z, dtype=float)
    z_err = np.asarray(z_err, dtype=float)
    z_lo = np.maximum(z - z_err, 1e-8)
    z_hi = np.maximum(z + z_err, z_lo + 1e-8)
    mu_lo = cosmo.distmod(z_lo).value
    mu_hi = cosmo.distmod(z_hi).value
    # Propagate the shared redshift through mu(z) + M(z), including the
    # cross term rather than adding independent variances. The pivot cancels.
    delta_mean = float(gamma_mean_z) * np.log10((1.0 + z_hi) / (1.0 + z_lo))
    sigma_mu = 0.5 * np.abs(mu_hi - mu_lo + delta_mean)
    return np.where(np.isfinite(z_err) & (z_err > 0.0), sigma_mu, 0.0)

def log_likelihood(theta, *, agn_data, pantheon_data, 
                   _sna_L, _sna_Lower, _sna_LogdetCov,
                   cosmo_model, completeness_params,
                   z_pivot_agn,
                   agn_pivot_context,
                   agn_calibrators_data=None,
                   use_planck_h0_prior=False,
                   use_planck_om_prior=False,
                   prior_profile=DEFAULT_PRIOR_PROFILE,
                   fixed_h0=None,
                   use_ceph_dist_calibration=True,
                   use_alpha_lambda_term=False,
                   use_eta_sigma_term=False,
                   use_redshift_mean_term=False,
                   use_f_agn_psf_2500_sigmoid_term=False,
                   use_f_agn_psf_2500_flux_fraction_term=False,
                   use_redshift_log_f_term=False,
                   early_de_guard=False,
                   only_sna=False,
                   only_agn=False,
                   use_full_cov=False,
                   selection_attenuation_mode="fixed-offset",
                   light_curve_uncertainty_mode="covariance",
                   eiv_mode=None,
                   eiv_free_error_scale=False):
    # eiv_mode None: the default (latent-lf; none for SN-only fits). "none" gives the forward likelihood.
    eiv_mode = resolve_eiv_mode(eiv_mode, only_sna=only_sna)
    selection_attenuation_mode = normalize_selection_attenuation_mode(
        selection_attenuation_mode
    )
    light_curve_uncertainty_mode = normalize_light_curve_uncertainty_mode(
        light_curve_uncertainty_mode
    )
    eiv_active = eiv_is_active(eiv_mode)
    if eiv_active and (
        light_curve_uncertainty_mode != "covariance"
        or use_alpha_lambda_term
        or use_eta_sigma_term
        or use_redshift_mean_term
        or use_f_agn_psf_2500_sigmoid_term
        or use_f_agn_psf_2500_flux_fraction_term
        or use_redshift_log_f_term
    ):
        raise NotImplementedError(
            "The latent-lf errors-in-variables likelihood supports only the "
            "two-regressor (log sigma, log tau) model with the light-curve "
            "covariance uncertainty mode."
        )
    if (
        light_curve_uncertainty_mode == "posterior-draws"
        and selection_attenuation_mode == "joint-posterior"
    ):
        raise NotImplementedError(
            "Simultaneous light-curve posterior-draw and spectra "
            "joint-posterior selection marginalization is not yet supported."
        )
    priors, model_labels, model_labels_latex = get_model_params(
        cosmo_model,
        only_sna=only_sna,
        only_agn=only_agn,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        fixed_h0=fixed_h0,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        eiv_mode=eiv_mode,
        eiv_free_error_scale=eiv_free_error_scale,
    )
    model_priors = {key: priors[key] for key in model_labels}
    params = dict(zip(model_labels, theta))

    # We'll need N_obj to create a fixed-shape blob for ALL branches
    N_obj = len(agn_data['z'])  # used for consistent blobs

    # Prior bounds
    for key, (low, high) in model_priors.items():
        if low > high:
            raise ValueError(f"For key {key} prior: Low {low} > high {high}")
        if low == high:
            if not np.isclose(params[key], low, rtol=0.0, atol=1e-12):
                return -np.inf, empty_blob(N_obj)
        elif not (low < params[key] < high):
            return -np.inf, empty_blob(N_obj)

    # Cosmology (you can ignore if your background is non-parametric; here it's kept for AGN and/or SN-vs-cosmo fits)
    if cosmo_model == 'FlatwCDM':
        cosmo = FlatwCDM(H0=params['H0'], Om0=params['Om0'], w0=params['w0'])
    elif cosmo_model == 'Flatw0waCDM':
        cosmo = Flatw0waCDM(H0=params['H0'], Om0=params['Om0'], w0=params['w0'], wa=params['wa'])
        if early_de_guard and params['w0'] + params['wa'] >= 0:  # "no early DE" guard
            return -np.inf, empty_blob(N_obj)
    elif cosmo_model == 'FlatLambdaCDM':
        cosmo = FlatLambdaCDM(H0=params['H0'], Om0=params['Om0'])

    if only_agn:
        ll_snia = 0.0
    else:
        ll_snia = log_likelihood_pantheon_cephdist(
            params,
            pantheon_data,
            _sna_L,
            _sna_Lower,
            _sna_LogdetCov,
            cosmo,
            use_full_cov,
            use_ceph_dist_calibration=use_ceph_dist_calibration,
        )
    
    if only_sna:
        return ll_snia, empty_blob(N_obj)

    if eiv_active:
        # Latent-luminosity errors-in-variables likelihood: ln p(x_obs | m, z)
        # with the parent LF as the population prior.  The selection depends
        # on (m_att, z) only and cancels exactly (see hubble_eiv_lf).
        z = np.asarray(agn_data['z'], dtype=float)
        mu_eiv, sigma_lens_eiv, sigma_mu_z_eiv = eiv_distance_terms(
            z, np.asarray(agn_data['z_err'], dtype=float), cosmo
        )
        ll_eiv, eiv_blob = eiv_lf_agn_loglike(
            params,
            agn_data,
            mu_cosmo=mu_eiv,
            sigma_lens=sigma_lens_eiv,
            sigma_mu_z=sigma_mu_z_eiv,
            pivots=agn_pivot_context.values,
        )
        if not np.isfinite(ll_eiv):
            return -np.inf, empty_blob(N_obj)
        return ll_snia + ll_eiv, eiv_blob

    # ------------------------
    # AGN likelihood
    # ------------------------
    # ``agn_data`` is usually a dictionary of ndarrays during the fit, but
    # direct completeness summaries can pass pandas Series.  Normalize these
    # numerical likelihood inputs before using NumPy-style broadcasting such
    # as ``m_obs[:, None]`` in posterior-draw mode.
    z = np.asarray(agn_data['z'], dtype=float)
    z_err = np.asarray(agn_data['z_err'], dtype=float)
    m_obs = np.asarray(agn_data['apparent_mag_2500'], dtype=float)
    m_err = np.asarray(agn_data['apparent_mag_2500_err'], dtype=float)

    agn_params_arr = agn_model_pack_params(
        params,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    agn_obs_arr, agn_err_arr, agn_pivot_arr = agn_model_pack_obs(
        agn_data,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        pivot_context=agn_pivot_context,
    )

    M_pred = M_model_agn(
        agn_params_arr,
        agn_obs_arr,
        agn_pivot_arr,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    M_pred_draws = None
    light_curve_draw_counts = None
    if light_curve_uncertainty_mode == "posterior-draws":
        sigma_draws, tau_draws, light_curve_draw_counts = (
            _light_curve_posterior_draw_arrays(agn_data)
        )
        M_pred_draws = _agn_magnitude_posterior_draws(
            M_pred,
            agn_params_arr,
            agn_obs_arr,
            sigma_draws,
            tau_draws,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=(
                use_f_agn_psf_2500_sigmoid_term
            ),
            use_f_agn_psf_2500_flux_fraction_term=(
                use_f_agn_psf_2500_flux_fraction_term
            ),
        )
    M_pred_err, idx = M_model_agn_err(
        agn_params_arr,
        agn_obs_arr,
        agn_err_arr,
        agn_pivot_arr,
        check_negative=True,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        include_sigma_tau=(light_curve_uncertainty_mode == "covariance"),
    )
    if np.any(M_pred_err < 0):
        print(f"[ERROR] Negative AGN model error at indices: {idx}. Returning -inf log-likelihood.")
        print("For object_id: ", agn_data['object_id'][idx])
        raise ValueError("Negative AGN model error encountered.")
        # return -np.inf, empty_blob(N_obj)
    
    sigma_lens = sigma_lens_from_dc(z, cosmo)   # vector (same shape as z)
    sigma_mu_z = sigma_mu_from_z_err(z, z_err, cosmo, params.get("gamma_mean_z", 0.0) if use_redshift_mean_term else 0.0)

    log_f_eff = evaluate_log_f(
        params, z, z_pivot=z_pivot_agn, use_redshift_log_f_term=use_redshift_log_f_term
    )
    mu_err_sq = (
        m_err**2 +
        M_pred_err**2 +
        sigma_mu_z**2 +
        #(0.055 * z)**2 +
        sigma_lens**2 +
        #(np.exp(params['log_f']) + params['sigma_b'] * (1+z))**2
        np.exp(log_f_eff)**2
    )    

    mu_err = np.sqrt(mu_err_sq)
    mu_pred = m_obs - M_pred 

    mu_cosmo = cosmo.distmod(z).value

    if M_pred_draws is None:
        ll_agn = _normal_logpdf_sum(mu_pred - mu_cosmo, mu_err)
    else:
        ll_agn = _normal_logpdf_posterior_draw_mixture(
            m_obs[:, None] - M_pred_draws - mu_cosmo[:, None],
            mu_err,
            light_curve_draw_counts,
        )

    m_model = M_pred + mu_cosmo  # model-predicted magnitude

    ll_completeness = 0.0
    comp_blob = empty_blob(N_obj)
    if completeness_params is not None:
        completeness_model = completeness_params[0]
        mag_centers = completeness_params[1]
        (
            selection_magnitude,
            selection_magnitude_error,
            selection_model_magnitude,
            selection_total_error,
        ) = _attenuated_selection_inputs(
            agn_data,
            hubble_magnitude=m_obs,
            hubble_magnitude_error=m_err,
            hubble_model_magnitude=m_model,
            hubble_total_error=mu_err,
        )
        if selection_attenuation_mode == "fixed-offset":
            completeness_kwargs = dict(
                m_obs=selection_magnitude,
                m_obs_err=selection_magnitude_error,
                mu_err=selection_total_error,
                z=z,
                completeness_model=completeness_model,
                m_grid=mag_centers,
                magnitude_support=getattr(
                    completeness_model,
                    "magnitude_support",
                    (float(mag_centers[0]), float(mag_centers[-1])),
                ),
                sigma_completeness=0.0,
                f_host_2500_psf=agn_data.get(COMPLETENESS_FHOST_COL),
                alpha_lambda=agn_data.get("alpha_lambda"),
                group_index=completeness_group_index_for_data(
                    agn_data, completeness_model
                ),
            )
            if M_pred_draws is None:
                ll_completeness, comp_blob = completeness_loglike(
                    m_model=selection_model_magnitude,
                    **completeness_kwargs,
                )
            else:
                selection_model_draws = (
                    selection_model_magnitude[:, None]
                    + M_pred_draws
                    - M_pred[:, None]
                )
                ll_completeness, comp_blob = (
                    completeness_loglike_posterior_draws(
                        m_model_draws=selection_model_draws,
                        reference_m_model=selection_model_magnitude,
                        draw_counts=light_curve_draw_counts,
                        **completeness_kwargs,
                    )
                )
        else:
            ll_completeness, comp_blob = joint_posterior_completeness_loglike_for_data(
                completeness_params=completeness_params,
                agn_data=agn_data,
                hubble_magnitude=m_obs,
                hubble_magnitude_error=m_err,
                hubble_model_magnitude=m_model,
                hubble_total_error=mu_err,
                z=z,
            )

    # ll_cmb, _ = loglike_cmb_theta_simple(cosmo)
    
    ll = ll_snia + ll_agn - ll_completeness
    return ll, comp_blob

def log_likelihood_nearbylcs(
    theta, *, 
    agn_data,                 # main AGN sample
    agn_calibrators_data,     # separate table with AGN_IS_CALIBRATOR, MU_CAL, MU_CAL_ERR
    pantheon_data,            # unused here; kept for API symmetry
    _sna_L, _sna_Lower, _sna_LogdetCov,
    cosmo_model, completeness_params,
    z_pivot_agn,
    agn_pivot_context,
    use_planck_h0_prior=False,
    use_planck_om_prior=False,
    prior_profile=DEFAULT_PRIOR_PROFILE,
    fixed_h0=None,
    use_ceph_dist_calibration=True,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term=False,
    early_de_guard=False,
    only_sna=False,
    only_agn=False,
    use_full_cov=False,
    selection_attenuation_mode="fixed-offset",
    light_curve_uncertainty_mode="covariance",
):
    """
    AGN likelihood with separate calibrators table.

    - Non-calibrator AGN: compare mu_pred to mu_cosmo (standard), apply your z-window.
    - Calibrators: use *only* agn_calibrators_data (no merge with agn_data):
        replace mu_cosmo with MU_CAL and use MU_CAL_ERR (plus model & intrinsic terms).
    """

    selection_attenuation_mode = normalize_selection_attenuation_mode(
        selection_attenuation_mode
    )
    light_curve_uncertainty_mode = normalize_light_curve_uncertainty_mode(
        light_curve_uncertainty_mode
    )
    if light_curve_uncertainty_mode != "covariance":
        raise NotImplementedError(
            "posterior-draws light-curve uncertainty is not yet supported with "
            "the separate nearby-AGN calibrator likelihood."
        )
    priors, model_labels, model_labels_latex = get_model_params(
        cosmo_model,
        only_sna=only_sna,
        only_agn=only_agn,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        fixed_h0=fixed_h0,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    model_priors = {key: priors[key] for key in model_labels}
    params = dict(zip(model_labels, theta))

    # Fixed-size blob for downstream consumers
    N_obj = len(agn_data['z'])

    # ---- Priors ----
    for key, (low, high) in model_priors.items():
        if low > high:
            raise ValueError(f"For key {key} prior: Low {low} > high {high}")
        if low == high:
            if not np.isclose(params[key], low, rtol=0.0, atol=1e-12):
                return -np.inf, empty_blob(N_obj)
        elif not (low < params[key] < high):
            return -np.inf, empty_blob(N_obj)

    # ---- Cosmology ----
    if cosmo_model == 'FlatwCDM':
        cosmo = FlatwCDM(H0=params['H0'], Om0=params['Om0'], w0=params['w0'])
    elif cosmo_model == 'Flatw0waCDM':
        cosmo = Flatw0waCDM(H0=params['H0'], Om0=params['Om0'], w0=params['w0'], wa=params['wa'])
        if early_de_guard and params['w0'] + params['wa'] >= 0:  # "no early DE" guard
            return -np.inf, empty_blob(N_obj)
    elif cosmo_model == 'FlatwpwaCDM':
        cosmo = FlatwpwaCDM(H0=params['H0'], Om0=params['Om0'], wp=params['wp'], wa=params['wa'], zp=z_pivot_agn)
    elif cosmo_model == 'FlatLambdaCDM':
        cosmo = FlatLambdaCDM(H0=params['H0'], Om0=params['Om0'])

    # ========================
    # 1) NON-CALIBRATOR AGN
    # ========================
    # Exclude objects present as calibrators (where AGN_IS_CALIBRATOR==True) from agn_data
    cal_mask_tbl = np.asarray(agn_calibrators_data['AGN_IS_CALIBRATOR'], dtype=bool)
    cal_ids = set(np.asarray(agn_calibrators_data['object_id'])[cal_mask_tbl].astype(str).tolist())

    ids_agn = np.asarray(agn_data['object_id']).astype(str)
    mask_noncal = np.array([oid not in cal_ids for oid in ids_agn], dtype=bool)

    z_nc     = agn_data['z'][mask_noncal]
    z_err_nc = agn_data['z_err'][mask_noncal]
    m_obs_nc = agn_data['apparent_mag_2500'][mask_noncal]
    m_err_nc = agn_data['apparent_mag_2500_err'][mask_noncal]

    agn_params_arr = agn_model_pack_params(
        params,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )

    # pack obs/errs for the non-calibrator subset
    agn_obs_arr_nc, agn_err_arr_nc, agn_pivot_arr_nc = agn_model_pack_obs(
        {k: v[mask_noncal] for k, v in agn_data.items()},
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        pivot_context=agn_pivot_context,
    )

    M_pred_nc = M_model_agn(
        agn_params_arr,
        agn_obs_arr_nc,
        agn_pivot_arr_nc,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    M_pred_err_nc, idx_nc = M_model_agn_err(
        agn_params_arr,
        agn_obs_arr_nc,
        agn_err_arr_nc,
        agn_pivot_arr_nc,
        check_negative=True,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    if np.any(M_pred_err_nc < 0):
        print(f"[ERROR] Negative AGN model error at indices (non-cal): {idx_nc}.")
        raise ValueError("Negative AGN model error (non-calibrators).")

    mu_pred_nc  = m_obs_nc - M_pred_nc
    mu_cosmo_nc = cosmo.distmod(z_nc).value

    sigma_lens = sigma_lens_from_dc(z_nc, cosmo)   # vector (same shape as z)
    sigma_mu_z_nc = sigma_mu_from_z_err(z_nc, z_err_nc, cosmo, params.get("gamma_mean_z", 0.0) if use_redshift_mean_term else 0.0)

    log_f_eff_nc = evaluate_log_f(
        params, z_nc, z_pivot=z_pivot_agn, use_redshift_log_f_term=use_redshift_log_f_term
    )
    mu_err_nc = np.sqrt(
        m_err_nc**2 +
        M_pred_err_nc**2 +
        sigma_mu_z_nc**2 +
        sigma_lens**2 +
        #(0.055 * z_nc)**2 +
        np.exp(log_f_eff_nc)**2
    )

    ll_agn_noncal = _normal_logpdf_sum(mu_pred_nc - mu_cosmo_nc, mu_err_nc)

    # ========================
    # 2) CALIBRATOR AGN (agn_calibrators_data ONLY)
    # ========================
    # Use only rows where AGN_IS_CALIBRATOR is True
    cal_ids_tbl = np.asarray(agn_calibrators_data['object_id']).astype(str)[cal_mask_tbl]
    if cal_ids_tbl.size > 0:
        m_obs_c    = agn_calibrators_data['apparent_mag_2500'][cal_mask_tbl]
        m_err_c    = agn_calibrators_data['apparent_mag_2500_err'][cal_mask_tbl]
        mu_cal     = agn_calibrators_data['MU_CAL'][cal_mask_tbl]
        mu_cal_err = agn_calibrators_data['MU_CAL_ERR'][cal_mask_tbl]

        # Pack obs/errs from the calibrator table itself
        # (Assumes packers accept dict-like with the same column names as agn_data)
        agn_obs_arr_c, agn_err_arr_c, agn_pivot_arr_c = agn_model_pack_obs(
            {k: agn_calibrators_data[k][cal_mask_tbl] for k in agn_calibrators_data.keys()},
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            pivot_context=agn_pivot_context,
        )

        M_pred_c = M_model_agn(
            agn_params_arr,
            agn_obs_arr_c,
            agn_pivot_arr_c,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        )
        M_pred_err_c, idx_c = M_model_agn_err(
            agn_params_arr,
            agn_obs_arr_c,
            agn_err_arr_c,
            agn_pivot_arr_c,
            check_negative=True,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        )
        if np.any(M_pred_err_c < 0):
            print(f"[ERROR] Negative AGN model error at indices (calibrators): {idx_c}.")
            raise ValueError("Negative AGN model error (calibrators).")

        mu_pred_c = m_obs_c - M_pred_c

        # For calibrators: drop z-terms; use provided MU_CAL_ERR
        log_f_eff_c = evaluate_log_f(
            params,
            agn_calibrators_data['z'][cal_mask_tbl],
            z_pivot=z_pivot_agn,
            use_redshift_log_f_term=use_redshift_log_f_term,
        )
        mu_err_c = np.sqrt(
            m_err_c**2 +
            M_pred_err_c**2 +
            np.exp(log_f_eff_c)**2 +
            mu_cal_err**2
        )

        ll_agn_cal = _normal_logpdf_sum(mu_pred_c - mu_cal, mu_err_c)
    else:
        raise ValueError("No calibrator AGN found in agn_calibrators_data where AGN_IS_CALIBRATOR is True.")
        ll_agn_cal = 0.0

    # ========================
    # 3) COMPLETENESS (non-calibrators only)
    # ========================
    ll_completeness = 0.0
    comp_blob = empty_blob(N_obj)
    if completeness_params is not None and np.any(mask_noncal):
        completeness_model = completeness_params[0]
        mag_centers = completeness_params[1]
        # model-predicted magnitude for non-calibrators (cosmo-anchored for selection)
        m_model_nc = M_pred_nc + mu_cosmo_nc
        agn_data_nc = {
            key: np.asarray(value)[mask_noncal]
            for key, value in agn_data.items()
        }
        (
            selection_magnitude_nc,
            selection_magnitude_error_nc,
            selection_model_magnitude_nc,
            selection_total_error_nc,
        ) = _attenuated_selection_inputs(
            agn_data_nc,
            hubble_magnitude=m_obs_nc,
            hubble_magnitude_error=m_err_nc,
            hubble_model_magnitude=m_model_nc,
            hubble_total_error=mu_err_nc,
        )
        if selection_attenuation_mode == "fixed-offset":
            ll_completeness, comp_blob = completeness_loglike(
                m_obs=selection_magnitude_nc,
                m_obs_err=selection_magnitude_error_nc,
                m_model=selection_model_magnitude_nc,
                mu_err=selection_total_error_nc,
                z=z_nc,
                completeness_model=completeness_model, m_grid=mag_centers,
                magnitude_support=getattr(
                    completeness_model,
                    "magnitude_support",
                    (float(mag_centers[0]), float(mag_centers[-1])),
                ),
                sigma_completeness=0.0,
                f_host_2500_psf=agn_data.get(COMPLETENESS_FHOST_COL, None)[mask_noncal] if agn_data.get(COMPLETENESS_FHOST_COL, None) is not None else None,
                alpha_lambda=agn_data.get("alpha_lambda", None)[mask_noncal] if agn_data.get("alpha_lambda", None) is not None else None,
                group_index=completeness_group_index_for_data(
                    agn_data, completeness_model, mask_noncal
                ),
            )
        else:
            ll_completeness, comp_blob = joint_posterior_completeness_loglike_for_data(
                completeness_params=completeness_params,
                agn_data=agn_data_nc,
                hubble_magnitude=m_obs_nc,
                hubble_magnitude_error=m_err_nc,
                hubble_model_magnitude=m_model_nc,
                hubble_total_error=mu_err_nc,
                z=z_nc,
            )

    # ========================
    # 4) Total
    # ========================
    ll = ll_agn_noncal + ll_agn_cal - ll_completeness
    return ll, comp_blob
