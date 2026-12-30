# Grid constants are imported throughout the scientific modules. Resolve direct
# CLI overrides first, before any of those imports bind their defaults.
if __name__ == "__main__":
    import os as _grid_os
    import sys as _grid_sys
    from qvc.hubble.completeness_grid import configure_grid_from_argv
    configure_grid_from_argv(_grid_sys.argv[1:], _grid_os.environ)

import os
import multiprocessing
import traceback

import argparse
import h5py
import json
from functools import partial
from pathlib import Path
from time import perf_counter

num_cores = os.environ.get("NUM_CORES", os.cpu_count()-2)
try:
    num_cores = int(num_cores)
except ValueError:
    print(f"Invalid NUM_CORES value '{num_cores}', ignoring.")
    num_cores = os.cpu_count()-2

if multiprocessing.current_process().name == "MainProcess":
    print(f"CPU Num Cores: {num_cores}")
os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={num_cores}"
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.cosmology import FlatwCDM, Flatw0waCDM, FlatLambdaCDM, FlatwpwaCDM
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve
from scipy import stats
from dynesty import DynamicNestedSampler
from dynesty import utils as dyfunc

plt.style.use(Path(__file__).with_name("style.mplstyle"))
z_pivot_sna = 0.0
z_pivot_agn = 1.5
DEFAULT_COMPLETENESS_SIM_FILE = None
DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2 = 5.0
Z_RANGE_SEMANTICS = "fit_only_v1"

from qvc.hubble.cuts import (
    COMPLETENESS_MAP_MAG_EDGE_MAX,
    COMPLETENESS_MAP_MAG_EDGE_MIN,
    COMPLETENESS_MAP_Z_EDGE_MAX,
    COMPLETENESS_MAP_Z_EDGE_MIN,
    COMPLETENESS_MAG_2500_MAX,
    COMPLETENESS_MAG_2500_MIN,
    COMPLETENESS_MAGNITUDE_SUPPORT_MODES,
    DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE,
    COMPLETENESS_TAIL_MAG_2500_MAX,
    COMPLETENESS_TAIL_MAG_2500_MIN,
    COMPLETENESS_N_MAG_BINS,
    COMPLETENESS_N_Z_BINS,
    COMPLETENESS_Z_MAX,
    COMPLETENESS_Z_MIN,
    CUT_TIER_CHOICES,
    SDSS_TARGET_SELECTION_CHOICES,
    normalize_cut_tier,
    normalize_completeness_magnitude_support_mode,
    normalize_sdss_target_selection,
)
from qvc.hubble.hubble_utils import (
    compare_models_by_log_evidence_all,
    compute_alpha_ox,
    compute_age_universe_with_error,
    compute_pivot_redshift,
    display_results_summary,
    derive_f_agn_psf_2500_columns,
    extract_cosmo_results_from_samples,
    get_qvc_result_dir,
    load_agn_data,
    load_chains,
    load_pantheon_data,
    posterior_corr,
    print_incremental_model_significance,
    reduced_chi_squared,
    render_ascii_table,
    read_quasars_from_hdf5_flat,
    report_pivots,
    save_chains,
    save_cosmo_results_hdf5,
    select_agn_subset_uniform_with_replacement,
    sym_percentile,
    write_results_tex_variables,
    _wrap_text_in_purple,
)
from qvc.hubble import hubble_eiv_lf
from qvc.hubble.hubble_eiv_lf import (
    EIV_DEFAULT_LF_MODEL,
    EIV_MODE_LATENT_LF,
    EIV_MODE_NONE,
    EIV_MODES,
    EIV_TAU_Z_ENV,
    build_eiv_lf_table,
    eiv_hyper_labels,
    eiv_is_active,
    normalize_eiv_mode,
    resolve_eiv_mode,
)
from qvc.hubble.hubble_likelihood import (
    JOINT_ATTENUATED_MAG_DRAWS_COL,
    JOINT_DEREDDENED_MAG_DRAWS_COL,
    JOINT_POSTERIOR_VALID_COUNT_COL,
    LIGHT_CURVE_UNCERTAINTY_MODES,
    SELECTION_ATTENUATION_MODES,
    _joint_attenuation_draw_arrays,
    _light_curve_posterior_draw_arrays,
    log_likelihood,
    log_likelihood_nearbylcs,
    normalize_light_curve_uncertainty_mode,
    normalize_selection_attenuation_mode,
    sigma_lens_from_dc,
    sigma_mu_from_z_err,
    warn_if_selection_tails_dominate,
)
from qvc.light_curve.posterior_draws import (
    LIGHT_CURVE_LOG_SIGMA_DRAW_COL,
    LIGHT_CURVE_LOG_TAU_RF_DRAW_COL,
    LIGHT_CURVE_POSTERIOR_VALID_COUNT_COL,
)
from qvc.hubble.hubble_plotting import (
    HUBBLE_PLOT_MAX_DRAWS,
    HubblePosteriorDrawSelection,
    get_hubble_posterior_sample_indices,
    plot_blr_diagnostics_summary,
    plot_blr_line_lags_vs_l2500,
    plot_completeness_pre_post_cut_audit,
    plot_completeness_diagnostics,
    plot_completeness_vs_mag_at_redshifts,
    plot_cosmo_corner,
    plot_debias_impact_diagnostics,
    plot_delta_m_flux_recal_vs_redshift,
    plot_dynesty,
    plot_fast_vs_uv_variability,
    plot_full_residuals_debiased_partial_controls,
    plot_hubble,
    plot_hubble_residual_normality,
    plot_hubble_residual_tail_diagnostics,
    plot_parameter_residual_diagnostics,
    plot_predicted_L2500_vs_sigmahat,
    plot_L2500_vs_sigma_tau_separate,
    plot_catalog_quantity_vs_sigma_tau_separate,
    plot_predicted_vs_actual_M2500,
    plot_redshift_histograms,
    plot_redshift_bin_residual_summary,
    plot_redshift_wiggle_diagnostics,
    plot_residuals_vs_alphaOX,
    plot_sigma_uv_mpred_correction,
    plot_spectral_fractions_cut_sample,
    plot_spectral_component_amplitudes,
)
from qvc.hubble.tex_utils import make_agn_csv_table, make_agn_latex_table
from qvc.hubble.hubble_model import (
    AGN_LOGF_Z_PARAM,
    AGN_PIVOT_RULE,
    AGN_UNROUNDED_PIVOT_RULE,
    AGN_FIXED_PIVOT_RULE,
    validate_fixed_agn_pivots,
    DEFAULT_PRIOR_PROFILE,
    WA_OFFCENTER_PRIOR_PROFILE,
    PRIOR_PROFILE_CHOICES,
    AgnPivotContext,
    agn_model_pack_obs,
    agn_model_pack_params,
    build_agn_pivot_context,
    evaluate_log_f,
    get_agn_model_spec,
    get_model_params,
    M_model_agn,
    M_model_agn_err,
    normalize_prior_profile,
    resolve_model_option_flags,
)
from qvc.hubble.hubble_bright_subsample import (
    BRIGHT_SUBSAMPLE_JSON_ATTR,
    BrightSubsampleCut,
    BrightSubsamplePlotData,
    COMPLETENESS_MAP_GROUP_MODES,
    DEFAULT_COMPLETENESS_MAP_GROUPS,
    GroupedBrightSubsampleCut,
    SPECTROGRAPH_GROUP_RULE,
    apply_bright_subsample_cut,
    assign_completeness_groups,
    build_grouped_completeness_params,
    completeness_group_prerequisite_problem,
    derive_bright_subsample_cut,
    normalize_completeness_map_groups,
    summarize_bright_subsample_cut,
    wrap_completeness_params,
)
from qvc.hubble.hubble_completeness_refactored import (
    COMPLETENESS_SMOOTH_SIGMA_MAG_ENV,
    COMPLETENESS_SMOOTH_SIGMA_Z_ENV,
    DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG,
    DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z,
    COMPLETENESS_FHOST_COL,
    COMPLETENESS_GROUP_COL,
    COMPLETENESS_MAG_COL,
    COMPLETENESS_MAG_ERR_COL,
    VALID_COMPLETENESS_MAGNITUDES,
    get_completeness_function_2d,
    get_completeness_function_3d_fhost,
    get_completeness_function_4d_fhost_alpha,
    make_dm_function,
    normalize_completeness_magnitude,
    prepare_completeness_magnitude_columns,
    trace_completeness_step,
)
from qvc.hubble.completeness_mock_catalog import (
    COMPLETENESS_LF_MODELS,
    COSMO as COMPLETENESS_MOCK_COSMO,
    DEFAULT_M2500_SUPPORT,
    SHEN_DEFAULT_LF_MODE,
    build_completeness_lf,
    build_shen_lf,
    mock_lf_grid_per_zbin,
    mock_m_per_zbin,
    normalize_shen_lf_mode,
    save_mock_catalog,
    shen_lf_expected_completeness_magnitude,
)

VALID_COMPLETENESS_MODES = ("2d", "3d_fhost", "4d_fhost_alpha")
SPEED_CHOICES = ("fastest", "quicker", "quick", "medium", "standard", "production")
SIGMA_CLIP_SECOND_PASS_MODES = ("warm", "fresh")
SHEN_LF_MODE_ENV = "QVC_HUBBLE_SHEN_LF_MODE"
AGN_PIVOT_CHECKPOINT_KEYS = (
    "agn_pivot_observable_names",
    "agn_pivot_values",
    "agn_pivot_z_range",
    "agn_pivot_reference_object_ids",
    "agn_pivot_rule",
)


# Latent-lf hyperparameter samples of the most recent run_mcmc_pipeline call
# (sampled or resumed).  run_mcmc_pipeline returns the standard parameter
# columns only; run_single reads the hyperparameters from here to build the
# EIV Hubble-diagram products.
_LAST_EIV_POSTERIOR = {}


def validate_completeness_mode(completeness_mode):
    if completeness_mode not in VALID_COMPLETENESS_MODES:
        raise ValueError(
            f"Invalid completeness_mode={completeness_mode!r}. "
            f"Expected one of {VALID_COMPLETENESS_MODES}."
        )


def normalize_speed(speed):
    normalized = str(speed).strip().lower()
    if normalized in SPEED_CHOICES:
        return normalized
    else:
        raise ValueError(
            f"Invalid speed={speed!r}. Expected one of {SPEED_CHOICES}. "
            "Ordered fastest to slowest: fastest, quicker, quick, medium, standard, production."
        )


def normalize_sigma_clip_second_pass_mode(mode):
    normalized = str(mode).strip().lower()
    if normalized in SIGMA_CLIP_SECOND_PASS_MODES:
        return normalized
    raise ValueError(
        f"Invalid sigma_clip_second_pass_mode={mode!r}. "
        f"Expected one of {SIGMA_CLIP_SECOND_PASS_MODES}."
    )


def _fit_mode_label(only_sna=False, only_agn=False):
    if only_sna and only_agn:
        raise ValueError("only_sna and only_agn cannot both be True.")
    if only_sna:
        return "sna"
    if only_agn:
        return "agn"
    return "joint"


def _cosmo_from_params(cosmo_model, params, zp):
    if cosmo_model == "FlatwCDM":
        return FlatwCDM(H0=params["H0"], Om0=params["Om0"], w0=params["w0"])
    if cosmo_model == "Flatw0waCDM":
        return Flatw0waCDM(
            H0=params["H0"],
            Om0=params["Om0"],
            w0=params["w0"],
            wa=params["wa"],
        )
    if cosmo_model == "FlatLambdaCDM":
        return FlatLambdaCDM(H0=params["H0"], Om0=params["Om0"])
    if cosmo_model == "FlatwpwaCDM":
        return FlatwpwaCDM(
            H0=params["H0"],
            Om0=params["Om0"],
            wp=params["wp"],
            wa=params["wa"],
            zp=zp,
        )
    raise ValueError(f"Invalid cosmology model: {cosmo_model!r}")


def _compute_alpha_ox_from_posterior_median(
    df_agn,
    flat_samples,
    model_labels,
    *,
    cosmo_model,
    z_pivot,
):
    if df_agn.attrs.get("csc_catalog_available") is False:
        return df_agn.copy()
    median_params = dict(zip(model_labels, np.median(flat_samples, axis=0)))
    cosmology = _cosmo_from_params(cosmo_model, median_params, z_pivot)
    print(
        "Computing alpha-OX with posterior-median "
        f"{cosmo_model} parameters: {median_params}"
    )
    return compute_alpha_ox(df_agn, cosmology=cosmology)


def _resolve_table_debias_values_for_frame(df_agn, *, dmi_values):
    """Validate direct per-object corrections used in the AGN results table."""
    dmi = np.asarray(dmi_values, dtype=float)
    if dmi.shape != (len(df_agn),):
        raise ValueError(f"dmi_values has shape {dmi.shape}, but expected {(len(df_agn),)}.")
    return dmi


def _compute_debiased_agn_table_mu(
    flat_samples,
    model_labels,
    df_agn,
    cosmo_model,
    *,
    z_pivot_agn,
    agn_pivot_context,
    dmi_values,
    only_agn=False,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term=False,
):
    """Compute debiased AGN distance-modulus table values without making plots."""
    samples = np.asarray(flat_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(model_labels):
        raise ValueError(
            f"Expected flat_samples shape (n, {len(model_labels)}), got {samples.shape}."
        )
    if len(df_agn) == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    option_flags = resolve_model_option_flags(
        cosmo_model,
        samples.shape[1],
        only_agn=only_agn,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    param_indices = {label: idx for idx, label in enumerate(model_labels)}
    m_obs = df_agn["apparent_mag_2500"].to_numpy(dtype=float)
    agn_obs_arr, agn_err_arr, agn_pivot_arr = agn_model_pack_obs(
        df_agn,
        use_alpha_lambda_term=option_flags["use_alpha_lambda_term"],
        use_eta_sigma_term=option_flags["use_eta_sigma_term"],
        use_redshift_mean_term=option_flags["use_redshift_mean_term"],
        use_f_agn_psf_2500_sigmoid_term=option_flags["use_f_agn_psf_2500_sigmoid_term"],
        use_f_agn_psf_2500_flux_fraction_term=option_flags["use_f_agn_psf_2500_flux_fraction_term"],
        pivot_context=agn_pivot_context,
    )

    mu_samples = []
    for sample in samples:
        sample_params = {label: sample[param_indices[label]] for label in model_labels}
        agn_params_arr = agn_model_pack_params(
            sample_params,
            use_alpha_lambda_term=option_flags["use_alpha_lambda_term"],
            use_eta_sigma_term=option_flags["use_eta_sigma_term"],
            use_redshift_mean_term=option_flags["use_redshift_mean_term"],
            use_f_agn_psf_2500_sigmoid_term=option_flags["use_f_agn_psf_2500_sigmoid_term"],
        use_f_agn_psf_2500_flux_fraction_term=option_flags["use_f_agn_psf_2500_flux_fraction_term"],
        )
        predicted_M2500 = M_model_agn(
            agn_params_arr,
            agn_obs_arr,
            agn_pivot_arr,
            use_alpha_lambda_term=option_flags["use_alpha_lambda_term"],
            use_eta_sigma_term=option_flags["use_eta_sigma_term"],
            use_redshift_mean_term=option_flags["use_redshift_mean_term"],
            use_f_agn_psf_2500_sigmoid_term=option_flags["use_f_agn_psf_2500_sigmoid_term"],
        use_f_agn_psf_2500_flux_fraction_term=option_flags["use_f_agn_psf_2500_flux_fraction_term"],
        )
        mu_samples.append(m_obs - predicted_M2500)

    debias_values = _resolve_table_debias_values_for_frame(
        df_agn,
        dmi_values=dmi_values,
    )
    mu_samples = np.asarray(mu_samples, dtype=float) - debias_values
    mu_median = np.percentile(mu_samples, 50, axis=0)

    median_params = {
        label: float(np.nanmedian(samples[:, idx]))
        for idx, label in enumerate(model_labels)
    }
    agn_params_arr = agn_model_pack_params(
        median_params,
        use_alpha_lambda_term=option_flags["use_alpha_lambda_term"],
        use_eta_sigma_term=option_flags["use_eta_sigma_term"],
        use_redshift_mean_term=option_flags["use_redshift_mean_term"],
        use_f_agn_psf_2500_sigmoid_term=option_flags["use_f_agn_psf_2500_sigmoid_term"],
        use_f_agn_psf_2500_flux_fraction_term=option_flags["use_f_agn_psf_2500_flux_fraction_term"],
    )
    predicted_M2500_err = M_model_agn_err(
        agn_params_arr,
        agn_obs_arr,
        agn_err_arr,
        agn_pivot_arr,
        use_alpha_lambda_term=option_flags["use_alpha_lambda_term"],
        use_eta_sigma_term=option_flags["use_eta_sigma_term"],
        use_redshift_mean_term=option_flags["use_redshift_mean_term"],
        use_f_agn_psf_2500_sigmoid_term=option_flags["use_f_agn_psf_2500_sigmoid_term"],
        use_f_agn_psf_2500_flux_fraction_term=option_flags["use_f_agn_psf_2500_flux_fraction_term"],
    )
    cosmo = _cosmo_from_params(cosmo_model, median_params, z_pivot_agn)
    z = df_agn["z"].to_numpy(dtype=float)
    m_err = df_agn["apparent_mag_2500_err"].to_numpy(dtype=float)
    z_err = df_agn["z_err"].to_numpy(dtype=float)
    log_f_eff = evaluate_log_f(
        median_params,
        z,
        z_pivot=z_pivot_agn,
        use_redshift_log_f_term=option_flags["use_redshift_log_f_term"],
    )
    mu_err = np.sqrt(
        m_err**2
        + predicted_M2500_err**2
        + sigma_mu_from_z_err(z, z_err, cosmo, median_params.get("gamma_mean_z", 0.0) if use_redshift_mean_term else 0.0)**2
        + sigma_lens_from_dc(z, cosmo)**2
        + np.exp(log_f_eff) ** 2
    )
    return mu_median, mu_err


def _agn_likelihood_param_labels(
    model_labels,
    cosmo_model,
    *,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term=False,
):
    allowed_labels = {
        "M0_agn",
        "alpha_agn",
        "beta_agn",
        "log_f",
        "H0",
        "Om0",
    }
    if cosmo_model == "FlatwCDM":
        allowed_labels.add("w0")
    elif cosmo_model == "Flatw0waCDM":
        allowed_labels.update({"w0", "wa"})
    elif cosmo_model == "FlatwpwaCDM":
        allowed_labels.update({"wp", "wa"})
    elif cosmo_model != "FlatLambdaCDM":
        raise ValueError(f"Invalid cosmology model: {cosmo_model!r}")

    req_params, _, _ = get_agn_model_spec(
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    allowed_labels.update(req_params)
    if use_redshift_log_f_term:
        allowed_labels.add(AGN_LOGF_Z_PARAM)

    return [label for label in model_labels if label in allowed_labels]


def compute_agn_likelihood_space_reduced_chi2(
    flat_samples,
    model_labels,
    df_agn_fit_selection,
    cosmo_model,
    *,
    z_pivot_agn,
    agn_pivot_context,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term=False,
):
    """Compute AGN chi2 with the same residual and variance as the AGN likelihood."""
    agn_likelihood_labels = _agn_likelihood_param_labels(
        model_labels,
        cosmo_model,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    n_agn_params = len(agn_likelihood_labels)
    if df_agn_fit_selection is None or len(df_agn_fit_selection) == 0:
        return np.nan, {"chi2": np.nan, "dof": 0, "N_eff": 0, "n_params": n_agn_params}

    samples = np.asarray(flat_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(model_labels):
        raise ValueError(
            f"Expected flat_samples shape (n, {len(model_labels)}), got {samples.shape}."
        )

    median_params = {
        label: float(np.nanmedian(samples[:, idx]))
        for idx, label in enumerate(model_labels)
    }
    cosmo = _cosmo_from_params(cosmo_model, median_params, z_pivot_agn)

    agn_params_arr = agn_model_pack_params(
        median_params,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    agn_obs_arr, agn_err_arr, agn_pivot_arr = agn_model_pack_obs(
        df_agn_fit_selection,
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
    M_pred_err, _ = M_model_agn_err(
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
    )

    z = df_agn_fit_selection["z"].to_numpy(dtype=float)
    z_err = df_agn_fit_selection["z_err"].to_numpy(dtype=float)
    m_obs = df_agn_fit_selection["apparent_mag_2500"].to_numpy(dtype=float)
    m_err = df_agn_fit_selection["apparent_mag_2500_err"].to_numpy(dtype=float)

    log_f_eff = evaluate_log_f(
        median_params,
        z,
        z_pivot=z_pivot_agn,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    mu_pred = m_obs - M_pred
    mu_cosmo = cosmo.distmod(z).value
    mu_err = np.sqrt(
        m_err**2
        + M_pred_err**2
        + sigma_mu_from_z_err(z, z_err, cosmo, median_params.get("gamma_mean_z", 0.0) if use_redshift_mean_term else 0.0)**2
        + sigma_lens_from_dc(z, cosmo)**2
        + np.exp(log_f_eff)**2
    )

    return reduced_chi_squared(
        mu_pred - mu_cosmo,
        mu_err,
        n_params=n_agn_params,
    )


def get_dynesty_speed_settings(speed, ndim, *, warm_start=False):
    speed = normalize_speed(speed)
    if speed == "fastest":
        settings = dict(dlogz_init=10, n_effective=50, nlive_init=20, nlive_batch=5)
    elif speed == "quicker":
        settings = dict(dlogz_init=0.01, n_effective=500, nlive_init=50, nlive_batch=25)
    elif speed == "quick":
        settings = dict(dlogz_init=0.01, n_effective=5000, nlive_init=100, nlive_batch=50)
    elif speed == "medium":
        settings = dict(dlogz_init=0.01, n_effective=7500, nlive_init=175, nlive_batch=75)
    elif speed == "standard":
        settings = dict(dlogz_init=0.01, n_effective=10000, nlive_init=250, nlive_batch=100)
    elif speed == "production":
        settings = dict(
            dlogz_init=0.01,
            n_effective=10000,
            nlive_init=max(1000, 50 * ndim),
            nlive_batch=max(500, 25 * ndim),
        )
    else:
        raise ValueError(f"Invalid speed={speed!r}. Expected one of {SPEED_CHOICES}.")

    if not warm_start:
        return settings

    return {
        "dlogz_init": settings["dlogz_init"],
        "n_effective": max(25, int(np.ceil(0.10 * settings["n_effective"]))),
        "nlive_init": max(2 * ndim + 1, int(np.ceil(0.10 * settings["nlive_init"]))),
        "nlive_batch": max(5, int(np.ceil(0.10 * settings["nlive_batch"]))),
    }


def subsample_dataframe_at_most(df, n, *, random_state=42, label="rows"):
    """Return at most ``n`` rows without crashing when ``n`` exceeds the population."""

    if n is None:
        return df, None

    n = int(n)
    if n < 0:
        raise ValueError(f"Requested sample size must be non-negative, got {n}.")

    available = len(df)
    if n >= available:
        if n > available:
            print(
                f"Requested N={n} but only {available} {label} are available after cuts; "
                f"using all {available}."
            )
        return df, available

    return df.sample(n=n, random_state=random_state), n


def prior_transform_dynesty(unit_cube, priors, model_labels):
    return [priors[key][0] + (priors[key][1] - priors[key][0]) * x
            for x, key in zip(unit_cube, model_labels)]


def inverse_prior_transform_dynesty(samples, priors, model_labels, *, eps=1e-9):
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(model_labels):
        raise ValueError(
            f"Expected samples with shape (n, {len(model_labels)}), got {samples.shape}."
        )
    unit = np.empty_like(samples, dtype=float)
    for j, key in enumerate(model_labels):
        lo, hi = priors[key]
        width = float(hi) - float(lo)
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError(f"Prior for {key!r} must have finite positive width, got {(lo, hi)}.")
        unit[:, j] = (samples[:, j] - float(lo)) / width
    return np.clip(unit, eps, 1.0 - eps)


def build_warm_start_live_points(
    flat_samples,
    *,
    priors,
    model_labels,
    nlive,
    loglike_func,
    logl_kwargs,
    rng_seed=12345,
    jitter_scale=1e-3,
    eps=1e-9,
):
    flat_samples = np.asarray(flat_samples, dtype=float)
    if flat_samples.ndim != 2 or flat_samples.shape[1] != len(model_labels):
        raise ValueError(
            f"Warm-start flat_samples must have shape (n, {len(model_labels)}), got {flat_samples.shape}."
        )
    finite = np.all(np.isfinite(flat_samples), axis=1)
    flat_samples = flat_samples[finite]
    if flat_samples.size == 0:
        raise ValueError("Cannot build warm-start live points from an empty/non-finite pass-1 posterior.")

    rng = np.random.default_rng(rng_seed)
    replace = len(flat_samples) < int(nlive)
    selected = flat_samples[
        rng.choice(len(flat_samples), size=int(nlive), replace=replace)
    ]
    live_u = inverse_prior_transform_dynesty(selected, priors, model_labels, eps=eps)
    if jitter_scale and jitter_scale > 0.0:
        live_u = np.clip(
            live_u + rng.normal(0.0, float(jitter_scale), size=live_u.shape),
            eps,
            1.0 - eps,
        )
    live_v = np.asarray(
        [prior_transform_dynesty(row, priors, model_labels) for row in live_u],
        dtype=float,
    )

    live_logl = []
    live_blobs = []
    for theta in live_v:
        value = loglike_func(theta, **logl_kwargs)
        if isinstance(value, tuple):
            logl, blob = value
        else:
            logl, blob = value, None
        live_logl.append(float(logl))
        if blob is not None:
            live_blobs.append(np.asarray(blob))  # keeps the float32 of the stored compact blob

    live_logl = np.asarray(live_logl, dtype=float)
    if len(live_blobs) == len(live_logl):
        return [live_u, live_v, live_logl, np.asarray(live_blobs)]
    return [live_u, live_v, live_logl]


def model_output_name(cosmo_model, *, only_sna=False, only_agn=False):
    """Common name for a cosmology and data combination's output artifacts."""
    return f"{cosmo_model}_{_fit_mode_label(only_sna, only_agn)}"


def model_plot_path(prefix, cosmo_model, *, only_sna=False, only_agn=False):
    """Plot destinations depend only on the campaign, cosmology, and fit mode.

    Posterior filenames use the same cosmology/mode name. Use distinct
    campaign prefixes when retaining outputs from different configurations.
    """
    name = model_output_name(cosmo_model, only_sna=only_sna, only_agn=only_agn)
    return f"plots/hubble/{prefix}/{name}"


def make_run_tag(
    cosmo_model,
    only_sna,
    speed,
    N,
    z_range,
    only_agn=False,
    completeness=True,
    completeness_mode="2d",
    completeness_magnitude="dereddened",
    completeness_magnitude_support_mode="hard-cut",
    disable_ceph_dist_calibration=False,
    use_planck_h0_prior=False,
    use_planck_om_prior=False,
    prior_profile=DEFAULT_PRIOR_PROFILE,
    fixed_h0=None,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term=False,
    selection_attenuation_mode="fixed-offset",
    light_curve_uncertainty_mode="covariance",
    pivot_rule=AGN_PIVOT_RULE,
    bright_subsample_cut=None,
):
    speed = normalize_speed(speed)
    prior_profile = normalize_prior_profile(prior_profile)
    zmin, zmax = z_range
    n_tag = "all" if N is None else f"N{N}"
    z_tag = f"z{zmin:.2f}_{zmax:.2f}".replace(".", "p")
    completeness_magnitude = normalize_completeness_magnitude(
        completeness_magnitude
    )
    completeness_magnitude_support_mode = (
        normalize_completeness_magnitude_support_mode(
            completeness_magnitude_support_mode
        )
    )
    completeness_tag = (
        f"_{completeness_mode}_compmag-{completeness_magnitude}"
        if completeness
        else "_disable_completeness"
    )
    completeness_support_tag = (
        "_compsupport-hardcut"
        if completeness and completeness_magnitude_support_mode == "hard-cut"
        else ""
    )
    ceph_tag = "_nocephdist_planckh0" if disable_ceph_dist_calibration else ""
    planck_h0_tag = "_planckh0" if use_planck_h0_prior and not disable_ceph_dist_calibration else ""
    fixed_h0_tag = "" if fixed_h0 is None else f"_fixedh0-{float(fixed_h0):g}"
    planck_om_tag = "_planckom" if use_planck_om_prior else ""
    prior_profile_tag = (
        "" if prior_profile == WA_OFFCENTER_PRIOR_PROFILE
        else f"_prior-{prior_profile}"
    )
    alpha_tag = "_alphaLam" if use_alpha_lambda_term else ""
    eta_sigma_tag = "_etaSigma" if use_eta_sigma_term else ""
    mean_z_tag = "_meanz" if use_redshift_mean_term else ""
    fagn_sigmoid_tag = (
        "_fagnPsf2500Sigmoid" if use_f_agn_psf_2500_sigmoid_term else ""
    )
    fagn_flux_fraction_tag = (
        "_fagnPsf2500FluxFraction"
        if use_f_agn_psf_2500_flux_fraction_term
        else ""
    )
    logf_tag = "_logfz" if use_redshift_log_f_term else ""
    attenuation_tag = (
        "_attsel-jointpost"
        if normalize_selection_attenuation_mode(selection_attenuation_mode)
        == "joint-posterior"
        else ""
    )
    light_curve_uncertainty_tag = (
        "_lcpost128"
        if normalize_light_curve_uncertainty_mode(
            light_curve_uncertainty_mode
        )
        == "posterior-draws"
        else ""
    )
    if pivot_rule not in (AGN_PIVOT_RULE, AGN_UNROUNDED_PIVOT_RULE, AGN_FIXED_PIVOT_RULE):
        raise ValueError(f"Unsupported AGN pivot rule {pivot_rule!r}.")
    pivot_tag = (
        "_pivots-fixed" if pivot_rule == AGN_FIXED_PIVOT_RULE else
        "_pivots-median" if pivot_rule == AGN_UNROUNDED_PIVOT_RULE else ""
    )
    return (
        f"{cosmo_model}_{_fit_mode_label(only_sna, only_agn)}_{speed}_{n_tag}_{z_tag}"
        f"{completeness_tag}{completeness_support_tag}{attenuation_tag}{light_curve_uncertainty_tag}"
        f"{ceph_tag}{planck_h0_tag}{fixed_h0_tag}{planck_om_tag}{prior_profile_tag}{alpha_tag}{eta_sigma_tag}{mean_z_tag}"
        f"{fagn_sigmoid_tag}{fagn_flux_fraction_tag}{logf_tag}{pivot_tag}"
        + ("" if bright_subsample_cut is None or only_sna else bright_subsample_cut.run_tag())
        + (completeness_map_variant_tag() if completeness and not only_sna else "")
    )


def completeness_map_variant_tag():
    """Run-tag fragment for nondefault completeness-map construction settings.

    The smoothing widths are read from the same
    environment variables the map builder uses, so the tag always reflects
    the map that was actually built.
    """
    tag = ""
    sigma_mag = float(os.environ.get(COMPLETENESS_SMOOTH_SIGMA_MAG_ENV, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG))
    sigma_z = float(os.environ.get(COMPLETENESS_SMOOTH_SIGMA_Z_ENV, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z))
    if not (
        np.isclose(sigma_mag, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG)
        and np.isclose(sigma_z, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z)
    ):
        tag += f"_compsm{sigma_mag:g}x{sigma_z:g}".replace(".", "p")
    if (COMPLETENESS_N_MAG_BINS, COMPLETENESS_N_Z_BINS) != (110, 45):
        tag += f"_compgrid{COMPLETENESS_N_MAG_BINS}x{COMPLETENESS_N_Z_BINS}"
    return tag


def _validate_checkpoint_bright_subsample(results, checkpoint_file, bright_subsample_cut=None):
    """Require the stored bright-subsample definition to match the run."""
    expected = "" if bright_subsample_cut is None else bright_subsample_cut.to_json()
    stored = _checkpoint_scalar_string(
        results.get(BRIGHT_SUBSAMPLE_JSON_ATTR, ""),
        field_name=BRIGHT_SUBSAMPLE_JSON_ATTR,
        checkpoint_file=checkpoint_file,
    )
    if stored != expected:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' bright-subsample definition does not "
            "match the current run."
        )


def canonical_prior_bounds_json(priors):
    """Serialize resolved top-hat bounds for checkpoint provenance."""

    return json.dumps(
        {
            str(name): [float(bounds[0]), float(bounds[1])]
            for name, bounds in priors.items()
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def validate_selection_attenuation_configuration(
    df_agn, *, selection_attenuation_mode, completeness,
    completeness_magnitude, only_sna=False,
):
    mode = normalize_selection_attenuation_mode(selection_attenuation_mode)
    if mode == "fixed-offset":
        return mode
    if not completeness or only_sna:
        raise ValueError("joint-posterior attenuation selection requires active AGN completeness.")
    if completeness_magnitude != "attenuated":
        raise ValueError("joint-posterior attenuation selection requires --completeness_magnitude attenuated.")
    _joint_attenuation_draw_arrays(df_agn, df_agn["apparent_mag_2500"])
    return mode


def validate_light_curve_uncertainty_configuration(
    df_agn,
    *,
    light_curve_uncertainty_mode,
    selection_attenuation_mode,
    only_sna=False,
    df_calibrators=None,
):
    mode = normalize_light_curve_uncertainty_mode(
        light_curve_uncertainty_mode
    )
    if mode == "covariance" or only_sna:
        return mode
    if normalize_selection_attenuation_mode(selection_attenuation_mode) != "fixed-offset":
        raise NotImplementedError(
            "--light-curve-uncertainty-mode posterior-draws currently requires "
            "--selection-attenuation-mode fixed-offset."
        )
    if df_calibrators is not None:
        raise NotImplementedError(
            "--light-curve-uncertainty-mode posterior-draws is not yet "
            "supported with --agn_calibrators."
        )
    _light_curve_posterior_draw_arrays(df_agn)
    return mode


def _agn_pivot_checkpoint_payload(agn_pivot_context):
    if not isinstance(agn_pivot_context, AgnPivotContext):
        raise TypeError(
            "agn_pivot_context must be an AgnPivotContext; "
            f"got {type(agn_pivot_context).__name__}."
        )
    return {
        "agn_pivot_observable_names": agn_pivot_context.observable_names,
        "agn_pivot_values": agn_pivot_context.values,
        "agn_pivot_z_range": agn_pivot_context.z_range,
        "agn_pivot_reference_object_ids": agn_pivot_context.reference_object_ids,
        "agn_pivot_rule": agn_pivot_context.rule,
    }


def _checkpoint_string_tuple(value, *, field_name, checkpoint_file):
    arr = np.asarray(value)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' field {field_name!r} must be 1D, "
            f"got shape {arr.shape}."
        )
    return tuple(
        item.decode("utf-8")
        if isinstance(item, (bytes, np.bytes_))
        else str(item)
        for item in arr.tolist()
    )


def _checkpoint_scalar_string(value, *, field_name, checkpoint_file):
    values = _checkpoint_string_tuple(
        value, field_name=field_name, checkpoint_file=checkpoint_file
    )
    if len(values) != 1:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' field {field_name!r} must be scalar."
        )
    return values[0]


def _validate_checkpoint_prior_metadata(
    results,
    checkpoint_file,
    *,
    expected_prior_profile=DEFAULT_PRIOR_PROFILE,
    expected_prior_bounds_json=None,
    expected_early_de_guard=False,
):
    """Reject resume files produced with incompatible effective priors."""

    expected_prior_profile = normalize_prior_profile(expected_prior_profile)
    has_profile = "prior_profile" in results
    has_bounds = "prior_bounds_json" in results
    if not has_profile and not has_bounds:
        if expected_prior_profile != WA_OFFCENTER_PRIOR_PROFILE:
            raise RuntimeError(
                f"Checkpoint '{checkpoint_file}' predates prior-profile metadata "
                f"and cannot be resumed with {expected_prior_profile!r}."
            )
    elif not has_profile or not has_bounds:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' has incomplete prior-profile metadata."
        )
    else:
        stored_profile = _checkpoint_scalar_string(
            results["prior_profile"],
            field_name="prior_profile",
            checkpoint_file=checkpoint_file,
        )
        # ``default`` was the original name of the asymmetric-wa profile.
        # Accept it only as saved metadata so existing compatible checkpoints
        # remain resumable; new CLI/API inputs use ``wa_offcenter``.
        if stored_profile == "default":
            stored_profile = WA_OFFCENTER_PRIOR_PROFILE
        else:
            stored_profile = normalize_prior_profile(stored_profile)
        if stored_profile != expected_prior_profile:
            raise RuntimeError(
                f"Checkpoint '{checkpoint_file}' uses prior profile "
                f"{stored_profile!r}; expected {expected_prior_profile!r}."
            )
        stored_bounds = _checkpoint_scalar_string(
            results["prior_bounds_json"],
            field_name="prior_bounds_json",
            checkpoint_file=checkpoint_file,
        )
        if (
            expected_prior_bounds_json is not None
            and stored_bounds != str(expected_prior_bounds_json)
        ):
            raise RuntimeError(
                f"Checkpoint '{checkpoint_file}' uses incompatible resolved prior bounds."
            )

    stored_early_de_guard = bool(
        np.asarray(results.get("early_de_guard", False)).reshape(()).item()
    )
    if stored_early_de_guard != bool(expected_early_de_guard):
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' uses early_de_guard="
            f"{stored_early_de_guard}; expected {bool(expected_early_de_guard)}."
        )


def _checkpoint_reference_object_id_tuple(
    value,
    *,
    field_name,
    checkpoint_file,
):
    arr = np.asarray(value, dtype=object)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' field {field_name!r} must be 1D, "
            f"got shape {arr.shape}."
        )
    return tuple(
        item.decode("utf-8")
        if isinstance(item, (bytes, np.bytes_))
        else item
        for item in arr.tolist()
    )


def _load_agn_pivot_context_from_checkpoint(
    results,
    *,
    checkpoint_file,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
):
    missing = sorted(set(AGN_PIVOT_CHECKPOINT_KEYS) - set(results))
    if missing:
        raise RuntimeError(
            f"AGN checkpoint '{checkpoint_file}' is missing required immutable "
            f"pivot metadata: {missing}. No legacy fallback is supported; start "
            "a fresh fit with the current code."
        )

    try:
        observable_names = _checkpoint_string_tuple(
            results["agn_pivot_observable_names"],
            field_name="agn_pivot_observable_names",
            checkpoint_file=checkpoint_file,
        )
        reference_object_ids = _checkpoint_reference_object_id_tuple(
            results["agn_pivot_reference_object_ids"],
            field_name="agn_pivot_reference_object_ids",
            checkpoint_file=checkpoint_file,
        )
        values = tuple(
            float(value)
            for value in np.asarray(results["agn_pivot_values"], dtype=float).tolist()
        )
        stored_z_range = tuple(
            float(value)
            for value in np.asarray(results["agn_pivot_z_range"], dtype=float).tolist()
        )
        rule_value = np.asarray(results["agn_pivot_rule"])
        if rule_value.ndim == 0:
            rule = rule_value.item()
        elif rule_value.size == 1:
            rule = rule_value.reshape(()).item()
        else:
            raise ValueError(
                "agn_pivot_rule must contain exactly one string value."
            )
        if isinstance(rule, bytes):
            rule = rule.decode("utf-8")
        context = AgnPivotContext(
            observable_names=observable_names,
            values=values,
            z_range=stored_z_range,
            reference_object_ids=reference_object_ids,
            rule=str(rule),
        )
        context.as_array(
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"AGN checkpoint '{checkpoint_file}' contains invalid or incompatible "
            "pivot metadata."
        ) from exc
    return context


def _validate_agn_pivot_checkpoint_reference_provenance(
    agn_pivot_context,
    results,
    *,
    checkpoint_file,
):
    """Verify pivot reference IDs against immutable checkpoint sample provenance."""

    if not isinstance(agn_pivot_context, AgnPivotContext):
        raise TypeError(
            "agn_pivot_context must be an AgnPivotContext; "
            f"got {type(agn_pivot_context).__name__}."
        )

    stage = _checkpoint_stage_from_results(results)
    provenance_field = (
        "object_id_initial_fit_selection"
        if stage in {"pass1", "pass2"}
        else "object_id_fit_selection"
    )
    if provenance_field not in results:
        raise RuntimeError(
            f"AGN checkpoint '{checkpoint_file}' is missing required immutable "
            f"pivot-reference provenance field {provenance_field!r} for "
            f"sigma_clip_pass_stage={stage!r}. No legacy fallback is supported."
        )

    provenance_ids = tuple(
        _normalize_object_id_array(
            results[provenance_field],
            field_name=provenance_field,
            checkpoint_file=checkpoint_file,
        ).tolist()
    )
    if provenance_ids != agn_pivot_context.reference_object_ids:
        raise RuntimeError(
            f"AGN checkpoint '{checkpoint_file}' has incompatible pivot reference "
            f"object IDs: agn_pivot_reference_object_ids does not exactly match "
            f"{provenance_field!r}, including order and multiplicity."
        )
    return agn_pivot_context


def _validate_agn_pivot_context_for_reference(
    agn_pivot_context,
    df_agn_reference,
    *,
    z_range,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    require_reference_ids=True,
):
    if not isinstance(agn_pivot_context, AgnPivotContext):
        raise TypeError(
            "agn_pivot_context must be an AgnPivotContext; "
            f"got {type(agn_pivot_context).__name__}."
        )
    requested_z_range = tuple(float(value) for value in z_range)
    if agn_pivot_context.z_range != requested_z_range:
        raise ValueError(
            "AGN pivot redshift range does not match the requested fit range: "
            f"stored={agn_pivot_context.z_range!r}, requested={requested_z_range!r}."
        )
    agn_pivot_context.as_array(
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    if require_reference_ids:
        expected_ids = tuple(df_agn_reference["object_id"].astype(str).tolist())
        if agn_pivot_context.reference_object_ids != expected_ids:
            raise ValueError(
                "AGN pivot reference object IDs do not exactly match the initial "
                "fitted subset, including order and replacement-sampling multiplicity."
            )
    return agn_pivot_context


def validate_resume_checkpoint(
    results,
    checkpoint_file,
    ndim,
    n_agn,
    *,
    expected_selection_attenuation_mode="fixed-offset",
    expected_light_curve_uncertainty_mode="covariance",
    expected_cut_tier=None,
    expected_cut_configuration_json=None,
    expected_z_range_semantics=None,
    expected_use_f_agn_psf_2500_sigmoid_term=False,
    expected_use_f_agn_psf_2500_flux_fraction_term=False,
    expected_use_redshift_mean_term=False,
    expected_prior_profile=DEFAULT_PRIOR_PROFILE,
    expected_prior_bounds_json=None,
    expected_early_de_guard=False,
    bright_subsample_cut=None,
    only_sna=False,
):
    _validate_checkpoint_bright_subsample(results, checkpoint_file, bright_subsample_cut)
    if not only_sna:
        _validate_strict_padded_checkpoint_metadata(
            results, checkpoint_file, expected_cut_configuration_json
        )
    required_keys = {
        "flat_samples",
        "dmi_max_w",
        "dmi_posterior_sigma",
        "integrals_max_w",
        "logZ",
        "logZerr",
    }
    missing_keys = sorted(required_keys - set(results.keys()))
    if missing_keys:
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' is missing required dataset(s): {missing_keys}. "
            "This usually means the file is stale or was written by an older pipeline version. "
            "Delete it or pass resume=False to start a fresh run."
        )
    _validate_checkpoint_prior_metadata(
        results,
        checkpoint_file,
        expected_prior_profile=expected_prior_profile,
        expected_prior_bounds_json=expected_prior_bounds_json,
        expected_early_de_guard=expected_early_de_guard,
    )

    flat_samples = np.asarray(results["flat_samples"])
    if flat_samples.ndim != 2:
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' has flat_samples with shape {flat_samples.shape}, "
            "but a 2D array is required. The checkpoint is incompatible with the current pipeline."
        )
    if flat_samples.shape[1] != ndim:
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' was created for a different parameterization: "
            f"flat_samples has {flat_samples.shape[1]} columns, but the current model expects {ndim}. "
            "This usually happens when resuming with a different cosmology model or code version. "
            "Delete the checkpoint or use a fresh resume path."
        )
    if expected_cut_tier is not None:
        if "cut_tier" not in results or "cut_configuration_json" not in results:
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' predates tiered cut metadata. "
                "Start a fresh run."
            )
        stored_cut_tier = _checkpoint_scalar_string(
            results["cut_tier"], field_name="cut_tier", checkpoint_file=checkpoint_file
        )
        stored_cut_configuration = _checkpoint_scalar_string(
            results["cut_configuration_json"],
            field_name="cut_configuration_json",
            checkpoint_file=checkpoint_file,
        )
        if stored_cut_tier != str(expected_cut_tier) or stored_cut_configuration != str(expected_cut_configuration_json):
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' uses a different Hubble cut tier or threshold configuration."
            )
    if expected_z_range_semantics is not None:
        if "z_range_semantics" not in results:
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' predates fit-only "
                "--z_range semantics. Start a fresh run."
            )
        stored_semantics = _checkpoint_scalar_string(
            results["z_range_semantics"],
            field_name="z_range_semantics",
            checkpoint_file=checkpoint_file,
        )
        if stored_semantics != str(expected_z_range_semantics):
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' uses incompatible "
                f"--z_range semantics {stored_semantics!r}; expected "
                f"{expected_z_range_semantics!r}."
            )
    stored_attenuation_mode = _checkpoint_scalar_string(
        results.get("selection_attenuation_mode", "fixed-offset"),
        field_name="selection_attenuation_mode",
        checkpoint_file=checkpoint_file,
    )
    if stored_attenuation_mode != normalize_selection_attenuation_mode(
        expected_selection_attenuation_mode
    ):
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' selection attenuation mode "
            "does not match the current run."
        )
    stored_light_curve_uncertainty_mode = _checkpoint_scalar_string(
        results.get("light_curve_uncertainty_mode", "covariance"),
        field_name="light_curve_uncertainty_mode",
        checkpoint_file=checkpoint_file,
    )
    if stored_light_curve_uncertainty_mode != normalize_light_curve_uncertainty_mode(
        expected_light_curve_uncertainty_mode
    ):
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' light-curve uncertainty "
            "mode does not match the current run."
        )
    stored_sigmoid = bool(
        np.asarray(
            results.get("use_f_agn_psf_2500_sigmoid_term", False)
        ).reshape(()).item()
    )
    if stored_sigmoid != bool(expected_use_f_agn_psf_2500_sigmoid_term):
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' uses an incompatible "
            "f_AGN_psf_2500 sigmoid model option."
        )
    stored_mean_z = bool(np.asarray(results.get("use_redshift_mean_term", False)).reshape(()).item())
    if stored_mean_z != bool(expected_use_redshift_mean_term):
        raise RuntimeError(f"Resume checkpoint {checkpoint_file!r} uses an incompatible mean-redshift evolution option.")
    stored_flux_fraction = bool(
        np.asarray(
            results.get("use_f_agn_psf_2500_flux_fraction_term", False)
        ).reshape(()).item()
    )
    if stored_flux_fraction != bool(
        expected_use_f_agn_psf_2500_flux_fraction_term
    ):
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' uses an incompatible "
            "f_AGN_psf_2500 flux-fraction model option."
        )

    for key in ("dmi_max_w", "integrals_max_w"):
        value = np.asarray(results[key])
        if value.ndim == 0:
            continue
        if value.shape[0] != n_agn:
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' is incompatible with the current AGN selection: "
                f"{key} has length {value.shape[0]}, but the current run has {n_agn} AGN objects. "
                "This usually means the checkpoint was created with a different input sample or redshift cut. "
                "Delete the checkpoint or use a new output filename."
            )
    if "dmi_posterior_median" in results:
        value = np.asarray(results["dmi_posterior_median"])
        if value.ndim != 0 and value.shape[0] != n_agn:
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' is incompatible with the current AGN selection: "
                f"dmi_posterior_median has length {value.shape[0]}, but the current run has {n_agn} AGN objects. "
                "Delete the checkpoint or use a new output filename."
            )
    if "dmi_selection_sigma_posterior_median" in results:
        value = np.asarray(results["dmi_selection_sigma_posterior_median"])
        if value.ndim != 0 and value.shape[0] != n_agn:
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' is incompatible with the current AGN selection: "
                f"dmi_selection_sigma_posterior_median has length {value.shape[0]}, "
                f"but the current run has {n_agn} AGN objects. "
                "Delete the checkpoint or use a new output filename."
            )
    value = np.asarray(results["dmi_posterior_sigma"])
    if value.ndim != 0 and value.shape[0] != n_agn:
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' is incompatible with the current AGN selection: "
            f"dmi_posterior_sigma has length {value.shape[0]}, but the current run has {n_agn} AGN objects. "
            "Delete the checkpoint or use a new output filename."
        )


def _validate_resume_replot_checkpoint_params(
    results,
    checkpoint_file,
    ndim,
    *,
    expected_selection_attenuation_mode="fixed-offset",
    expected_light_curve_uncertainty_mode="covariance",
    expected_cut_tier=None,
    expected_cut_configuration_json=None,
    expected_z_range_semantics=None,
    expected_use_f_agn_psf_2500_sigmoid_term=False,
    expected_use_f_agn_psf_2500_flux_fraction_term=False,
    expected_use_redshift_mean_term=False,
    expected_prior_profile=DEFAULT_PRIOR_PROFILE,
    expected_prior_bounds_json=None,
    expected_early_de_guard=False,
    bright_subsample_cut=None,
):
    _validate_checkpoint_bright_subsample(results, checkpoint_file, bright_subsample_cut)
    _validate_strict_padded_checkpoint_metadata(
        results, checkpoint_file, expected_cut_configuration_json
    )
    if "flat_samples" not in results:
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' is missing required dataset 'flat_samples'."
        )
    flat_samples = np.asarray(results["flat_samples"])
    if flat_samples.ndim != 2:
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' has flat_samples with shape {flat_samples.shape}, "
            "but a 2D array is required."
        )
    if flat_samples.shape[1] != ndim:
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' was created for a different parameterization: "
            f"flat_samples has {flat_samples.shape[1]} columns, but the current model expects {ndim}."
        )
    _validate_checkpoint_prior_metadata(
        results,
        checkpoint_file,
        expected_prior_profile=expected_prior_profile,
        expected_prior_bounds_json=expected_prior_bounds_json,
        expected_early_de_guard=expected_early_de_guard,
    )
    if expected_cut_tier is not None:
        if "cut_tier" not in results or "cut_configuration_json" not in results:
            raise RuntimeError(
                f"Resume-replot checkpoint '{checkpoint_file}' predates tiered cut metadata."
            )
        stored_cut_tier = _checkpoint_scalar_string(
            results["cut_tier"], field_name="cut_tier", checkpoint_file=checkpoint_file
        )
        stored_config = _checkpoint_scalar_string(
            results["cut_configuration_json"],
            field_name="cut_configuration_json",
            checkpoint_file=checkpoint_file,
        )
        if stored_cut_tier != str(expected_cut_tier) or stored_config != str(expected_cut_configuration_json):
            raise RuntimeError(
                f"Resume-replot checkpoint '{checkpoint_file}' uses a different Hubble cut configuration."
            )
    if expected_z_range_semantics is not None:
        if "z_range_semantics" not in results:
            raise RuntimeError(
                f"Resume-replot checkpoint '{checkpoint_file}' predates "
                "fit-only --z_range semantics and cannot be reused."
            )
        stored_semantics = _checkpoint_scalar_string(
            results["z_range_semantics"],
            field_name="z_range_semantics",
            checkpoint_file=checkpoint_file,
        )
        if stored_semantics != str(expected_z_range_semantics):
            raise RuntimeError(
                f"Resume-replot checkpoint '{checkpoint_file}' uses "
                f"incompatible --z_range semantics {stored_semantics!r}."
            )
    stored_attenuation_mode = _checkpoint_scalar_string(
        results.get("selection_attenuation_mode", "fixed-offset"),
        field_name="selection_attenuation_mode",
        checkpoint_file=checkpoint_file,
    )
    if stored_attenuation_mode != normalize_selection_attenuation_mode(
        expected_selection_attenuation_mode
    ):
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' selection attenuation "
            "mode does not match the current run."
        )
    stored_light_curve_uncertainty_mode = _checkpoint_scalar_string(
        results.get("light_curve_uncertainty_mode", "covariance"),
        field_name="light_curve_uncertainty_mode",
        checkpoint_file=checkpoint_file,
    )
    if stored_light_curve_uncertainty_mode != normalize_light_curve_uncertainty_mode(
        expected_light_curve_uncertainty_mode
    ):
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' light-curve "
            "uncertainty mode does not match the current run."
        )
    stored_sigmoid = bool(
        np.asarray(
            results.get("use_f_agn_psf_2500_sigmoid_term", False)
        ).reshape(()).item()
    )
    if stored_sigmoid != bool(expected_use_f_agn_psf_2500_sigmoid_term):
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' uses an "
            "incompatible f_AGN_psf_2500 sigmoid model option."
        )
    stored_mean_z = bool(np.asarray(results.get("use_redshift_mean_term", False)).reshape(()).item())
    if stored_mean_z != bool(expected_use_redshift_mean_term):
        raise RuntimeError(f"Resume checkpoint {checkpoint_file!r} uses an incompatible mean-redshift evolution option.")
    stored_flux_fraction = bool(
        np.asarray(
            results.get("use_f_agn_psf_2500_flux_fraction_term", False)
        ).reshape(()).item()
    )
    if stored_flux_fraction != bool(
        expected_use_f_agn_psf_2500_flux_fraction_term
    ):
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' uses an "
            "incompatible f_AGN_psf_2500 flux-fraction model option."
        )


def _remap_resume_replot_checkpoint(
    results,
    checkpoint_file,
    df_agn_fit_selection,
    ndim,
    *,
    expected_selection_attenuation_mode="fixed-offset",
    expected_light_curve_uncertainty_mode="covariance",
    expected_cut_tier=None,
    expected_cut_configuration_json=None,
    expected_z_range_semantics=None,
    expected_use_f_agn_psf_2500_sigmoid_term=False,
    expected_use_f_agn_psf_2500_flux_fraction_term=False,
    expected_use_redshift_mean_term=False,
    expected_prior_profile=DEFAULT_PRIOR_PROFILE,
    expected_prior_bounds_json=None,
    expected_early_de_guard=False,
    bright_subsample_cut=None,
):
    """Return checkpoint payload remapped to the current cut AGN fit selection."""

    _validate_resume_replot_checkpoint_params(
        results,
        checkpoint_file,
        ndim,
        expected_selection_attenuation_mode=expected_selection_attenuation_mode,
        expected_light_curve_uncertainty_mode=(
            expected_light_curve_uncertainty_mode
        ),
        expected_cut_tier=expected_cut_tier,
        expected_cut_configuration_json=expected_cut_configuration_json,
        expected_z_range_semantics=expected_z_range_semantics,
        expected_use_f_agn_psf_2500_sigmoid_term=(
            expected_use_f_agn_psf_2500_sigmoid_term
        ),
        expected_use_f_agn_psf_2500_flux_fraction_term=(
            expected_use_f_agn_psf_2500_flux_fraction_term
        ),
        expected_use_redshift_mean_term=expected_use_redshift_mean_term,
        expected_prior_profile=expected_prior_profile,
        expected_prior_bounds_json=expected_prior_bounds_json,
        expected_early_de_guard=expected_early_de_guard,
        bright_subsample_cut=bright_subsample_cut,
    )
    if "object_id_fit_selection" not in results:
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' is missing required dataset "
            "'object_id_fit_selection'. Replotting with new cuts requires a checkpoint "
            "written by a version that stores fit object IDs."
        )

    saved_ids = _normalize_object_id_array(
        results["object_id_fit_selection"],
        field_name="object_id_fit_selection",
        checkpoint_file=checkpoint_file,
    )
    current_ids = df_agn_fit_selection["object_id"].astype(str).to_numpy()
    saved_index = {}
    duplicate_saved = set()
    for idx, object_id in enumerate(saved_ids):
        if object_id in saved_index:
            duplicate_saved.add(object_id)
        saved_index[object_id] = idx
    if duplicate_saved:
        preview = ", ".join(sorted(duplicate_saved)[:5])
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' has duplicate object_id_fit_selection "
            f"entries ({len(duplicate_saved)} duplicate IDs; examples: {preview})."
        )

    missing_ids = [object_id for object_id in current_ids if object_id not in saved_index]
    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        raise RuntimeError(
            f"Resume-replot checkpoint '{checkpoint_file}' does not contain all AGNs requested "
            f"by the current cuts. Missing {len(missing_ids)} / {len(current_ids)} current "
            f"object IDs; examples: {preview}. The posterior H5 lacks per-object debias "
            "arrays for these newly included AGNs. This mode can only remove or reorder "
            "AGNs that were present in the original checkpoint."
        )

    remap_idx = np.array([saved_index[object_id] for object_id in current_ids], dtype=int)
    out = dict(results)
    out["object_id_fit_selection"] = current_ids
    per_object_keys = (
        "dmi_max_w",
        "dmi_posterior_median",
        "dmi_posterior_sigma",
        "integrals_max_w",
        "dmi_selection_sigma_posterior_median",
    )
    required_per_object = {
        "dmi_max_w",
        "dmi_posterior_sigma",
        "integrals_max_w",
    }
    for key in per_object_keys:
        if key not in results:
            if key in required_per_object:
                raise RuntimeError(
                    f"Resume-replot checkpoint '{checkpoint_file}' is missing required dataset {key!r}."
                )
            continue
        value = np.asarray(results[key])
        if value.ndim == 0:
            out[key] = value
            continue
        if value.shape[0] != saved_ids.shape[0]:
            raise RuntimeError(
                f"Resume-replot checkpoint '{checkpoint_file}' has incompatible dataset {key!r}: "
                f"length {value.shape[0]}, but object_id_fit_selection has length {saved_ids.shape[0]}."
            )
        out[key] = value[remap_idx]
    if "dmi_posterior_median" not in out:
        out["dmi_posterior_median"] = out["dmi_max_w"]
    return out


def resolve_resume_checkpoint_path(resume, checkpoint_file):
    if not resume:
        return None

    if isinstance(resume, str):
        resume_stripped = resume.strip()
        resume_lower = resume_stripped.lower()
        if resume_lower in {"true", "1", "yes"}:
            resolved_checkpoint = checkpoint_file
        elif resume_lower in {"false", "0", "no"}:
            return None
        else:
            resolved_checkpoint = resume_stripped
    else:
        resolved_checkpoint = checkpoint_file

    if not os.path.exists(resolved_checkpoint):
        raise FileNotFoundError(
            f"Resume was requested, but checkpoint file '{resolved_checkpoint}' does not exist."
        )
    return resolved_checkpoint


def normalize_resume_by_model(resume, cosmo_models, *, option_name="--resume"):
    models = list(cosmo_models)
    if not models:
        return {}

    if resume is False or resume is None:
        return {model: False for model in models}

    if resume is True:
        return {model: True for model in models}

    if isinstance(resume, str):
        resume_stripped = resume.strip()
        resume_lower = resume_stripped.lower()
        if resume_lower in {"true", "1", "yes"}:
            return {model: True for model in models}
        if resume_lower in {"false", "0", "no"}:
            return {model: False for model in models}
        resume_paths = [resume_stripped]
    else:
        resume_values = list(resume)
        if len(resume_values) == 0:
            return {model: True for model in models}
        if len(resume_values) == 1:
            resume_stripped = str(resume_values[0]).strip()
            resume_lower = resume_stripped.lower()
            if resume_lower in {"true", "1", "yes"}:
                return {model: True for model in models}
            if resume_lower in {"false", "0", "no"}:
                return {model: False for model in models}
        resume_paths = [str(value).strip() for value in resume_values]

    if len(resume_paths) != len(models):
        raise ValueError(
            f"Explicit {option_name} checkpoint paths must match --cosmo_models one-for-one. "
            f"Got {len(resume_paths)} resume path(s) for {len(models)} model(s): {models}."
        )
    return dict(zip(models, resume_paths))


class ResumeIfExists:
    """A resume request that becomes a fresh fit when no checkpoint exists."""

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"ResumeIfExists({self.value!r})"


def normalize_resume_if_exists_by_model(resume_if_exists, cosmo_models):
    """Normalize optional resume candidates without weakening strict --resume."""

    normalized = normalize_resume_by_model(
        resume_if_exists,
        cosmo_models,
        option_name="--resume-if-exists",
    )
    return {
        model: ResumeIfExists(value)
        for model, value in normalized.items()
    }


def _normalize_resume_stage(resume_stage):
    stage = str(resume_stage).strip().lower()
    if stage not in {"both", "pass1", "pass2"}:
        raise ValueError(
            f"Invalid resume_stage={resume_stage!r}. Expected one of ('both', 'pass1', 'pass2')."
        )
    return stage


def _build_checkpoint_paths(prefix, cosmo_model, *, only_sna=False, only_agn=False):
    name = model_output_name(cosmo_model, only_sna=only_sna, only_agn=only_agn)
    checkpoint_folder = get_qvc_result_dir() / "hubble_posteriors" / prefix
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    base = checkpoint_folder / f"{name}.h5"
    return {
        "single": str(base),
        "pass1": str(checkpoint_folder / f"{name}_pass1.h5"),
        "pass2": str(checkpoint_folder / f"{name}_pass2.h5"),
    }


def _checkpoint_stage_from_results(results):
    if "sigma_clip_pass_stage" not in results:
        raise RuntimeError(
            "Checkpoint is missing required field 'sigma_clip_pass_stage'. "
            "No legacy fallback is supported."
        )
    stage = results["sigma_clip_pass_stage"]
    if isinstance(stage, np.ndarray):
        if stage.ndim == 0:
            stage = stage.item()
        elif stage.size == 1:
            stage = stage.reshape(()).item()
    if isinstance(stage, bytes):
        stage = stage.decode("utf-8")
    stage = str(stage)
    if stage not in {"single", "pass1", "pass2"}:
        raise RuntimeError(
            f"Checkpoint contains invalid sigma_clip_pass_stage={stage!r}; expected 'single', 'pass1', or 'pass2'."
        )
    return stage


def _normalize_object_id_array(values, *, field_name, checkpoint_file):
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' field {field_name!r} must be 1D, got shape {arr.shape}."
        )
    for item in arr.tolist():
        missing = pd.isna(item)
        if np.ndim(missing) != 0 or bool(missing):
            raise RuntimeError(
                f"Checkpoint '{checkpoint_file}' field {field_name!r} contains "
                "a missing or non-scalar object ID."
            )
    return np.asarray(
        [
            item.decode("utf-8")
            if isinstance(item, (bytes, np.bytes_))
            else str(item)
            for item in arr.tolist()
        ],
        dtype=str,
    )


def _load_resume_replot_object_ids(resume):
    resume_path = str(resume).strip()
    if resume_path.lower() in {"true", "1", "yes", "false", "0", "no"}:
        raise ValueError("--resume_replot_with_cuts requires --resume to be an explicit posterior H5 path.")
    if not os.path.exists(resume_path):
        raise FileNotFoundError(
            f"Resume-replot checkpoint file '{resume_path}' does not exist. "
            "Replace the placeholder with the posterior H5 you want to replot."
        )
    results = load_chains(resume_path)
    if "object_id_fit_selection" not in results:
        raise RuntimeError(
            f"Resume-replot checkpoint '{resume_path}' is missing required dataset "
            "'object_id_fit_selection'. Replotting with new cuts requires a checkpoint "
            "written by a version that stores fit object IDs."
        )
    object_ids = _normalize_object_id_array(
        results["object_id_fit_selection"],
        field_name="object_id_fit_selection",
        checkpoint_file=resume_path,
    )
    if len(np.unique(object_ids)) != len(object_ids):
        raise RuntimeError(f"Resume-replot checkpoint '{resume_path}' has duplicate object_id_fit_selection entries.")
    return resume_path, object_ids


def _select_resume_replot_fit_selection(df_agn, resume):
    resume_path, saved_ids = _load_resume_replot_object_ids(resume)
    current_ids = df_agn["object_id"].astype(str)
    saved_order = {object_id: idx for idx, object_id in enumerate(saved_ids)}
    keep_mask = current_ids.isin(saved_order)
    filtered = df_agn.loc[keep_mask].copy()
    if filtered.empty:
        raise RuntimeError(
            f"None of the {len(saved_ids)} AGNs saved in resume checkpoint '{resume_path}' survived the current cuts."
        )
    filtered["_resume_replot_order"] = filtered["object_id"].astype(str).map(saved_order)
    filtered = (
        filtered.sort_values("_resume_replot_order", kind="stable")
        .drop(columns=["_resume_replot_order"])
        .reset_index(drop=True)
    )
    print(
        "Resume-replot fit selection: "
        f"using {len(filtered)} / {len(saved_ids)} saved checkpoint AGNs that survived "
        f"the current cuts; plotting will still use all {len(df_agn)} current-cut AGNs."
    )
    return filtered


def restrict_agn_to_resume_replot_sample(df_agn, resume):
    return _select_resume_replot_fit_selection(df_agn, resume).reset_index(drop=True)


def _extract_pass1_state_from_checkpoint(
    results,
    checkpoint_file,
    df_agn_full_sample,
    *,
    sigma_clip_threshold,
):
    required = [
        "sigma_clip_threshold",
        "object_id_full_sample",
        "keep_mask_full",
        "mu_zscore_pass1",
        "residuals_pass1",
        "residuals_err_pass1",
    ]
    missing = [key for key in required if key not in results]
    if missing:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' is missing embedded pass-1 clipping state: {missing}. "
            "This checkpoint cannot be used to skip the first sigma-clip pass."
        )

    stored_threshold = float(np.asarray(results["sigma_clip_threshold"]).reshape(()))
    if not np.isclose(stored_threshold, float(sigma_clip_threshold), rtol=0.0, atol=1e-12):
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' was created with sigma_clip_threshold={stored_threshold:.6g}, "
            f"but the current run requested {float(sigma_clip_threshold):.6g}."
        )

    object_ids_full = _normalize_object_id_array(
        results["object_id_full_sample"],
        field_name="object_id_full_sample",
        checkpoint_file=checkpoint_file,
    )
    current_object_ids = df_agn_full_sample["object_id"].astype(str).to_numpy()
    if object_ids_full.shape[0] != len(df_agn_full_sample) or not np.array_equal(object_ids_full, current_object_ids):
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' embedded pass-1 state does not align with the current full AGN sample. "
            "Object IDs differ in length or order."
        )

    keep_mask_full = np.asarray(results["keep_mask_full"], dtype=bool)
    if keep_mask_full.shape != (len(df_agn_full_sample),):
        raise RuntimeError(
            f"Checkpoint '{checkpoint_file}' keep_mask_full has shape {keep_mask_full.shape}, "
            f"but expected {(len(df_agn_full_sample),)}."
        )

    residuals = np.asarray(results["residuals_pass1"], dtype=float)
    residuals_err = np.asarray(results["residuals_err_pass1"], dtype=float)
    mu_zscore = np.asarray(results["mu_zscore_pass1"], dtype=float)
    for name, value in (
        ("residuals_pass1", residuals),
        ("residuals_err_pass1", residuals_err),
        ("mu_zscore_pass1", mu_zscore),
    ):
        if value.shape != (len(df_agn_full_sample),):
            raise RuntimeError(
                f"Checkpoint '{checkpoint_file}' field {name!r} has shape {value.shape}, "
                f"but expected {(len(df_agn_full_sample),)}."
            )

    diagnostics_df = df_agn_full_sample.copy()
    diagnostics_df["residuals"] = residuals
    diagnostics_df["residuals_err"] = residuals_err
    diagnostics_df["mu_zscore"] = mu_zscore
    diagnostics_df["was_clipped"] = ~keep_mask_full
    return {
        "keep_mask_full": keep_mask_full,
        "pass1_diagnostics_df": diagnostics_df,
    }


def _write_stage_checkpoint(
    target_checkpoint_file,
    *,
    source_checkpoint_file=None,
    sigma_clip_pass_stage,
    sigma_clip_threshold=None,
    df_agn_full_sample=None,
    df_agn_plot_sample=None,
    df_agn_fit_selection=None,
    df_agn_initial_fit_selection=None,
    keep_mask_full=None,
    pass1_diagnostics_df=None,
    sigma_clip_second_pass_mode=None,
    sigma_clip_warm_start_from_pass1=None,
    logZ_is_approximate=None,
):
    source_checkpoint_file = source_checkpoint_file or target_checkpoint_file
    payload = load_chains(source_checkpoint_file)
    payload["sigma_clip_pass_stage"] = str(sigma_clip_pass_stage)
    if sigma_clip_threshold is not None:
        payload["sigma_clip_threshold"] = float(sigma_clip_threshold)
    if sigma_clip_second_pass_mode is not None:
        payload["sigma_clip_second_pass_mode"] = str(sigma_clip_second_pass_mode)
    if sigma_clip_warm_start_from_pass1 is not None:
        payload["sigma_clip_warm_start_from_pass1"] = bool(sigma_clip_warm_start_from_pass1)
    if logZ_is_approximate is not None:
        payload["logZ_is_approximate"] = bool(logZ_is_approximate)
    if df_agn_full_sample is not None:
        payload["object_id_full_sample"] = df_agn_full_sample["object_id"].astype(str).to_numpy()
    if df_agn_plot_sample is not None:
        payload["object_id_plot_sample"] = df_agn_plot_sample["object_id"].astype(str).to_numpy()
    if df_agn_fit_selection is not None:
        payload["object_id_fit_selection"] = df_agn_fit_selection["object_id"].astype(str).to_numpy()
    if df_agn_initial_fit_selection is not None:
        payload["object_id_initial_fit_selection"] = (
            df_agn_initial_fit_selection["object_id"].astype(str).to_numpy()
        )
    if keep_mask_full is not None:
        payload["keep_mask_full"] = np.asarray(keep_mask_full, dtype=bool)
    if pass1_diagnostics_df is not None:
        payload["residuals_pass1"] = pass1_diagnostics_df["residuals"].to_numpy(dtype=float)
        payload["residuals_err_pass1"] = pass1_diagnostics_df["residuals_err"].to_numpy(dtype=float)
        payload["mu_zscore_pass1"] = pass1_diagnostics_df["mu_zscore"].to_numpy(dtype=float)
    save_chains(target_checkpoint_file, **payload)


def _resolve_two_pass_resume_checkpoint(resume, resume_stage, checkpoint_paths):
    if not resume:
        return None
    if isinstance(resume, str):
        resume_stripped = resume.strip()
        resume_lower = resume_stripped.lower()
        if resume_lower not in {"true", "1", "yes"}:
            return resolve_resume_checkpoint_path(resume, checkpoint_paths["single"])

    search_order = {
        "both": ("pass2", "pass1", "single"),
        "pass1": ("pass1", "single"),
        "pass2": ("pass2", "pass1", "single"),
    }[_normalize_resume_stage(resume_stage)]
    for stage in search_order:
        candidate = checkpoint_paths[stage]
        if os.path.exists(candidate):
            return candidate
    preferred = ", ".join(checkpoint_paths[stage] for stage in search_order)
    raise FileNotFoundError(
        "Resume was requested, but no compatible checkpoint file was found for "
        f"resume_stage={resume_stage!r}. Looked for: {preferred}"
    )


def _resolve_resume_if_available(
    resume,
    *,
    checkpoint_paths,
    resume_stage,
    apply_two_pass,
):
    """Resolve strict and optional resume requests to an existing path or None."""

    optional = isinstance(resume, ResumeIfExists)
    requested = resume.value if optional else resume
    if not requested:
        return None
    try:
        if apply_two_pass:
            return _resolve_two_pass_resume_checkpoint(
                requested,
                resume_stage,
                checkpoint_paths,
            )
        return resolve_resume_checkpoint_path(requested, checkpoint_paths["single"])
    except FileNotFoundError:
        if not optional:
            raise
        print(
            "[INFO] --resume-if-exists found no checkpoint; starting a fresh fit."
        )
        return None


def _infer_radec_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def estimate_sky_box_area_deg2(df_agn_all):
    """
    Estimate the survey footprint area using the smallest RA arc enclosing all
    source coordinates and a Dec bounding box.
    """
    ra_col = _infer_radec_column(df_agn_all, ("ra", "RA"))
    dec_col = _infer_radec_column(df_agn_all, ("dec", "DEC"))
    if ra_col is None or dec_col is None:
        print(
            "[WARNING] Could not estimate sky-box area from df_agn_all because "
            "RA/Dec columns are missing; using default mock area "
            f"{DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2:.1f} deg^2."
        )
        return DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2

    ra = np.mod(pd.to_numeric(df_agn_all[ra_col], errors="coerce").to_numpy(dtype=float), 360.0)
    dec = pd.to_numeric(df_agn_all[dec_col], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(ra) & np.isfinite(dec)
    ra = ra[finite]
    dec = dec[finite]
    if ra.size < 2:
        print(
            "[WARNING] Too few finite RA/Dec rows to estimate sky-box area; "
            f"using default mock area {DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2:.1f} deg^2."
        )
        return DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2

    ra_sorted = np.sort(ra)
    gaps = np.diff(np.concatenate([ra_sorted, [ra_sorted[0] + 360.0]]))
    largest_gap_idx = int(np.argmax(gaps))
    ra_span_deg = float(360.0 - gaps[largest_gap_idx])
    ra_min = float(ra_sorted[(largest_gap_idx + 1) % ra_sorted.size])
    ra_max = float(np.mod(ra_min + ra_span_deg, 360.0))
    dec_min = float(np.min(dec))
    dec_max = float(np.max(dec))

    area_sr = np.deg2rad(ra_span_deg) * (
        np.sin(np.deg2rad(dec_max)) - np.sin(np.deg2rad(dec_min))
    )
    area_deg2 = float(abs(area_sr) * (180.0 / np.pi) ** 2)
    if not np.isfinite(area_deg2) or area_deg2 <= 0.0:
        print(
            "[WARNING] Invalid sky-box area estimate from RA/Dec; using default "
            f"mock area {DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2:.1f} deg^2."
        )
        return DEFAULT_COMPLETENESS_FOOTPRINT_AREA_DEG2

    print(
        "Estimated pre-cut sky-box area from df_agn_all: "
        f"{area_deg2:.1f} deg^2 "
        f"(ra_col={ra_col}, dec_col={dec_col}, RA span={ra_span_deg:.2f} deg, "
        f"RA box={ra_min:.2f}->{ra_max:.2f} deg, Dec box={dec_min:.2f}->{dec_max:.2f} deg)"
    )
    return area_deg2


def resolve_completeness_redshift_support(df_agn, z_range):
    """Validate plot/fit coverage and return the fixed completeness map edges."""

    if "z" not in df_agn:
        raise KeyError("Completeness redshift support requires a 'z' column.")
    values = pd.to_numeric(df_agn["z"], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Completeness redshift support requires at least one finite z.")
    requested = np.concatenate((values, np.asarray(z_range, dtype=float)))
    outside = (requested < COMPLETENESS_Z_MIN) | (requested > COMPLETENESS_Z_MAX)
    if np.any(outside):
        raise ValueError(
            "Plot and fit redshifts must lie inside the strict completeness "
            f"interpolation range [{COMPLETENESS_Z_MIN}, {COMPLETENESS_Z_MAX}]; got "
            f"[{np.min(requested):.6g}, {np.max(requested):.6g}]."
        )
    return COMPLETENESS_MAP_Z_EDGE_MIN, COMPLETENESS_MAP_Z_EDGE_MAX


def record_completeness_support_metadata(frames, *, magnitude_support, redshift_support):
    """Persist strict padded-map support in selection/checkpoint metadata."""

    frames = tuple(frame for frame in frames if frame is not None)
    support_mode = (
        frames[0].attrs.get(
            "completeness_magnitude_support_mode",
            DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE,
        )
        if frames
        else DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE
    )
    support_mode = normalize_completeness_magnitude_support_mode(support_mode)
    if support_mode == "tails":
        magnitude_support = [
            float(COMPLETENESS_TAIL_MAG_2500_MIN),
            float(COMPLETENESS_TAIL_MAG_2500_MAX),
        ]
    else:
        magnitude_support = [float(value) for value in magnitude_support]
    redshift_support = [float(value) for value in redshift_support]
    for frame in frames:
        if frame is None:
            continue
        raw = frame.attrs.get("cut_configuration_json", "{}")
        configuration = json.loads(raw) if raw else {}
        configuration.update(
            {
                "completeness_magnitude_support": magnitude_support,
                "completeness_magnitude_support_mode": support_mode,
                "completeness_redshift_support": redshift_support,
                "completeness_map_magnitude_support": [
                    COMPLETENESS_MAP_MAG_EDGE_MIN, COMPLETENESS_MAP_MAG_EDGE_MAX
                ],
                "completeness_map_redshift_support": [
                    COMPLETENESS_MAP_Z_EDGE_MIN, COMPLETENESS_MAP_Z_EDGE_MAX
                ],
                "completeness_map_n_magnitude_bins": COMPLETENESS_N_MAG_BINS,
                "completeness_map_n_redshift_bins": COMPLETENESS_N_Z_BINS,
                "completeness_smooth_sigma_mag": float(os.environ.get(
                    COMPLETENESS_SMOOTH_SIGMA_MAG_ENV, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG
                )),
                "completeness_smooth_sigma_z": float(os.environ.get(
                    COMPLETENESS_SMOOTH_SIGMA_Z_ENV, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z
                )),
                "completeness_monotone_magnitude": bool(
                    False
                ),
                "completeness_interpolation_policy": (
                    "constant-bright-supported-transition-faint-v2"
                    if support_mode == "tails"
                    else "strict-padded-v1"
                ),
            }
        )
        frame.attrs["cut_configuration_json"] = json.dumps(
            configuration, sort_keys=True, separators=(",", ":")
        )
        frame.attrs["completeness_magnitude_support_mode"] = support_mode


def record_completeness_tail_metadata(frames, completeness_model):
    """Add fitted tail parameters to the immutable selection fingerprint."""
    decay = getattr(completeness_model, "faint_tail_decay", None)
    if decay is None:
        return
    diagnostics = completeness_model.faint_tail_diagnostics or {}
    payload = {
        "completeness_faint_tail_decay": np.asarray(decay, dtype=float).tolist(),
        "completeness_faint_tail_redshift": np.asarray(
            completeness_model.z_centers, dtype=float
        ).tolist(),
        "completeness_faint_tail_fit_width_mag": float(
            diagnostics.get("fit_width_mag", 0.75)
        ),
        "completeness_faint_tail_max_fit_width_mag": float(
            diagnostics.get("max_fit_width_mag", 2.0)
        ),
        "completeness_faint_tail_shrinkage": float(
            diagnostics.get("shrinkage", 4.0)
        ),
        "completeness_faint_tail_support_source": str(
            diagnostics.get("support_source", "unknown")
        ),
        "completeness_faint_tail_support_z_half_width": float(
            diagnostics.get("support_z_half_width", 0.2)
        ),
        "completeness_faint_tail_min_parent_count": float(
            diagnostics.get("min_parent_count", 20.0)
        ),
        "completeness_faint_tail_min_observed_count": float(
            diagnostics.get("min_observed_count", 3.0)
        ),
        "completeness_faint_tail_min_endpoint_observed_count": float(
            diagnostics.get("min_endpoint_observed_count", 1.0)
        ),
        "completeness_faint_tail_transition_relative_bounds": list(
            diagnostics.get("transition_relative_bounds", (0.02, 0.95))
        ),
        "completeness_faint_tail_min_fit_bins": int(
            diagnostics.get("min_fit_bins", 3)
        ),
        "completeness_faint_tail_fit_start_magnitude": np.asarray(
            diagnostics.get("fit_start_magnitude", []), dtype=float
        ).tolist(),
        "completeness_faint_tail_fit_end_magnitude": np.asarray(
            diagnostics.get("fit_end_magnitude", []), dtype=float
        ).tolist(),
        "completeness_faint_tail_raw_target_decay": float(
            diagnostics.get("raw_target_decay", np.nan)
        ),
        "completeness_faint_tail_target_decay": float(
            diagnostics.get("target_decay", np.nan)
        ),
    }
    for frame in frames:
        if frame is None:
            continue
        configuration = json.loads(frame.attrs.get("cut_configuration_json", "{}"))
        configuration.update(payload)
        frame.attrs["cut_configuration_json"] = json.dumps(
            configuration, sort_keys=True, separators=(",", ":")
        )


def completeness_checkpoint_metadata(
    completeness_sim_file, *, magnitude_support_mode="hard-cut", completeness_model=None
):
    """Return immutable fixed-grid and mock provenance for new checkpoints."""

    provenance = {"path": None}
    if completeness_sim_file is not None:
        resolved = Path(completeness_sim_file).expanduser().resolve()
        provenance = {"path": str(resolved), "exists": resolved.is_file()}
        if resolved.is_file():
            provenance["size_bytes"] = int(resolved.stat().st_size)
            with h5py.File(resolved, "r") as handle:
                for key in (
                    "lf_model",
                    "shen_lf_mode",
                    "completeness_magnitude_state",
                    "mock_redshift_min",
                    "mock_redshift_max",
                    "requested_redshift_min",
                    "requested_redshift_max",
                    "mock_count_scale",
                    "area_deg2",
                    "seed",
                ):
                    if key in handle.attrs:
                        value = handle.attrs[key]
                        if isinstance(value, bytes):
                            value = value.decode("utf-8")
                        elif isinstance(value, np.generic):
                            value = value.item()
                        provenance[key] = value
                provenance["datasets"] = sorted(handle.keys())

    support_mode = normalize_completeness_magnitude_support_mode(
        magnitude_support_mode
    )
    selection_support = (
        [COMPLETENESS_TAIL_MAG_2500_MIN, COMPLETENESS_TAIL_MAG_2500_MAX]
        if support_mode == "tails"
        else [COMPLETENESS_MAG_2500_MIN, COMPLETENESS_MAG_2500_MAX]
    )
    metadata = {
        "completeness_interpolation_policy": (
            "constant-bright-supported-transition-faint-v2"
            if support_mode == "tails"
            else "strict-padded-v1"
        ),
        "completeness_magnitude_support_mode": support_mode,
        "completeness_map_magnitude_support": np.asarray(
            [COMPLETENESS_MAP_MAG_EDGE_MIN, COMPLETENESS_MAP_MAG_EDGE_MAX],
            dtype=float,
        ),
        "completeness_map_redshift_support": np.asarray(
            [COMPLETENESS_MAP_Z_EDGE_MIN, COMPLETENESS_MAP_Z_EDGE_MAX],
            dtype=float,
        ),
        "completeness_map_n_magnitude_bins": int(COMPLETENESS_N_MAG_BINS),
        "completeness_map_n_redshift_bins": int(COMPLETENESS_N_Z_BINS),
        "completeness_selection_magnitude_support": np.asarray(
            selection_support, dtype=float
        ),
        "completeness_smooth_sigma_mag": float(
            os.environ.get(
                COMPLETENESS_SMOOTH_SIGMA_MAG_ENV,
                DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG,
            )
        ),
        "completeness_smooth_sigma_z": float(
            os.environ.get(
                COMPLETENESS_SMOOTH_SIGMA_Z_ENV,
                DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z,
            )
        ),
        "completeness_monotone_magnitude": bool(
            False
        ),
        "completeness_mock_provenance_json": json.dumps(
            provenance, sort_keys=True, separators=(",", ":")
        ),
    }
    if completeness_model is not None and getattr(
        completeness_model, "faint_tail_decay", None
    ) is not None:
        metadata["completeness_faint_tail_decay"] = np.asarray(
            completeness_model.faint_tail_decay, dtype=float
        )
        metadata["completeness_faint_tail_redshift"] = np.asarray(
            completeness_model.z_centers, dtype=float
        )
        diagnostics = completeness_model.faint_tail_diagnostics or {}
        for output_key, diagnostics_key in (
            ("completeness_faint_tail_fit_start_magnitude", "fit_start_magnitude"),
            ("completeness_faint_tail_fit_end_magnitude", "fit_end_magnitude"),
            ("completeness_faint_tail_fit_n_bins", "fit_n_bins"),
            ("completeness_faint_tail_supported_parent_count", "supported_parent_count"),
            ("completeness_faint_tail_supported_observed_count", "supported_observed_count"),
        ):
            metadata[output_key] = np.asarray(
                diagnostics.get(diagnostics_key, []), dtype=float
            )
        metadata["completeness_faint_tail_diagnostics_json"] = json.dumps(
            {
                key: (
                    value.tolist()
                    if isinstance(value, np.ndarray)
                    else list(value)
                    if isinstance(value, tuple)
                    else value
                )
                for key, value in diagnostics.items()
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    return metadata


def _validate_strict_padded_checkpoint_metadata(
    results, checkpoint_file, expected_cut_configuration_json
):
    """Reject completeness checkpoints from older map/interpolation policies."""

    if not expected_cut_configuration_json:
        return
    expected_configuration = json.loads(str(expected_cut_configuration_json))
    policy = expected_configuration.get("completeness_interpolation_policy")
    if policy not in {
        "strict-padded-v1",
        "constant-bright-exponential-faint-v1",
        "constant-bright-supported-transition-faint-v2",
    }:
        return
    expected = completeness_checkpoint_metadata(
        None,
        magnitude_support_mode=expected_configuration.get(
            "completeness_magnitude_support_mode", "hard-cut"
        ),
    )
    required = set(expected)
    missing = sorted(required - set(results))
    if missing:
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' predates strict padded "
            f"completeness metadata; missing {missing}. Start a fresh run."
        )
    for key in required - {"completeness_mock_provenance_json"}:
        stored = np.asarray(results[key])
        wanted = np.asarray(expected[key])
        if stored.dtype.kind in {"S", "U", "O"} or wanted.dtype.kind in {"S", "U", "O"}:
            matches = _checkpoint_scalar_string(
                results[key], field_name=key, checkpoint_file=checkpoint_file
            ) == str(expected[key])
        else:
            matches = stored.shape == wanted.shape and np.allclose(stored, wanted)
        if not matches:
            raise RuntimeError(
                f"Resume checkpoint '{checkpoint_file}' has incompatible {key}."
            )
    provenance = _checkpoint_scalar_string(
        results["completeness_mock_provenance_json"],
        field_name="completeness_mock_provenance_json",
        checkpoint_file=checkpoint_file,
    )
    try:
        json.loads(provenance)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Resume checkpoint '{checkpoint_file}' has invalid completeness mock provenance."
        ) from exc


def _select_agn_fit_selection(
    df_agn,
    *,
    z_range,
    N,
    uniform_redshift_distribution,
):
    source_attrs = dict(df_agn.attrs)
    if uniform_redshift_distribution:
        selected = select_agn_subset_uniform_with_replacement(
            df_agn,
            z_range=z_range,
            N=N,
            z_uniform_min=float(z_range[0]),
        )
        selected.attrs.update(source_attrs)
        return selected
    df_selection = df_agn[
        df_agn["z"].between(z_range[0], z_range[1], inclusive="both")
    ].copy()
    df_selection, _ = subsample_dataframe_at_most(
        df_selection,
        N,
        random_state=42,
        label="in-range AGN objects",
    )
    df_selection.attrs.update(source_attrs)
    return df_selection


def _annotate_agn_fit_membership(df_plot, df_fit_selection, z_range):
    """Return a plotting frame with explicit redshift/likelihood membership."""

    annotated = df_plot.copy()
    annotated["in_fit_z_range"] = annotated["z"].between(
        z_range[0], z_range[1], inclusive="both"
    ).to_numpy(dtype=bool)
    annotated["is_fit_selection"] = annotated.index.isin(
        pd.Index(df_fit_selection.index)
    )
    annotated.attrs.update(df_plot.attrs)
    return annotated


def _prepare_shared_agn_pivot_context(
    df_agn,
    *,
    cosmo_models,
    resume_by_model,
    z_range,
    N,
    uniform_redshift_distribution,
    only_sna,
    only_agn,
    speed,
    completeness,
    completeness_mode,
    disable_ceph_dist_calibration,
    use_planck_h0_prior,
    use_planck_om_prior,
    prior_profile=DEFAULT_PRIOR_PROFILE,
    use_alpha_lambda_term,
    use_eta_sigma_term,
    use_redshift_mean_term,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term,
    disable_sigma_clip_pass,
    resume_stage,
    prefix,
    completeness_magnitude="dereddened",
    light_curve_uncertainty_mode="covariance",
    resume_replot_with_cuts=False,
    round_pivots=True,
    agn_sigma_pivot=None,
    agn_tau_pivot=None,
    bright_subsample_cut=None,
    selection_attenuation_mode="fixed-offset",
):
    """Build once, or strictly load once, for cosmologies sharing a fit sample."""

    fixed = validate_fixed_agn_pivots(agn_sigma_pivot, agn_tau_pivot, round_pivots=round_pivots)

    if only_sna:
        return None

    reference_selection = _select_agn_fit_selection(
        df_agn,
        z_range=z_range,
        N=None if resume_replot_with_cuts else N,
        uniform_redshift_distribution=(
            False if resume_replot_with_cuts else uniform_redshift_distribution
        ),
    )
    expected_pivot_rule = (
        AGN_FIXED_PIVOT_RULE if fixed is not None else
        AGN_PIVOT_RULE if round_pivots else AGN_UNROUNDED_PIVOT_RULE
    )
    loaded_contexts = []
    for cosmo_model in cosmo_models:
        model_resume = resume_by_model[cosmo_model]
        if not model_resume:
            continue
        checkpoint_paths = _build_checkpoint_paths(prefix, cosmo_model, only_sna=only_sna, only_agn=only_agn)
        apply_two_pass = (
            not disable_sigma_clip_pass
            and not resume_replot_with_cuts
        )
        checkpoint_file = _resolve_resume_if_available(
            model_resume,
            checkpoint_paths=checkpoint_paths,
            resume_stage=resume_stage,
            apply_two_pass=apply_two_pass,
        )
        if checkpoint_file is None:
            continue
        results = load_chains(checkpoint_file)
        _validate_checkpoint_bright_subsample(results, checkpoint_file, bright_subsample_cut)
        context = _load_agn_pivot_context_from_checkpoint(
            results,
            checkpoint_file=checkpoint_file,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        )
        if context.rule != expected_pivot_rule:
            raise RuntimeError(
                f"AGN checkpoint '{checkpoint_file}' uses pivot rule "
                f"{context.rule!r}; expected {expected_pivot_rule!r}. Match "
                "the original pivot options or start a new run prefix."
            )
        if fixed is not None:
            stored = context.as_dict()
            actual = [stored["log_sigma_uv"], stored["log_tau_uv_rf"]]
            if not np.allclose(actual, fixed, rtol=0.0, atol=1e-14):
                raise RuntimeError(
                    f"AGN checkpoint '{checkpoint_file}' has incompatible fixed pivots: "
                    f"stored={actual}, requested={fixed}. Start a new run prefix."
                )
        _validate_agn_pivot_checkpoint_reference_provenance(
            context,
            results,
            checkpoint_file=checkpoint_file,
        )
        _validate_agn_pivot_context_for_reference(
            context,
            reference_selection,
            z_range=z_range,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            require_reference_ids=not resume_replot_with_cuts,
        )
        loaded_contexts.append((checkpoint_file, context))

    if loaded_contexts:
        shared_context = loaded_contexts[0][1]
        incompatible = [
            checkpoint_file
            for checkpoint_file, context in loaded_contexts[1:]
            if context != shared_context
        ]
        if incompatible:
            raise RuntimeError(
                "Cosmology checkpoints do not share one identical AGN pivot "
                f"context. Incompatible checkpoint(s): {incompatible}."
            )
        return shared_context

    return build_agn_pivot_context(
        reference_selection,
        z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        round_pivots=round_pivots,
        agn_sigma_pivot=agn_sigma_pivot,
        agn_tau_pivot=agn_tau_pivot,
    )


def _build_completeness_params(
    df_agn_completeness,
    df_agn_all,
    *,
    completeness,
    completeness_mode,
    completeness_sim_file,
    plot_path,
    plot=False,
    completeness_z_range=None,
    magnitude_support_mode=None,
    bright_subsample_cut=None,
    count_scale=None,
):
    if not completeness:
        return None
    if isinstance(bright_subsample_cut, GroupedBrightSubsampleCut):
        # One map per target-selection group from the same mock; the returned
        # model dispatches each object to its own group's map and cut.
        if completeness_mode != "2d":
            raise NotImplementedError("Per-group completeness maps support only completeness_mode 2d.")

        def build_map(frame, *, count_scale, plot, plot_path):
            return _build_completeness_params(
                frame, df_agn_all, completeness=True, completeness_mode="2d",
                completeness_sim_file=completeness_sim_file, plot_path=plot_path, plot=plot,
                completeness_z_range=completeness_z_range,
                magnitude_support_mode=magnitude_support_mode, count_scale=count_scale,
            )

        grouped, _, _, _ = build_grouped_completeness_params(
            build_map, df_agn_completeness, cut=bright_subsample_cut,
            group_mode=bright_subsample_cut.group_mode, groups=bright_subsample_cut.groups,
            plot_path=plot_path, plot=plot,
        )
        return grouped
    if magnitude_support_mode is None:
        magnitude_support_mode = df_agn_completeness.attrs.get(
            "completeness_magnitude_support_mode",
            DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE,
        )
    magnitude_support_mode = normalize_completeness_magnitude_support_mode(
        magnitude_support_mode
    )
    missing_magnitude_columns = {
        COMPLETENESS_MAG_COL,
        COMPLETENESS_MAG_ERR_COL,
    } - set(df_agn_completeness.columns)
    if missing_magnitude_columns:
        raise KeyError(
            "Completeness requires prepared 2500-A magnitude columns: "
            f"{sorted(missing_magnitude_columns)}."
        )

    if completeness_mode in ("3d_fhost", "4d_fhost_alpha"):
        if COMPLETENESS_FHOST_COL not in df_agn_completeness.columns:
            raise KeyError(
                f"completeness_mode={completeness_mode!r} requires "
                f"df_agn_completeness[{COMPLETENESS_FHOST_COL!r}]."
            )
        bad_fhost = ~np.isfinite(
            df_agn_completeness[COMPLETENESS_FHOST_COL].to_numpy(dtype=float)
        )
        if np.any(bad_fhost):
            raise ValueError(
                f"completeness_mode={completeness_mode!r} requires finite "
                f"{COMPLETENESS_FHOST_COL} for all AGN used to estimate the "
                "completeness map; "
                f"found {np.count_nonzero(bad_fhost)} non-finite rows."
            )
    if completeness_mode == "4d_fhost_alpha":
        if "alpha_lambda" not in df_agn_completeness.columns:
            raise KeyError(
                "completeness_mode='4d_fhost_alpha' requires "
                "df_agn_completeness['alpha_lambda']."
            )
        bad_alpha = ~np.isfinite(
            df_agn_completeness["alpha_lambda"].to_numpy(dtype=float)
        )
        if np.any(bad_alpha):
            raise ValueError(
                "completeness_mode='4d_fhost_alpha' requires finite alpha_lambda "
                "for all AGN used to estimate the completeness map; "
                f"found {np.count_nonzero(bad_alpha)} non-finite rows."
            )

    if completeness_mode == "4d_fhost_alpha":
        return get_completeness_function_4d_fhost_alpha(
            df_agn_completeness,
            sim_file=completeness_sim_file,
            plot=plot,
            plot_path=plot_path,
            df_agn_fhost_population=df_agn_all,
            z_range=completeness_z_range,
            magnitude_support_mode=magnitude_support_mode,
        )
    if completeness_mode == "3d_fhost":
        return get_completeness_function_3d_fhost(
            df_agn_completeness,
            sim_file=completeness_sim_file,
            plot=plot,
            plot_path=plot_path,
            df_agn_fhost_population=df_agn_all,
            z_range=completeness_z_range,
            magnitude_support_mode=magnitude_support_mode,
        )
    return get_completeness_function_2d(
        df_agn_completeness,
        sim_file=completeness_sim_file,
        plot=plot,
        plot_path=plot_path,
        z_range=completeness_z_range,
        magnitude_support_mode=magnitude_support_mode,
        bright_subsample_cut=bright_subsample_cut,
        count_scale=count_scale,
    )


def _plot_completeness_cut_audit(
    completeness_params,
    before_cuts,
    after_cuts,
    *,
    plot_path,
    completeness_mode,
    completeness_magnitude,
):
    """Render one pre/post-cut audit for each active completeness map."""

    magnitude_label = (
        r"attenuated $m_{2500}$"
        if completeness_magnitude == "attenuated"
        else r"dereddened $m_{2500}$"
    )
    map_label = r"$C(m,z)$"

    plot_completeness_pre_post_cut_audit(
        completeness_params[0],
        completeness_params[1],
        completeness_params[2],
        before_cuts,
        after_cuts,
        magnitude_col=COMPLETENESS_MAG_COL,
        plot_path=plot_path,
        map_label=map_label,
        magnitude_label=magnitude_label,
    )

def _map_fit_values_to_plot_sample(
    df_plot,
    df_fit_selection,
    fit_values,
    *,
    value_name,
    uniform_redshift_distribution=False,
):
    if uniform_redshift_distribution:
        raise ValueError(
            f"{value_name} alignment is not supported with uniform_redshift_distribution=True."
        )
    if len(df_fit_selection) != len(fit_values):
        raise ValueError(
            "Fit/plot alignment failure: "
            f"df_agn_fit_selection has length {len(df_fit_selection)}, "
            f"but {value_name} has length {len(fit_values)}."
        )
    fit_indices = pd.Index(df_fit_selection.index)
    if not fit_indices.isin(df_plot.index).all():
        missing = fit_indices[~fit_indices.isin(df_plot.index)].tolist()[:10]
        raise ValueError(
            "Fit/plot alignment failure: fitted AGN selection contains index values "
            f"not present in df_agn: {missing}"
        )
    full_values = np.full(len(df_plot), np.nan, dtype=float)
    df_plot_index_positions = pd.Series(np.arange(len(df_plot)), index=df_plot.index)
    full_values[df_plot_index_positions.loc[fit_indices].to_numpy()] = np.asarray(
        fit_values,
        dtype=float,
    )
    return full_values


def _extract_fit_values_from_plot_sample(
    df_plot,
    df_fit_selection,
    plot_values,
    *,
    value_name,
):
    plot_values = np.asarray(plot_values, dtype=float)
    if plot_values.shape[0] != len(df_plot):
        raise ValueError(
            f"{value_name} has length {plot_values.shape[0]}, but df_agn has length {len(df_plot)}."
        )
    fit_indices = pd.Index(df_fit_selection.index)
    if not fit_indices.isin(df_plot.index).all():
        missing = fit_indices[~fit_indices.isin(df_plot.index)].tolist()[:10]
        raise ValueError(
            f"Could not align {value_name} back to the fit selection; missing indices: {missing}"
        )
    df_plot_index_positions = pd.Series(np.arange(len(df_plot)), index=df_plot.index)
    return plot_values[df_plot_index_positions.loc[fit_indices].to_numpy()]


COMPLETENESS_REPLAY_MAX_DRAWS = HUBBLE_PLOT_MAX_DRAWS


def _completeness_replay_sample_indices(n_samples):
    """Deterministically cover the posterior with the Hubble plotting cap."""
    if n_samples <= 0:
        raise ValueError("Completeness replay requires at least one posterior draw.")
    return np.linspace(
        0, n_samples - 1, min(n_samples, COMPLETENESS_REPLAY_MAX_DRAWS), dtype=int
    )


def _compute_direct_full_sample_completeness_summaries(
    flat_samples,
    *,
    df_agn_fit_selection,
    df_agn_plot_sample,
    df_pantheon,
    _sna_L,
    _sna_Lower,
    _sna_LogdetCov,
    cosmo_model,
    completeness_params,
    z_pivot_agn,
    agn_pivot_context,
    use_full_cov,
    disable_ceph_dist_calibration,
    use_planck_h0_prior,
    use_planck_om_prior,
    prior_profile=DEFAULT_PRIOR_PROFILE,
    only_agn=False,
    use_alpha_lambda_term=False,
    use_eta_sigma_term=False,
    use_redshift_mean_term=False,
    use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
    use_redshift_log_f_term=False,
    early_de_guard=False,
    selection_attenuation_mode="fixed-offset",
    light_curve_uncertainty_mode="covariance",
    dmi_draw_indices=None,
):
    """Replay completeness for the full plotting sample.

    The fixed padded completeness model must cover every plotting coordinate,
    while the Hubble fit selection remains unchanged.

    The historical three-value summary return is unchanged when
    ``dmi_draw_indices`` is omitted.  When indices are supplied, the fourth
    value is a :class:`HubblePosteriorDrawSelection` carrying the selected
    draws together with their posterior-row and object-column identities.
    Summaries use at most 500 evenly spaced posterior rows by default. Explicit
    ``dmi_draw_indices`` select the rows for both summaries and retained draws.
    """
    samples = np.asarray(flat_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError(
            "flat_samples must be a nonempty two-dimensional array; "
            f"got shape {samples.shape}."
        )
    selected_draw_indices = None
    if dmi_draw_indices is not None:
        selected_draw_indices = np.asarray(dmi_draw_indices)
        if (
            selected_draw_indices.ndim != 1
            or selected_draw_indices.size == 0
            or np.issubdtype(selected_draw_indices.dtype, np.bool_)
            or not np.issubdtype(selected_draw_indices.dtype, np.integer)
        ):
            raise ValueError(
                "dmi_draw_indices must be a nonempty one-dimensional "
                "integer array."
            )
        selected_draw_indices = selected_draw_indices.astype(int, copy=False)
        if (
            np.any(selected_draw_indices < 0)
            or np.any(selected_draw_indices >= samples.shape[0])
        ):
            raise ValueError(
                "dmi_draw_indices contains a row outside "
                f"[0, {samples.shape[0]})."
            )
        if np.unique(selected_draw_indices).size != selected_draw_indices.size:
            raise ValueError("dmi_draw_indices must not contain duplicates.")
        if selected_draw_indices.size > COMPLETENESS_REPLAY_MAX_DRAWS:
            raise ValueError(
                "Completeness replay supports at most "
                f"{COMPLETENESS_REPLAY_MAX_DRAWS} selected draws."
            )

    replay_indices = (
        _completeness_replay_sample_indices(len(samples))
        if selected_draw_indices is None else selected_draw_indices
    )

    n_plot = len(df_agn_plot_sample)
    def _selected_draws(values):
        if "object_id" not in df_agn_plot_sample:
            raise ValueError(
                "df_agn_plot_sample must contain object_id when retaining "
                "posterior dmi draws."
            )
        return HubblePosteriorDrawSelection(
            values=values,
            sample_indices=selected_draw_indices,
            object_ids=tuple(
                str(value)
                for value in df_agn_plot_sample["object_id"].to_numpy()
            ),
        )

    if n_plot == 0:
        empty = np.empty(0, dtype=float)
        if selected_draw_indices is not None:
            return (
                empty,
                empty,
                None,
                _selected_draws(
                    np.empty(
                        (selected_draw_indices.size, 0),
                        dtype=float,
                    )
                ),
            )
        return empty, empty, None

    if len(df_agn_fit_selection) == 0:
        raise ValueError("Cannot compute direct full-sample completeness summaries with an empty fit selection.")

    if completeness_params is None:
        zeros = np.zeros(n_plot, dtype=float)
        if selected_draw_indices is not None:
            return (
                zeros,
                zeros,
                None,
                _selected_draws(
                    np.zeros(
                        (selected_draw_indices.size, n_plot),
                        dtype=float,
                    )
                ),
            )
        return zeros, zeros, None

    dmi_draws = []
    sigma_sel_draws = []
    replay_started = last_progress = perf_counter()
    n_draws = len(replay_indices)
    print(
        f"[Completeness replay] START {n_draws}/{len(samples)} posterior draws x {n_plot} AGN; "
        "serial full-likelihood evaluations for debiasing summaries "
        f"(retaining {0 if selected_draw_indices is None else len(selected_draw_indices)} "
        "draws for plotting).",
        flush=True,
    )
    for draw_number, sample_index in enumerate(replay_indices, start=1):
        theta = samples[sample_index]
        _, blob = log_likelihood(
            theta,
            agn_data=df_agn_plot_sample,
            pantheon_data=df_pantheon,
            _sna_L=_sna_L,
            _sna_Lower=_sna_Lower,
            _sna_LogdetCov=_sna_LogdetCov,
            cosmo_model=cosmo_model,
            completeness_params=completeness_params,
            z_pivot_agn=z_pivot_agn,
            agn_calibrators_data=None,
            agn_pivot_context=agn_pivot_context,
            use_planck_h0_prior=use_planck_h0_prior,
            use_planck_om_prior=use_planck_om_prior,
            prior_profile=prior_profile,
            use_ceph_dist_calibration=not disable_ceph_dist_calibration,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=use_redshift_log_f_term,
            early_de_guard=early_de_guard,
            selection_attenuation_mode=selection_attenuation_mode,
            light_curve_uncertainty_mode=light_curve_uncertainty_mode,
            only_sna=False,
            only_agn=only_agn,
            use_full_cov=use_full_cov,
            eiv_mode=EIV_MODE_NONE,  # replay of the forward likelihood's selection blob
        )
        if not np.isfinite(_):
            raise RuntimeError(
                "Completeness replay: the likelihood is not finite for posterior row "
                f"{int(sample_index)} (outside the prior of this likelihood configuration); "
                "its blob would be a zero placeholder, not a debias correction."
            )
        blob = np.asarray(blob, dtype=float)
        dmi_draws.append(blob[1])
        sigma_sel_draws.append(blob[2])
        now = perf_counter()
        if draw_number == 1 or draw_number == n_draws or now - last_progress >= 10.0:
            elapsed = now - replay_started
            remaining = elapsed / draw_number * (n_draws - draw_number)
            print(
                f"[Completeness replay] {draw_number}/{n_draws} draws; "
                f"elapsed={elapsed:.1f}s, estimated remaining={remaining:.1f}s",
                flush=True,
            )
            last_progress = now

    print("[Completeness replay] Computing posterior medians and percentiles...", flush=True)
    dmi_draws = np.asarray(dmi_draws, dtype=float)
    sigma_sel_draws = np.asarray(sigma_sel_draws, dtype=float)
    dmi_posterior_median_full_direct = np.median(dmi_draws, axis=0)
    dmi_posterior_sigma_full_direct = 0.5 * (
        np.percentile(dmi_draws, 84, axis=0)
        - np.percentile(dmi_draws, 16, axis=0)
    )
    dmi_selection_sigma_full_direct = np.median(sigma_sel_draws, axis=0)
    for value_name, values in (
        ("dmi_posterior_median", dmi_posterior_median_full_direct),
        ("dmi_posterior_sigma", dmi_posterior_sigma_full_direct),
        ("dmi_selection_sigma", dmi_selection_sigma_full_direct),
    ):
        if np.any(~np.isfinite(values)):
            bad = np.flatnonzero(~np.isfinite(values))[:10].tolist()
            raise RuntimeError(
                "Full plotting-sample completeness replay produced nonfinite "
                f"{value_name} values at row(s) {bad}."
            )
    summaries = (
        dmi_posterior_median_full_direct,
        dmi_posterior_sigma_full_direct,
        dmi_selection_sigma_full_direct,
    )
    print(f"[Completeness replay] DONE ({perf_counter() - replay_started:.3f}s)", flush=True)
    if selected_draw_indices is None:
        return summaries
    return summaries + (
        _selected_draws(dmi_draws),
    )


def _build_sigma_clip_diagnostics(
    df_agn_diagnostics,
    residuals,
    residuals_err,
    *,
    sigma_clip_threshold,
    eligible_mask=None,
):
    residuals = np.asarray(residuals, dtype=float)
    residuals_err = np.asarray(residuals_err, dtype=float)
    if residuals.shape[0] != len(df_agn_diagnostics):
        raise ValueError(
            "Residual diagnostics alignment failure: "
            f"{residuals.shape[0]} residuals for {len(df_agn_diagnostics)} AGN."
        )
    if residuals_err.shape[0] != len(df_agn_diagnostics):
        raise ValueError(
            "Residual diagnostics alignment failure: "
            f"{residuals_err.shape[0]} residual errors for {len(df_agn_diagnostics)} AGN."
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        mu_zscore = np.abs(residuals) / residuals_err
    if eligible_mask is None:
        eligible = np.ones(len(df_agn_diagnostics), dtype=bool)
    else:
        eligible = np.asarray(eligible_mask, dtype=bool)
        if eligible.shape != (len(df_agn_diagnostics),):
            raise ValueError(
                "Sigma-clip eligible_mask must match the diagnostics sample."
            )
    passes_threshold = np.isfinite(mu_zscore) & (
        mu_zscore < float(sigma_clip_threshold)
    )
    # Redshift-excluded rows are diagnostic/display-only.  They must never be
    # removed by a fit-stage clipping decision.
    keep_mask = ~eligible | passes_threshold

    diagnostics_df = df_agn_diagnostics.copy()
    diagnostics_df["residuals"] = residuals
    diagnostics_df["residuals_err"] = residuals_err
    diagnostics_df["mu_zscore"] = mu_zscore
    diagnostics_df["sigma_clip_eligible"] = eligible
    diagnostics_df["was_clipped"] = eligible & ~passes_threshold
    preferred_columns = [
        "object_id",
        "sdss_name",
        "ra",
        "dec",
        "z",
        "residuals",
        "residuals_err",
        "mu_zscore",
        "sigma_clip_eligible",
        "was_clipped",
    ]
    remaining_columns = [
        col for col in diagnostics_df.columns if col not in preferred_columns
    ]
    diagnostics_df = diagnostics_df[[
        col for col in preferred_columns if col in diagnostics_df.columns
    ] + remaining_columns]
    return diagnostics_df, keep_mask


def _write_sigma_clip_diagnostics(
    diagnostics_df,
    plot_path,
    *,
    residuals_filename,
    clipped_filename=None,
):
    residuals_path = Path(plot_path) / residuals_filename
    diagnostics_df.to_csv(residuals_path, index=False)
    print(f"Saved sigma-clipping diagnostics to {residuals_path}")
    if clipped_filename is None:
        return

    clipped_df = diagnostics_df[diagnostics_df["was_clipped"]].copy()
    clipped_df = clipped_df.sort_values(
        by=["mu_zscore", "object_id"],
        ascending=[False, True],
        na_position="last",
    )
    clipped_path = Path(plot_path) / clipped_filename
    clipped_df.to_csv(clipped_path, index=False)
    print(f"Saved clipped-object diagnostics to {clipped_path}")


def _write_sigma_clip_membership_audit(
    df_agn_full_sample,
    keep_mask_full,
    plot_path,
    *,
    filename,
    df_agn_fit_selection=None,
):
    keep_mask_full = np.asarray(keep_mask_full, dtype=bool)
    if keep_mask_full.shape[0] != len(df_agn_full_sample):
        raise ValueError(
            "Sigma-clip membership audit alignment failure: "
            f"{keep_mask_full.shape[0]} mask entries for {len(df_agn_full_sample)} AGN."
        )

    audit_df = df_agn_full_sample.copy()
    audit_df["is_in_pass2_sample"] = keep_mask_full
    audit_df["is_in_pass2_plot_sample"] = keep_mask_full
    audit_df["was_clipped_pass1"] = ~keep_mask_full
    audit_df["is_in_pass2_fit_selection"] = False
    if df_agn_fit_selection is not None:
        fit_indices = pd.Index(df_agn_fit_selection.index)
        if not fit_indices.isin(audit_df.index).all():
            missing = fit_indices[~fit_indices.isin(audit_df.index)].tolist()[:10]
            raise ValueError(
                "Sigma-clip membership audit alignment failure: "
                f"fit-selection indices missing from full sample: {missing}"
            )
        audit_df.loc[fit_indices, "is_in_pass2_fit_selection"] = True
    preferred_columns = [
        "object_id",
        "sdss_name",
        "ra",
        "dec",
        "z",
        "is_in_pass2_sample",
        "is_in_pass2_plot_sample",
        "is_in_pass2_fit_selection",
        "was_clipped_pass1",
    ]
    remaining_columns = [col for col in audit_df.columns if col not in preferred_columns]
    audit_df = audit_df[[col for col in preferred_columns if col in audit_df.columns] + remaining_columns]

    audit_path = Path(plot_path) / filename
    audit_df.to_csv(audit_path, index=False)
    print(f"Saved sigma-clip membership audit to {audit_path}")
    return audit_df


def _run_fit_stage(
    df_agn_fit_selection,
    df_agn_all,
    df_pantheon,
    _sna_L,
    _sna_Lower,
    _sna_LogdetCov,
    *,
    agn_pivot_context,
    df_calibrators,
    cosmo_model,
    only_sna,
    only_agn,
    completeness,
    use_full_cov,
    z_range,
    N,
    resume,
    speed,
    prefix,
    completeness_sim_file,
    completeness_mode,
    selection_attenuation_mode,
    light_curve_uncertainty_mode,
    compare_sigma_only,
    minimal_plots=False,
    plot_completeness=False,
    disable_ceph_dist_calibration,
    use_planck_h0_prior,
    use_planck_om_prior,
    prior_profile,
    use_alpha_lambda_term,
    use_eta_sigma_term,
    use_redshift_mean_term,
    use_f_agn_psf_2500_sigmoid_term,
    use_f_agn_psf_2500_flux_fraction_term,
    use_redshift_log_f_term,
    early_de_guard=False,
    checkpoint_file_override=None,
    resume_replot_with_cuts=False,
    warm_start_flat_samples=None,
    logZ_is_approximate=False,
    df_agn_completeness=None,
    completeness_z_range=None,
    bright_subsample_cut=None,
    eiv_mode=None,
    eiv_free_error_scale=False,
    eiv_lf_model=None,
):
    use_planck_h0_prior = use_planck_h0_prior or disable_ceph_dist_calibration
    (
        flat_samples,
        model_labels,
        dm_interp,
        dmi_selection_sigma_interp,
        logZ,
        logZerr,
        dmi_posterior_median,
        dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median,
    ) = run_mcmc_pipeline(
        df_agn_fit_selection,
        df_agn_all,
        df_pantheon,
        _sna_L,
        _sna_Lower,
        _sna_LogdetCov,
        agn_pivot_context=agn_pivot_context,
        df_calibrators=df_calibrators,
        cosmo_model=cosmo_model,
        only_sna=only_sna,
        only_agn=only_agn,
        completeness=completeness,
        use_full_cov=use_full_cov,
        z_range=z_range,
        N=N,
        resume=resume,
        speed=speed,
        prefix=prefix,
        checkpoint_file_override=checkpoint_file_override,
        completeness_sim_file=completeness_sim_file,
        completeness_mode=completeness_mode,
        selection_attenuation_mode=selection_attenuation_mode,
        light_curve_uncertainty_mode=light_curve_uncertainty_mode,
        completeness_magnitude=df_agn_fit_selection.attrs.get(
            "completeness_magnitude",
            "dereddened",
        ),
        compare_sigma_only=compare_sigma_only,
        minimal_plots=minimal_plots,
        plot_completeness=plot_completeness,
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        early_de_guard=early_de_guard,
        resume_replot_with_cuts=resume_replot_with_cuts,
        warm_start_flat_samples=warm_start_flat_samples,
        logZ_is_approximate=logZ_is_approximate,
        df_agn_completeness=df_agn_completeness,
        completeness_z_range=completeness_z_range,
        bright_subsample_cut=bright_subsample_cut,
        eiv_mode=eiv_mode,
        eiv_free_error_scale=eiv_free_error_scale,
        eiv_lf_model=eiv_lf_model,
    )
    display_results_summary(
        flat_samples,
        cosmo_model,
        z_pivot_agn,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        sigma_sel_posterior_median=dmi_selection_sigma_posterior_median,
    )
    print("Computing age of the universe with error propagation...")
    age, age_err = compute_age_universe_with_error(
        flat_samples,
        cosmo_model,
        max_eval=200,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    return (
        flat_samples,
        model_labels,
        dm_interp,
        dmi_selection_sigma_interp,
        logZ,
        logZerr,
        dmi_posterior_median,
        dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median,
        age,
        age_err,
    )


def generate_fresh_completeness_sim_file(
    plot_path,
    *,
    area_deg2,
    seed=123,
    z_range=(0.44, 3.16),
    completeness_magnitude="dereddened",
    lf_model="shen",
):
    """Generate a fresh LF mock catalog for completeness-map construction."""
    lf_model = str(lf_model).strip().lower().replace("-", "_")
    if lf_model not in COMPLETENESS_LF_MODELS:
        raise ValueError(
            f"Unknown completeness LF model {lf_model!r}; expected one of "
            f"{COMPLETENESS_LF_MODELS}."
        )
    shen_lf_mode = (
        normalize_shen_lf_mode(
            os.environ.get(SHEN_LF_MODE_ENV, SHEN_DEFAULT_LF_MODE)
        )
        if lf_model == "shen"
        else None
    )
    expected_magnitude = (
        shen_lf_expected_completeness_magnitude(shen_lf_mode)
        if shen_lf_mode is not None
        else "attenuated"
    )
    if (
        completeness_magnitude != expected_magnitude
        and shen_lf_mode != SHEN_DEFAULT_LF_MODE
    ):
        if shen_lf_mode is None:
            raise ValueError(
                "Empirical Type-1 LFs retain their samples' implicit internal "
                "attenuation and therefore require "
                "completeness_magnitude='attenuated'."
            )
        descriptor = (
            f"shen/{shen_lf_mode}" if shen_lf_mode is not None else lf_model
        )
        raise ValueError(
            f"Completeness LF {descriptor!r} requires "
            f"completeness_magnitude={expected_magnitude!r}."
        )
    z_range = tuple(float(value) for value in z_range)
    if len(z_range) != 2 or z_range[0] < 0.0 or z_range[0] >= z_range[1]:
        raise ValueError("Completeness mock z_range must be increasing and non-negative.")
    completeness_dir = Path(plot_path) / "completeness"
    completeness_dir.mkdir(parents=True, exist_ok=True)
    if lf_model == "shen" and shen_lf_mode == SHEN_DEFAULT_LF_MODE:
        output_name = "mock_completeness_catalog_fresh.h5"
    elif lf_model == "shen":
        output_name = f"mock_completeness_catalog_fresh_shen_{shen_lf_mode}.h5"
    else:
        output_name = f"mock_completeness_catalog_fresh_{lf_model}.h5"
    output_path = completeness_dir / output_name
    thinning_probability = 1.0

    rng = np.random.default_rng(seed)
    alpha_nu_parent_mean = -0.5
    alpha_nu_parent_sigma = 0.3
    lf_grid = None
    if lf_model == "shen":
        if shen_lf_mode == SHEN_DEFAULT_LF_MODE:
            phi_log10, m_grid, z_bins = build_shen_lf(None)
        else:
            phi_log10, m_grid, z_bins = build_shen_lf(
                None, mode=shen_lf_mode
            )
        _, _, _, _, z_all, m_all, m_rest_all, _, alpha_lambda_all = mock_m_per_zbin(
            phi_log10,
            m_grid,
            z_bins,
            float(area_deg2),
            alpha_nu_parent_mean,
            alpha_nu_parent_sigma,
            COMPLETENESS_MOCK_COSMO,
            z_res=512,
            m_scatter=0.0,
            kcorr_zref=2.0,
            m_lim=28.0,
            thinning_probability=thinning_probability,
            rng=rng,
            return_z=True,
            return_global=True,
            return_alpha=True,
        )
    else:
        lf_grid = build_completeness_lf(
            lf_model,
            z_range=z_range,
            target_cosmology=COMPLETENESS_MOCK_COSMO,
        )
        _, _, _, _, z_all, m_all, m_rest_all, _, alpha_lambda_all = mock_lf_grid_per_zbin(
            lf_grid,
            float(area_deg2),
            alpha_nu_parent_mean,
            alpha_nu_parent_sigma,
            COMPLETENESS_MOCK_COSMO,
            z_range=z_range,
            m2500_support=DEFAULT_M2500_SUPPORT,
            z_res=512,
            rng=rng,
            return_global=True,
            return_alpha=True,
        )
    n_generated = int(np.size(z_all))
    print(
        f"Fresh completeness mock generated {n_generated} sources "
        f"for the full {float(area_deg2):.1f} deg^2 footprint "
        f"(p_keep={thinning_probability:.4g})."
    )
    save_mock_catalog(
        output_path,
        z_all,
        m_all,
        m_rest_all,
        m_limit=28.0,
        alpha_lambda_all=alpha_lambda_all,
        thinning_probability=thinning_probability,
        rng=rng,
        area_deg2=area_deg2,
        alpha_nu_parent_mean=alpha_nu_parent_mean,
        alpha_nu_parent_sigma=alpha_nu_parent_sigma,
        lf_grid=lf_grid,
        m2500_support=(DEFAULT_M2500_SUPPORT if lf_grid is not None else None),
        z_range=z_range,
    )
    finite_z = np.asarray(z_all, dtype=float)
    finite_z = finite_z[np.isfinite(finite_z)]
    with h5py.File(output_path, "a") as handle:
        handle.attrs["lf_model"] = lf_model
        if shen_lf_mode is not None:
            handle.attrs["shen_lf_mode"] = shen_lf_mode
        handle.attrs["completeness_magnitude_state"] = completeness_magnitude
        handle.attrs["mock_redshift_min"] = float(np.min(finite_z))
        handle.attrs["mock_redshift_max"] = float(np.max(finite_z))
        handle.attrs["requested_redshift_min"] = z_range[0]
        handle.attrs["requested_redshift_max"] = z_range[1]
        handle.attrs["completeness_map_magnitude_min"] = COMPLETENESS_MAP_MAG_EDGE_MIN
        handle.attrs["completeness_map_magnitude_max"] = COMPLETENESS_MAP_MAG_EDGE_MAX
        handle.attrs["completeness_map_redshift_min"] = COMPLETENESS_MAP_Z_EDGE_MIN
        handle.attrs["completeness_map_redshift_max"] = COMPLETENESS_MAP_Z_EDGE_MAX
    print(
        f"Generated fresh completeness mock catalog: {output_path} "
        f"(area_deg2={float(area_deg2):.1f}, p_keep={thinning_probability:.4g})"
    )
    return str(output_path)

# Stored dynesty blobs. The likelihood returns, per object, the rows (integrals, dmi, sd(L | m)) in float64; dynesty
# stores one blob with every saved point, which dominates the memory of large runs. The sampler therefore receives the
# compact form of the blob, in float32:
#   --eiv-mode latent-lf: rows (dmi, sd(L | m)). The integrals row is identically 1 there; it is not stored and is
#                         reconstructed as ones;
#   other modes:          rows (ln integrals, dmi, sd(L | m)). The integrals are stored as their logarithm, because a
#                         selection integral below about 1e-38 would underflow to 0 in float32; ln 0 = -inf (the
#                         placeholder blob of points outside the prior) round-trips to 0.
# dmi and sd(L | m) are magnitudes of order 1, far inside the float32 range; float32 keeps them to a relative 6e-8.
def compact_blob(blob, *, integrals_constant):
    """(3, N) float64 likelihood blob -> compact float32 blob (see above)."""
    blob = np.asarray(blob, dtype=float)
    if integrals_constant:
        return blob[1:].astype(np.float32)
    with np.errstate(divide="ignore"):
        log_integrals = np.log(blob[0])
    return np.vstack([log_integrals, blob[1:]]).astype(np.float32)


class _CompactBlobLoglike:
    """Picklable dynesty log-likelihood wrapper: (logl, blob) -> (logl, compact_blob(blob))."""

    def __init__(self, func, *, integrals_constant):
        self.func = func
        self.integrals_constant = bool(integrals_constant)

    def __call__(self, theta, **kwargs):
        logl, blob = self.func(theta, **kwargs)
        return logl, compact_blob(blob, integrals_constant=self.integrals_constant)


def compact_blob_summaries(blobs, flat_idx, idx_max_weight, *, integrals_constant, completeness):
    """Per-object summaries from the stored compact blobs (n_saved, n_rows, N).

    Returns (integrals_max_w, dmi_max_w, dmi_posterior_median, dmi_posterior_sigma,
    dmi_selection_sigma_posterior_median) in float64: integrals and dmi of the highest-weight row idx_max_weight, and the
    median and half 16-84 width of dmi and the median of sd(L | m) (only with completeness) over the equal-weight rows
    flat_idx. One row of the equal-weight rows is expanded to float64 at a time.
    """
    blobs = np.asarray(blobs)
    flat_idx = np.asarray(flat_idx)
    idx_max_weight = int(idx_max_weight)
    dmi_row = 0 if integrals_constant else 1
    if integrals_constant:
        integrals_max_w = np.ones(blobs.shape[-1], dtype=float)
    else:
        integrals_max_w = np.exp(np.asarray(blobs[idx_max_weight, 0, :], dtype=float))
    dmi_max_w = np.asarray(blobs[idx_max_weight, dmi_row, :], dtype=float)
    dmi_flat = np.asarray(blobs[flat_idx, dmi_row, :], dtype=float)
    dmi_posterior_median = np.median(dmi_flat, axis=0)
    dmi_posterior_sigma = 0.5 * (
        np.percentile(dmi_flat, 84, axis=0)
        - np.percentile(dmi_flat, 16, axis=0)
    )
    del dmi_flat
    if completeness and blobs.ndim == 3 and blobs.shape[1] > dmi_row + 1:
        dmi_selection_sigma_posterior_median = np.median(
            np.asarray(blobs[flat_idx, dmi_row + 1, :], dtype=float), axis=0
        )
    else:
        dmi_selection_sigma_posterior_median = None
    return (
        integrals_max_w,
        dmi_max_w,
        dmi_posterior_median,
        dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median,
    )


# Per-quasar blobs recomputed after sampling (off by default). QVC_HUBBLE_BLOBS selects how the per-object values of the
# likelihood blob (integrals, dmi, sd(L | m)) reach the post-sampling summaries:
#   unset, empty or "stored": default, dynesty stores the compact float32 blob with every saved point (see above);
#   "recompute": dynesty stores NO blob (log-likelihood only, the same values); after sampling the float64 blob
#                function is re-evaluated, through a worker pool, once at each distinct posterior point that the
#                summaries use (the equal-weight resampled rows and the highest-weight row), and the summaries (median,
#                16/84 percentiles, highest-weight row) are reduced from those values by column chunks;
#   "verify":    stores the compact blobs as by default AND recomputes the summaries in float64, reports whether the two
#                sets agree to float32 tolerance, writes both next to the checkpoint (<checkpoint>.blobs_verify.npz) and
#                continues with the stored values (for checking the stored path on a real run).
BLOBS_MODE_STORED = "stored"
BLOBS_MODE_RECOMPUTE = "recompute"
BLOBS_MODE_VERIFY = "verify"
# Recomputed per-object rows are held in memory up to this size, above it in a temporary file next to the checkpoint.
_RECOMPUTE_IN_MEMORY_MAX_BYTES = 2 * 1024 ** 3
# Size of one column chunk (equal-weight rows x objects, float64) during the reduction.
_RECOMPUTE_CHUNK_BYTES = 256 * 1024 ** 2


def _blobs_mode_from_env():
    raw = os.environ.get("QVC_HUBBLE_BLOBS", "").strip()
    if raw in ("", BLOBS_MODE_STORED):
        return BLOBS_MODE_STORED
    if raw in (BLOBS_MODE_RECOMPUTE, BLOBS_MODE_VERIFY):
        return raw
    raise ValueError(f"QVC_HUBBLE_BLOBS must be unset, 'stored', 'recompute' or 'verify', got {raw!r}.")


class _LoglOnlyLoglike:
    """Picklable dynesty log-likelihood wrapper: (logl, blob) -> logl, unchanged (for blob=False)."""

    def __init__(self, func):
        self.func = func

    def __call__(self, theta, **kwargs):
        return self.func(theta, **kwargs)[0]


_RECOMPUTE_WORKER_STATE = {}


def _recompute_worker_init(func, kwargs):
    _RECOMPUTE_WORKER_STATE["func"] = func
    _RECOMPUTE_WORKER_STATE["kwargs"] = kwargs


def _recompute_worker_eval(item):
    k, theta = item
    func = _RECOMPUTE_WORKER_STATE["func"]
    logl, blob = func(theta, **_RECOMPUTE_WORKER_STATE["kwargs"])
    return k, logl, np.asarray(blob, dtype=float)


def _serial_recompute_iter(func, kwargs, items):
    for k, theta in items:
        logl, blob = func(theta, **kwargs)
        yield k, logl, np.asarray(blob, dtype=float)


def recompute_blob_summaries(
    samples,
    logl,
    flat_idx,
    idx_max_weight,
    *,
    loglike_func,
    logl_kwargs,
    completeness,
    num_cores=1,
    store_dir=None,
    in_memory_max_bytes=_RECOMPUTE_IN_MEMORY_MAX_BYTES,
    chunk_bytes=_RECOMPUTE_CHUNK_BYTES,
):
    """Per-object blob summaries recomputed from posterior points, without the (samples x objects) blob array.

    Returns (integrals_max_w, dmi_max_w, dmi_posterior_median, dmi_posterior_sigma,
    dmi_selection_sigma_posterior_median, info): the same arrays the stored-blob path takes from results.blob, i.e.
    integrals and dmi of the highest-weight row idx_max_weight, and the median and half 16-84 width of dmi and the
    median of sd(L | m) (row 2, only with completeness) over the equal-weight rows flat_idx.
    loglike_func(theta, **logl_kwargs) must return (logl, blob) with blob of shape (n_rows, N). With num_cores > 1 the
    evaluations run in a spawn pool that receives loglike_func and logl_kwargs once per worker.
    """
    import tempfile

    t_start = perf_counter()
    flat_idx = np.asarray(flat_idx)
    idx_max_weight = int(idx_max_weight)
    uniq, inv = np.unique(flat_idx, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    hit = int(np.searchsorted(uniq, idx_max_weight))
    if hit < uniq.size and uniq[hit] == idx_max_weight:
        eval_idx, k_max = uniq, hit
    else:
        eval_idx, k_max = np.append(uniq, idx_max_weight), int(uniq.size)
    n_eval = int(eval_idx.size)
    thetas = np.asarray(samples)[eval_idx]
    logl = np.asarray(logl)
    n_proc = max(1, int(num_cores))
    print(
        f"[blobs recompute] START {n_eval} distinct posterior points (of {flat_idx.size} equal-weight rows and the "
        f"highest-weight row) on {n_proc} process(es)",
        flush=True,
    )

    items = ((k, thetas[k]) for k in range(n_eval))
    stores = None
    tmpdir = None
    integrals_max_w = None
    logl_mismatch = []
    n_rows_needed = None
    n_obj = None
    pool = None
    try:
        if n_proc > 1:
            pool = multiprocessing.get_context("spawn").Pool(
                processes=n_proc,
                initializer=_recompute_worker_init,
                initargs=(loglike_func, logl_kwargs),
            )
            chunksize = max(1, min(16, n_eval // (4 * n_proc)))
            results_iter = pool.imap_unordered(_recompute_worker_eval, items, chunksize=chunksize)
        else:
            results_iter = _serial_recompute_iter(loglike_func, logl_kwargs, items)
        last_progress = perf_counter()
        for n_done, (k, logl_k, blob) in enumerate(results_iter, start=1):
            if stores is None:
                n_obj = int(blob.shape[-1])
                need_selection = bool(completeness and blob.ndim == 2 and blob.shape[0] >= 3)
                n_rows_needed = 2 if need_selection else 1
                nbytes = n_eval * n_obj * 8 * n_rows_needed
                if nbytes > int(in_memory_max_bytes):
                    tmpdir = tempfile.TemporaryDirectory(prefix="qvc_blobs_recompute_", dir=store_dir)
                    stores = [
                        np.lib.format.open_memmap(
                            os.path.join(tmpdir.name, f"row{r}.npy"), mode="w+", dtype=float, shape=(n_eval, n_obj)
                        )
                        for r in range(1, n_rows_needed + 1)
                    ]
                    where = f"temporary files in {tmpdir.name}"
                else:
                    stores = [np.empty((n_eval, n_obj), dtype=float) for _ in range(n_rows_needed)]
                    where = "memory"
                print(
                    f"[blobs recompute] holding {n_rows_needed} row(s) x {n_eval} points x {n_obj} objects float64 "
                    f"({nbytes / 1024 ** 3:.2f} GiB) in {where}",
                    flush=True,
                )
            if not np.isfinite(logl_k):
                raise RuntimeError(
                    f"[blobs recompute] the likelihood is not finite at posterior row {int(eval_idx[k])}; "
                    "its blob would be a placeholder."
                )
            if not (logl_k == logl[eval_idx[k]]):
                logl_mismatch.append(float(logl_k) - float(logl[eval_idx[k]]))
            for r, store in enumerate(stores, start=1):
                store[k] = blob[r]
            if k == k_max:
                integrals_max_w = np.array(blob[0], dtype=float)
            now = perf_counter()
            if n_done == n_eval or now - last_progress >= 30.0:
                print(f"[blobs recompute] {n_done}/{n_eval} points; elapsed {now - t_start:.1f} s", flush=True)
                last_progress = now
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    t_eval = perf_counter() - t_start

    dmi_store = stores[0]
    dmi_max_w = np.array(dmi_store[k_max], dtype=float)
    dmi_posterior_median = np.empty(n_obj, dtype=float)
    dmi_posterior_sigma = np.empty(n_obj, dtype=float)
    dmi_selection_sigma_posterior_median = np.empty(n_obj, dtype=float) if n_rows_needed == 2 else None
    step = max(1, int(chunk_bytes) // (8 * max(1, flat_idx.size)))
    for c0 in range(0, n_obj, step):
        c1 = min(n_obj, c0 + step)
        vals = np.asarray(dmi_store[:, c0:c1])[inv]
        dmi_posterior_median[c0:c1] = np.median(vals, axis=0)
        dmi_posterior_sigma[c0:c1] = 0.5 * (
            np.percentile(vals, 84, axis=0)
            - np.percentile(vals, 16, axis=0)
        )
        if dmi_selection_sigma_posterior_median is not None:
            sel = np.asarray(stores[1][:, c0:c1])[inv]
            dmi_selection_sigma_posterior_median[c0:c1] = np.median(sel, axis=0)
    del stores, dmi_store
    if tmpdir is not None:
        tmpdir.cleanup()
    t_total = perf_counter() - t_start
    if logl_mismatch:
        print(
            f"[blobs recompute] WARNING: {len(logl_mismatch)}/{n_eval} recomputed log-likelihoods differ from the "
            f"sampler's (max |diff| {np.max(np.abs(logl_mismatch)):.3e}); the per-object values may differ too.",
            flush=True,
        )
    else:
        print(f"[blobs recompute] all {n_eval} recomputed log-likelihoods equal the sampler's bit for bit", flush=True)
    print(
        f"[blobs recompute] DONE in {t_total:.1f} s (evaluations {t_eval:.1f} s, reduction {t_total - t_eval:.1f} s)",
        flush=True,
    )
    info = dict(n_eval=n_eval, n_logl_mismatch=len(logl_mismatch), seconds_total=t_total, seconds_evaluations=t_eval)
    return (
        integrals_max_w,
        dmi_max_w,
        dmi_posterior_median,
        dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median,
        info,
    )


_BLOB_SUMMARY_NAMES = (
    "integrals_max_w",
    "dmi_max_w",
    "dmi_posterior_median",
    "dmi_posterior_sigma",
    "dmi_selection_sigma_posterior_median",
)


# QVC_HUBBLE_BLOBS=verify: stored (float32) and recomputed (float64) summaries agree when
#   integrals_max_w:   |ln a - ln b| <= rtol * max(1, |ln b|) (the integrals are stored as float32 logarithms);
#   other summaries:   |a - b| <= rtol * (|b| + scale), scale = the largest |value| of that summary and of the dmi
#                      median (the 16-84 half width is a difference of two dmi values, so its rounding scales with dmi).
_BLOBS_VERIFY_RTOL = 1e-6


def blob_summaries_agree(name, a, b, *, dmi_scale=0.0, rtol=_BLOBS_VERIFY_RTOL):
    """Elementwise float32-tolerance agreement of one stored and one recomputed summary (see above)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return np.zeros(b.shape, dtype=bool)
    if name == "integrals_max_w":
        with np.errstate(divide="ignore"):
            la, lb = np.log(a), np.log(b)
        same_inf = np.isneginf(la) & np.isneginf(lb)
        with np.errstate(invalid="ignore"):
            close = np.abs(la - lb) <= rtol * np.maximum(1.0, np.abs(lb))
        return same_inf | close
    finite_b = np.abs(b[np.isfinite(b)])
    scale = max(float(finite_b.max(initial=0.0)), float(dmi_scale))
    return np.abs(a - b) <= rtol * (np.abs(b) + scale)


def _report_blobs_verify(checkpoint_file, *, stored, recomputed):
    """QVC_HUBBLE_BLOBS=verify: compare stored-blob and recomputed summaries, save both next to the checkpoint."""
    payload = {}
    all_agree = True
    dmi_scale = 0.0
    if recomputed[2] is not None:
        finite = np.abs(np.asarray(recomputed[2], dtype=float))
        dmi_scale = float(finite[np.isfinite(finite)].max(initial=0.0))
    for name, a, b in zip(_BLOB_SUMMARY_NAMES, stored, recomputed):
        if a is None or b is None:
            same = a is None and b is None
            print(
                f"[blobs verify] {name}: stored {'None' if a is None else 'array'}, "
                f"recomputed {'None' if b is None else 'array'} -> {'same' if same else 'DIFFERENT'}",
                flush=True,
            )
            all_agree &= same
            continue
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        agree = bool(np.all(blob_summaries_agree(name, a, b, dmi_scale=dmi_scale)))
        if a.shape == b.shape:
            diff = np.abs(a - b)
            rel = diff / np.maximum(np.abs(b), np.finfo(float).tiny)
            max_diff, max_rel = float(np.nanmax(diff, initial=0.0)), float(np.nanmax(rel, initial=0.0))
        else:
            max_diff = max_rel = np.inf
        print(
            f"[blobs verify] {name}: within float32 tolerance {agree}; max |diff| {max_diff:.3e}; "
            f"max relative diff {max_rel:.3e}",
            flush=True,
        )
        all_agree &= agree
        payload[f"stored_{name}"] = a
        payload[f"recomputed_{name}"] = b
    out = f"{checkpoint_file}.blobs_verify.npz"
    np.savez(out, all_agree=bool(all_agree), **payload)
    print(
        f"[blobs verify] all summaries within float32 tolerance: {bool(all_agree)}; both sets saved to {out}",
        flush=True,
    )
    return bool(all_agree)


def run_mcmc_pipeline(df_agn, df_agn_all, df_pantheon, _sna_L, _sna_Lower, _sna_LogdetCov,
                      *,
                      agn_pivot_context,
                      df_calibrators=None,
                      cosmo_model='Flatw0waCDM',
                      only_sna=False, only_agn=False, completeness=True, use_full_cov=True,
                      resume=False, speed="production",
                      z_range=(0.44, 3.16),
                      prefix="default",
                      checkpoint_file_override=None,
                      completeness_sim_file=DEFAULT_COMPLETENESS_SIM_FILE,
                      completeness_params_override=None,
                      completeness_mode="2d",
                      completeness_magnitude="dereddened",
                      selection_attenuation_mode="fixed-offset",
                      light_curve_uncertainty_mode="covariance",
                      N=None,
                      compare_sigma_only=False,
                      minimal_plots=False,
                      plot_completeness=False,
                      disable_ceph_dist_calibration=False,
                      use_planck_h0_prior=False,
                      use_planck_om_prior=False,
                      prior_profile=DEFAULT_PRIOR_PROFILE,
                      fixed_h0=None,
                      rng_seed=None,
                      use_alpha_lambda_term=False,
                      use_eta_sigma_term=False,
                      use_redshift_mean_term=False,
                      use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
                      use_redshift_log_f_term=False,
                      early_de_guard=False,
                      resume_replot_with_cuts=False,
                      warm_start_flat_samples=None,
                      logZ_is_approximate=False,
                      df_agn_completeness=None,
                      completeness_z_range=None,
                      bright_subsample_cut=None,
                      eiv_mode=None,
                      eiv_free_error_scale=False,
                      eiv_lf_model=None,
                      ):
    # eiv_mode None: the default (latent-lf; none for SN-only fits). "none" gives the forward likelihood.
    eiv_mode = resolve_eiv_mode(eiv_mode, only_sna=only_sna)
    eiv_active = eiv_is_active(eiv_mode)
    # Stored blobs: the integrals row is identically 1 in latent-lf and is then not stored (see compact_blob).
    integrals_constant = normalize_eiv_mode(eiv_mode) == EIV_MODE_LATENT_LF
    blobs_mode = _blobs_mode_from_env()
    if blobs_mode != BLOBS_MODE_STORED:
        print(
            f"[blobs] QVC_HUBBLE_BLOBS={blobs_mode}: "
            + (
                "dynesty stores no per-object blob; the per-object summaries are recomputed after sampling."
                if blobs_mode == BLOBS_MODE_RECOMPUTE
                else "dynesty stores the blobs and the per-object summaries are also recomputed and compared."
            )
        )
    if eiv_active and (only_sna or df_calibrators is not None):
        raise NotImplementedError(
            "--eiv-mode latent-lf requires AGN data and does not support --agn_calibrators."
        )
    if eiv_active and not completeness:
        raise ValueError(
            "--eiv-mode latent-lf needs the attenuated selection magnitude and the completeness "
            "setup (the parent LF is defined in that magnitude); do not combine it with "
            "--disable_completeness."
        )
    if eiv_active and normalize_selection_attenuation_mode(selection_attenuation_mode) != "fixed-offset":
        raise ValueError(
            "--eiv-mode latent-lf supports only --selection-attenuation-mode fixed-offset."
        )
    _LAST_EIV_POSTERIOR.clear()
    if only_sna:
        completeness = False
        plot_completeness = False
        bright_subsample_cut = None
        completeness_mode = "2d"
        completeness_magnitude = "dereddened"
        selection_attenuation_mode = "fixed-offset"
        light_curve_uncertainty_mode = "covariance"
        df_agn_completeness = None
        completeness_z_range = None
        completeness_params_override = None
    else:
        validate_completeness_mode(completeness_mode)
        if bright_subsample_cut is not None and not isinstance(
            bright_subsample_cut, (BrightSubsampleCut, GroupedBrightSubsampleCut)
        ):
            raise TypeError("bright_subsample_cut must be a (Grouped)BrightSubsampleCut or None.")
        completeness_magnitude = normalize_completeness_magnitude(
            df_agn.attrs.get("completeness_magnitude", completeness_magnitude)
        )
        selection_attenuation_mode = validate_selection_attenuation_configuration(
            df_agn,
            selection_attenuation_mode=selection_attenuation_mode,
            completeness=completeness,
            completeness_magnitude=completeness_magnitude,
            only_sna=only_sna,
        )
        light_curve_uncertainty_mode = validate_light_curve_uncertainty_configuration(
            df_agn,
            light_curve_uncertainty_mode=light_curve_uncertainty_mode,
            selection_attenuation_mode=selection_attenuation_mode,
            only_sna=only_sna,
            df_calibrators=df_calibrators,
        )
        if completeness and COMPLETENESS_MAG_COL not in df_agn.columns:
            df_agn = prepare_completeness_magnitude_columns(
                df_agn,
                completeness_magnitude,
            )
        if completeness and COMPLETENESS_MAG_COL not in df_agn_all.columns:
            df_agn_all = prepare_completeness_magnitude_columns(
                df_agn_all,
                completeness_magnitude,
            )
        if (
            completeness
            and df_agn_completeness is not None
            and COMPLETENESS_MAG_COL not in df_agn_completeness.columns
        ):
            df_agn_completeness = prepare_completeness_magnitude_columns(
                df_agn_completeness,
                completeness_magnitude,
            )
    speed = normalize_speed(speed)
    prior_profile = normalize_prior_profile(prior_profile)
    if completeness_z_range is None and completeness and df_agn_completeness is not None:
        completeness_z_range = resolve_completeness_redshift_support(
            df_agn_completeness, z_range
        )
    _fit_mode_label(only_sna, only_agn)
    use_planck_h0_prior = use_planck_h0_prior or disable_ceph_dist_calibration
    if fixed_h0 is not None and use_planck_h0_prior:
        raise ValueError(
            "fixed_h0 cannot be combined with the Planck H0 prior or "
            "distance-calibration mode."
        )
    if completeness_params_override is not None and not completeness:
        raise ValueError(
            "completeness_params_override requires completeness=True."
        )
    if only_sna:
        if agn_pivot_context is not None:
            raise ValueError("SNe-only runs must not receive AGN pivot metadata.")
    else:
        _validate_agn_pivot_context_for_reference(
            agn_pivot_context,
            df_agn,
            z_range=z_range,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            require_reference_ids=False,
        )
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
        fixed_h0=fixed_h0,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        selection_attenuation_mode=selection_attenuation_mode,
        light_curve_uncertainty_mode=light_curve_uncertainty_mode,
        pivot_rule=(
            agn_pivot_context.rule
            if agn_pivot_context is not None
            else AGN_PIVOT_RULE
        ),
        bright_subsample_cut=bright_subsample_cut,
    )
    plot_path = model_plot_path(prefix, cosmo_model, only_sna=only_sna, only_agn=only_agn)
    os.makedirs(plot_path, exist_ok=True)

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
    prior_bounds_json = canonical_prior_bounds_json(priors)
    n_standard_params = len(
        get_model_params(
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
        )[1]
    )
    if eiv_active:
        # latent-lf: no log_f; the relation and cosmology columns precede the hyperparameters
        n_standard_params = len(model_labels) - len(eiv_hyper_labels(free_error_scale=eiv_free_error_scale))
    ndim = len(model_labels)
    print(f"Running sampling with {ndim} parameters for cosmological model: {cosmo_model}")
    if resume_replot_with_cuts and not resume:
        raise ValueError("--resume_replot_with_cuts requires --resume to point at an existing posterior H5 file.")
    if resume_replot_with_cuts and only_sna:
        raise ValueError("--resume_replot_with_cuts is only supported for joint AGN Hubble fits, not --only_sna.")
    if not use_full_cov:
        print("[WARNING] use_full_cov=False: fitting with diagonal SN uncertainties instead of the full covariance matrix.")

    if use_alpha_lambda_term:
        for required_col in ("alpha_lambda", "alpha_lambda_err"):
            if required_col not in df_agn.columns:
                raise KeyError(f"--fit_alpha_lambda_term requires df_agn[{required_col!r}].")
            bad = ~np.isfinite(df_agn[required_col].to_numpy(dtype=float))
            if np.any(bad):
                raise ValueError(
                    f"--fit_alpha_lambda_term requires finite {required_col} for all AGN used in the fit; "
                    f"found {np.count_nonzero(bad)} non-finite rows."
                )
    if use_eta_sigma_term:
        for required_col in ("eta_sigma", "eta_sigma_err"):
            if required_col not in df_agn.columns:
                raise KeyError(f"--fit_eta_sigma_term requires df_agn[{required_col!r}].")
            bad = ~np.isfinite(df_agn[required_col].to_numpy(dtype=float))
            if np.any(bad):
                raise ValueError(
                    f"--fit_eta_sigma_term requires finite {required_col} for all AGN used in the fit; "
                    f"found {np.count_nonzero(bad)} non-finite rows."
                )
    if (
        use_f_agn_psf_2500_sigmoid_term
        and use_f_agn_psf_2500_flux_fraction_term
    ):
        raise ValueError(
            "The f_AGN_psf_2500 sigmoid and flux-fraction terms are "
            "mutually exclusive."
        )
    if (
        use_f_agn_psf_2500_sigmoid_term
        or use_f_agn_psf_2500_flux_fraction_term
    ):
        required_columns = (
            "f_AGN_psf_2500",
            "f_AGN_psf_2500_err",
        )
        option_name = (
            "--fit_f_agn_psf_2500_flux_fraction_term"
            if use_f_agn_psf_2500_flux_fraction_term
            else "--fit_f_agn_psf_2500_sigmoid_term"
        )
        for required_col in required_columns:
            if required_col not in df_agn.columns:
                raise KeyError(
                    f"{option_name} requires df_agn[{required_col!r}]."
                )
        f_agn = df_agn["f_AGN_psf_2500"].to_numpy(dtype=float)
        f_agn_err = df_agn["f_AGN_psf_2500_err"].to_numpy(dtype=float)
        lower_invalid = (
            f_agn <= 0.0
            if use_f_agn_psf_2500_flux_fraction_term
            else f_agn < 0.0
        )
        invalid_fraction = ~np.isfinite(f_agn) | lower_invalid | (f_agn > 1.0)
        invalid_error = ~np.isfinite(f_agn_err) | (f_agn_err < 0.0)
        if np.any(invalid_fraction):
            interval = (
                "(0, 1]"
                if use_f_agn_psf_2500_flux_fraction_term
                else "[0, 1]"
            )
            raise ValueError(
                f"{option_name} requires finite f_AGN_psf_2500 in "
                f"{interval} for every fitted AGN; found "
                f"{np.count_nonzero(invalid_fraction)} invalid row(s)."
            )
        if np.any(invalid_error):
            raise ValueError(
                f"{option_name} requires finite, "
                "nonnegative f_AGN_psf_2500_err for every fitted AGN; found "
                f"{np.count_nonzero(invalid_error)} invalid row(s)."
            )

    if df_agn_completeness is None:
        df_agn_completeness = df_agn

    if completeness and not resume_replot_with_cuts:
        if completeness_params_override is not None:
            if not isinstance(completeness_params_override, (tuple, list)) or len(
                completeness_params_override
            ) < 5:
                raise ValueError(
                    "completeness_params_override must be a completeness tuple "
                    "with at least (model, mag_grid, z_grid, dm, dz)."
                )
            completeness_params = tuple(completeness_params_override)
            print("Using caller-supplied completeness model.")
        else:
            if completeness_sim_file is None:
                completeness_area_deg2 = estimate_sky_box_area_deg2(df_agn_all)
                completeness_sim_file = generate_fresh_completeness_sim_file(
                    plot_path,
                    area_deg2=completeness_area_deg2,
                    z_range=completeness_z_range,
                    completeness_magnitude=completeness_magnitude,
                )
            print(f"Building {completeness_mode} completeness map using mock catalog: {completeness_sim_file}")
            completeness_params = _build_completeness_params(
                df_agn_completeness,
                df_agn_all,
                completeness=completeness,
                completeness_mode=completeness_mode,
                completeness_sim_file=completeness_sim_file,
                plot_path=plot_path,
                plot=plot_completeness and not compare_sigma_only,
                completeness_z_range=completeness_z_range,
                bright_subsample_cut=bright_subsample_cut,
            )
        # Bright-subsample diagnostic: the likelihood must see the hard bright
        # cut as part of the selection so the Malmquist term normalizes over
        # the truncated magnitude range.
        completeness_params = wrap_completeness_params(
            completeness_params, bright_subsample_cut
        )
        if completeness_params is not None:
            record_completeness_tail_metadata(
                (df_agn, df_agn_all, df_agn_completeness),
                completeness_params[0],
            )
        if plot_completeness and not compare_sigma_only:
            _plot_completeness_cut_audit(
                completeness_params,
                df_agn_all,
                df_agn_completeness,
                plot_path=plot_path,
                completeness_mode="2d",
                completeness_magnitude=completeness_magnitude,
            )
    else:
        completeness_params = None

    agn_model_req_params, agn_model_req_obs, agn_model_req_errs = get_agn_model_spec(
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
    )
    agn_fields = agn_model_req_params + agn_model_req_obs + agn_model_req_errs
    agn_fields += ('apparent_mag_2500', 'apparent_mag_2500_err', 'z', 'z_err', 'object_id')
    if completeness:
        agn_fields += (COMPLETENESS_MAG_COL, COMPLETENESS_MAG_ERR_COL)
        if COMPLETENESS_GROUP_COL in df_agn.columns:
            agn_fields += (COMPLETENESS_GROUP_COL,)
    if selection_attenuation_mode == "joint-posterior":
        agn_fields += (
            JOINT_DEREDDENED_MAG_DRAWS_COL,
            JOINT_ATTENUATED_MAG_DRAWS_COL,
            JOINT_POSTERIOR_VALID_COUNT_COL,
        )
    if light_curve_uncertainty_mode == "posterior-draws":
        agn_fields += (
            LIGHT_CURVE_LOG_SIGMA_DRAW_COL,
            LIGHT_CURVE_LOG_TAU_RF_DRAW_COL,
            LIGHT_CURVE_POSTERIOR_VALID_COUNT_COL,
        )
    if COMPLETENESS_FHOST_COL in df_agn.columns:
        agn_fields += (COMPLETENESS_FHOST_COL,)
    if 'alpha_lambda' in df_agn.columns:
        agn_fields += ('alpha_lambda',)
    if 'eta_sigma' in df_agn.columns:
        agn_fields += ('eta_sigma',)
    agn_data = {col: df_agn[col].values for col in agn_fields if col in df_agn.columns}
    if eiv_active:
        lf_model_for_eiv = EIV_DEFAULT_LF_MODEL if eiv_lf_model is None else eiv_lf_model
        print(
            "[EIV] latent-lf mode: parent-LF population prior from "
            f"{lf_model_for_eiv!r}; selection cancels in p(x_obs | m, z)."
        )
        if hubble_eiv_lf.EIV_TAU_Z_FIXED is None:
            print(f"[EIV] eiv_tau_z is a free parameter ({EIV_TAU_Z_ENV}=free).", flush=True)
        else:
            print(
                f"[EIV] eiv_tau_z fixed at {hubble_eiv_lf.EIV_TAU_Z_FIXED:g} "
                f"(the default is 0; {EIV_TAU_Z_ENV}=free samples it).",
                flush=True,
            )
        agn_data.update(build_eiv_lf_table(agn_data["z"], lf_model=lf_model_for_eiv))

    pantheon_fields = ['zHD', 'zHEL', 'm_b_corr', 'IS_CALIBRATOR', 'CEPH_DIST', 'MU_SH0ES_ERR_DIAG']
    pantheon_data = {col: df_pantheon[col].values for col in pantheon_fields if col in df_pantheon.columns}

    agn_calibrators_fields = ('MU_CAL', 'MU_CAL_ERR', 'AGN_IS_CALIBRATOR') + agn_fields
    if df_calibrators is None:
        agn_calibrators_data = None
    else:
        agn_calibrators_data = {col: df_calibrators[col].values for col in agn_calibrators_fields if col in df_calibrators.columns}

    checkpoint_file = (
        str(checkpoint_file_override)
        if checkpoint_file_override is not None
        else _build_checkpoint_paths(prefix, cosmo_model, only_sna=only_sna, only_agn=only_agn)["single"]
    )
    print(f"Checkpoint file: {checkpoint_file}")
    n_sne = len(pantheon_data["zHD"]) if "zHD" in pantheon_data else 0
    if only_agn:
        print(f"Starting AGN-only Hubble Fit with {len(agn_data['z'])} AGNs; SN likelihood disabled.")
    else:
        print(f"Starting Hubble Fit with {len(agn_data['z'])} AGNs and {n_sne} SNes...")

    if resume:
        print("[WARNING] Resuming from checkpoint file...")
        checkpoint_file = resolve_resume_checkpoint_path(resume, checkpoint_file)
        print(f"Resuming from default checkpoint file: {checkpoint_file}")
        #sampler = DynamicNestedSampler.restore(checkpoint_file, pool=pool)
        try:
            r = load_chains(checkpoint_file)
            stored_pivot_context = None
            if not only_sna:
                stored_pivot_context = _load_agn_pivot_context_from_checkpoint(
                    r,
                    checkpoint_file=checkpoint_file,
                    use_alpha_lambda_term=use_alpha_lambda_term,
                    use_eta_sigma_term=use_eta_sigma_term,
                    use_redshift_mean_term=use_redshift_mean_term,
                    use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                )
                _validate_agn_pivot_checkpoint_reference_provenance(
                    stored_pivot_context,
                    r,
                    checkpoint_file=checkpoint_file,
                )
            if resume_replot_with_cuts:
                r = _remap_resume_replot_checkpoint(
                    r,
                    checkpoint_file,
                    df_agn,
                    ndim,
                    expected_selection_attenuation_mode=selection_attenuation_mode,
                    expected_light_curve_uncertainty_mode=(
                        light_curve_uncertainty_mode
                    ),
                    expected_cut_tier=df_agn.attrs.get("cut_tier"),
                    expected_cut_configuration_json=df_agn.attrs.get("cut_configuration_json"),
                    expected_z_range_semantics=(
                        Z_RANGE_SEMANTICS
                        if df_agn.attrs.get("cut_configuration_json")
                        else None
                    ),
                    expected_use_f_agn_psf_2500_sigmoid_term=(
                        use_f_agn_psf_2500_sigmoid_term
                    ),
                    expected_use_f_agn_psf_2500_flux_fraction_term=(
                        use_f_agn_psf_2500_flux_fraction_term
                    ),
                    expected_use_redshift_mean_term=use_redshift_mean_term,
                    expected_prior_profile=prior_profile,
                    expected_prior_bounds_json=prior_bounds_json,
                    expected_early_de_guard=early_de_guard,
                    bright_subsample_cut=bright_subsample_cut,
                )
                print(
                    "Resume-replot with cuts: loaded posterior samples and remapped "
                    f"per-AGN arrays to {len(df_agn)} current AGN by object_id."
                )
            else:
                validate_resume_checkpoint(
                    r,
                    checkpoint_file=checkpoint_file,
                    # EIV checkpoints store only the standard columns in
                    # flat_samples (hyperparameters are kept separately).
                    ndim=n_standard_params if eiv_active else ndim,
                    n_agn=len(agn_data["z"]),
                    expected_selection_attenuation_mode=selection_attenuation_mode,
                    expected_light_curve_uncertainty_mode=(
                        light_curve_uncertainty_mode
                    ),
                    expected_cut_tier=df_agn.attrs.get("cut_tier"),
                    expected_cut_configuration_json=df_agn.attrs.get(
                        "cut_configuration_json"
                    ),
                    expected_z_range_semantics=(
                        Z_RANGE_SEMANTICS
                        if df_agn.attrs.get("cut_configuration_json")
                        else None
                    ),
                    expected_use_f_agn_psf_2500_sigmoid_term=(
                        use_f_agn_psf_2500_sigmoid_term
                    ),
                    expected_use_f_agn_psf_2500_flux_fraction_term=(
                        use_f_agn_psf_2500_flux_fraction_term
                    ),
                    expected_use_redshift_mean_term=use_redshift_mean_term,
                    expected_prior_profile=prior_profile,
                    expected_prior_bounds_json=prior_bounds_json,
                    expected_early_de_guard=early_de_guard,
                    bright_subsample_cut=bright_subsample_cut,
                    only_sna=only_sna,
                )
            if not only_sna:
                if stored_pivot_context != agn_pivot_context:
                    raise RuntimeError(
                        f"AGN checkpoint '{checkpoint_file}' pivot metadata does not "
                        "exactly match the immutable pivot context for this run."
                    )
        except Exception as exc:
            if resume_replot_with_cuts:
                raise RuntimeError(
                    f"Failed to resume/replot from checkpoint '{checkpoint_file}' with the current AGN cuts. "
                    "The checkpoint must match the current parameterization and include object_id_fit_selection "
                    f"metadata covering every current AGN. Cause: {exc}"
                ) from exc
            else:
                raise RuntimeError(
                    f"Failed to resume from checkpoint '{checkpoint_file}'. "
                    "The checkpoint appears incompatible with the current run configuration "
                    "(for example: different cosmology model, different selected AGN sample, "
                    "or an older file format). Start a fresh run or remove the stale checkpoint. "
                    f"Cause: {exc}"
                ) from exc
        flat_samples = r["flat_samples"]
        stored_eiv_mode = (
            _checkpoint_scalar_string(r["eiv_mode"], field_name="eiv_mode", checkpoint_file=checkpoint_file)
            if "eiv_mode" in r
            else EIV_MODE_NONE
        )
        if stored_eiv_mode != eiv_mode:
            raise RuntimeError(
                f"Checkpoint '{checkpoint_file}' was written with eiv_mode={stored_eiv_mode!r}; "
                f"this run uses eiv_mode={eiv_mode!r}."
            )
        if eiv_active:
            stored_free = bool(np.asarray(r.get("eiv_free_error_scale", False)).reshape(()).item())
            if stored_free != bool(eiv_free_error_scale):
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_file}' eiv_free_error_scale={stored_free} differs from this run."
                )
            # NaN = free tau_z; checkpoints without the key had no tau_z term (fixed at 0)
            stored_tau_z = float(np.asarray(r.get("eiv_tau_z_fixed", 0.0), dtype=float).reshape(()).item())
            run_tau_z = np.nan if hubble_eiv_lf.EIV_TAU_Z_FIXED is None else float(hubble_eiv_lf.EIV_TAU_Z_FIXED)
            if not (stored_tau_z == run_tau_z or (np.isnan(stored_tau_z) and np.isnan(run_tau_z))):
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_file}' eiv_tau_z_fixed={stored_tau_z:g} differs from this run "
                    f"({run_tau_z:g}; NaN = free, set with {EIV_TAU_Z_ENV})."
                )
            _LAST_EIV_POSTERIOR.update(
                checkpoint_file=str(checkpoint_file),
                hyper_labels=[
                    v.decode() if isinstance(v, bytes) else str(v)
                    for v in np.asarray(r["eiv_hyper_labels"]).reshape(-1)
                ],
                hyper_samples=np.asarray(r["eiv_hyper_samples"], dtype=float),
            )
            if _LAST_EIV_POSTERIOR["hyper_samples"].shape[0] != np.asarray(flat_samples).shape[0]:
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_file}' EIV hyperparameter samples do not match flat_samples rows."
                )
            if _LAST_EIV_POSTERIOR["hyper_labels"] != list(model_labels[n_standard_params:]):
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_file}' EIV hyperparameter labels differ from this run's."
                )
            model_labels = list(model_labels[:n_standard_params])
        dmi_max_w = r["dmi_max_w"]
        dmi_posterior_median = r.get("dmi_posterior_median", dmi_max_w)
        dmi_posterior_sigma = r["dmi_posterior_sigma"]
        dmi_selection_sigma_posterior_median = r.get("dmi_selection_sigma_posterior_median")
        if dmi_selection_sigma_posterior_median is not None:
            dmi_selection_sigma_posterior_median = np.asarray(
                dmi_selection_sigma_posterior_median,
                dtype=float,
            )
            if (
                dmi_selection_sigma_posterior_median.ndim == 0
                and not np.isfinite(dmi_selection_sigma_posterior_median)
            ):
                dmi_selection_sigma_posterior_median = None
        logZ = r["logZ"]
        logZerr = r["logZerr"]
        integrals_max_w = r["integrals_max_w"]


    if not resume:
        with multiprocessing.get_context("spawn").Pool(
            processes=num_cores
        ) as pool:            
            # use NestedSampler for precise log-evidence estimates (e.g., model selection)
            # use DynamicNestSampler for Cosmological parameter inference
            logl_kwargs = dict(
                agn_data=agn_data,
                agn_calibrators_data=agn_calibrators_data,
                pantheon_data=pantheon_data,
                _sna_L=_sna_L,
                _sna_Lower=_sna_Lower,
                _sna_LogdetCov=_sna_LogdetCov,
                cosmo_model=cosmo_model,
                z_pivot_agn=z_pivot_agn,
                agn_pivot_context=agn_pivot_context,
                completeness_params=completeness_params,
                only_sna=only_sna,
                only_agn=only_agn,
                use_full_cov=use_full_cov,
                use_planck_h0_prior=use_planck_h0_prior,
                use_planck_om_prior=use_planck_om_prior,
                prior_profile=prior_profile,
                fixed_h0=fixed_h0,
                use_ceph_dist_calibration=not disable_ceph_dist_calibration,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
                early_de_guard=early_de_guard,
                selection_attenuation_mode=selection_attenuation_mode,
                light_curve_uncertainty_mode=light_curve_uncertainty_mode,
            )
            if eiv_active:
                logl_kwargs.update(
                    eiv_mode=eiv_mode,
                    eiv_free_error_scale=bool(eiv_free_error_scale),
                )
            elif agn_calibrators_data is None or only_sna:
                # log_likelihood defaults to latent-lf: pass the forward mode explicitly
                # (log_likelihood_nearbylcs, the calibrator likelihood, is forward-only).
                logl_kwargs.update(eiv_mode=eiv_mode)
            ptform_kwargs = dict(priors=priors, model_labels=model_labels)
            loglike_func = (
                log_likelihood_nearbylcs
                if agn_calibrators_data is not None and not only_sna
                else log_likelihood
            )
            # loglike_func returns the float64 blob (used by the recompute path); the sampler stores the compact
            # float32 blob, or none with QVC_HUBBLE_BLOBS=recompute.
            sampler_loglike_func = (
                _LoglOnlyLoglike(loglike_func)
                if blobs_mode == BLOBS_MODE_RECOMPUTE
                else _CompactBlobLoglike(loglike_func, integrals_constant=integrals_constant)
            )
            # QVC_HUBBLE_SAMPLER=nss selects the nested slice sampler (qvc.hubble.hubble_nss); unset: dynesty, unchanged
            from qvc.hubble.hubble_nss import sampler_class_from_env
            sampler = sampler_class_from_env(DynamicNestedSampler)(
                sampler_loglike_func,
                prior_transform_dynesty,
                ndim,
                logl_kwargs=logl_kwargs,
                ptform_kwargs=ptform_kwargs,
                update_interval=10*ndim,
                bound='multi',
                sample='rwalk',
                pool=pool,
                queue_size=num_cores,
                rstate=np.random.default_rng(rng_seed),
                blob=(blobs_mode != BLOBS_MODE_RECOMPUTE)
            )
            warm_start = warm_start_flat_samples is not None
            speed_settings = get_dynesty_speed_settings(speed, ndim, warm_start=warm_start)
            live_points = None
            if warm_start:
                print(
                    "[Warning] Starting warm-start sigma-clipped top-up run "
                    f"with {speed!r} settings: {speed_settings}"
                )
                live_points = build_warm_start_live_points(
                    warm_start_flat_samples,
                    priors=priors,
                    model_labels=model_labels,
                    nlive=speed_settings["nlive_init"],
                    loglike_func=sampler_loglike_func,
                    logl_kwargs=logl_kwargs,
                )
            else:
                print(f"Starting {speed} run with settings: {speed_settings}")
            sampler.run_nested(
                print_progress=True,
                dlogz_init=speed_settings["dlogz_init"],
                n_effective=speed_settings["n_effective"],
                nlive_init=speed_settings["nlive_init"],
                nlive_batch=speed_settings["nlive_batch"],
                live_points=live_points,
            )


        results = sampler.results
        if compare_sigma_only or eiv_active:
            print("Skipping dynesty plot generation.")
        else:
            print("Plotting full dynesty corner...")
            plot_dynesty(
                sampler.results,
                cosmo_model,
                plot_path,
                only_sna=only_sna,
                only_agn=only_agn,
                speed=speed,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
            )
        logZ, logZerr = results.logz[-1], results.logzerr[-1]
        print(f"\nBayesian evidence logZ = {logZ:.2f} ± {logZerr:.2f}")
        if logZerr > 1:
            print("Warning: logZ error is large, consider increasing nlive or maxiter.")
        
        # --- pull arrays from results ---
        samples = results.samples                               # (nsamp, ndim)
        logl    = results.logl                                  # (nsamp,)
        weights = np.exp(results.logwt - results.logz[-1])      # (nsamp,)
        blobs   = results.blob if blobs_mode != BLOBS_MODE_RECOMPUTE else None  # (nsamp, nobj) if blob=True

        # Keep equal-weight resampling
        idx = np.arange(weights.size)
        if rng_seed is None:
            flat_idx = dyfunc.resample_equal(idx, weights)
        else:
            flat_idx = dyfunc.resample_equal(
                idx,
                weights,
                rstate=np.random.default_rng(int(rng_seed) + 1),
            )
        flat_samples = samples[flat_idx]
        eiv_hyper_labels_run = list(model_labels[n_standard_params:])
        eiv_hyper_samples = flat_samples[:, n_standard_params:]
        if eiv_active:
            # Downstream code sees the standard parameterization; the latent-lf
            # hyperparameters are stored separately in the checkpoint.
            print("\n[EIV] latent-lf hyperparameters (median, 16-84%):")
            for j, label in enumerate(eiv_hyper_labels_run):
                q16, q50, q84 = np.percentile(eiv_hyper_samples[:, j], [16, 50, 84])
                print(f"  {label}: {q50:.4f} (+{q84 - q50:.4f} / -{q50 - q16:.4f})")
            flat_samples = flat_samples[:, :n_standard_params]
            model_labels = list(model_labels[:n_standard_params])
            _LAST_EIV_POSTERIOR.update(
                checkpoint_file=str(checkpoint_file),
                hyper_labels=list(eiv_hyper_labels_run),
                hyper_samples=np.asarray(eiv_hyper_samples, dtype=float),
            )

        # if only_sna:
        #     return None, flat_samples, model_labels, None, logZ, logZerr

        # --- safety checks ---
        if blobs is None and blobs_mode != BLOBS_MODE_RECOMPUTE:
            raise RuntimeError("results.blobs is None. Did you run with blob=True and return (logl, blob)?")
    
        # ===== Highest posterior weight (MAP-ish) sample =====
        idx_max_weight = np.argmax(weights)
        if blobs_mode != BLOBS_MODE_STORED:
            recomputed_blob_summaries = recompute_blob_summaries(
                samples,
                logl,
                flat_idx,
                idx_max_weight,
                loglike_func=loglike_func,
                logl_kwargs=logl_kwargs,
                completeness=completeness,
                num_cores=num_cores,
                store_dir=os.path.dirname(os.path.abspath(checkpoint_file)),
            )
        if blobs_mode == BLOBS_MODE_RECOMPUTE:
            (
                integrals_max_w,
                dmi_max_w,
                dmi_posterior_median,
                dmi_posterior_sigma,
                dmi_selection_sigma_posterior_median,
                _,
            ) = recomputed_blob_summaries
        else:
            (
                integrals_max_w,
                dmi_max_w,
                dmi_posterior_median,
                dmi_posterior_sigma,
                dmi_selection_sigma_posterior_median,
            ) = compact_blob_summaries(
                blobs,
                flat_idx,
                idx_max_weight,
                integrals_constant=integrals_constant,
                completeness=completeness,
            )
        
        print("\nHighest-weight (posterior) sample:")
        print("  idx:", idx_max_weight)
        print("  logl:", float(logl[idx_max_weight]))
        print("  weight:", float(weights[idx_max_weight]))
        print("  (preview) integrals[:10]:", integrals_max_w[:10])

        # Optional: median params from equal-weight posterior
        median_samples = np.median(flat_samples, axis=0)
        print("\nMedian parameters (equal-weight posterior):")
        print(median_samples)
        # Stats
        neff = (weights.sum()**2) / (weights**2).sum()
        print("\nDynesty results stats:")
        print("  samples shape:", samples.shape)
        print("  blobs shape:", None if blobs is None else blobs.shape)
        print("  weights max:", float(weights.max()))
        print("  effective samples (ESS):", float(neff))
        print("  resampled samples shape:", flat_samples.shape)
        if blobs_mode == BLOBS_MODE_VERIFY:
            _report_blobs_verify(
                checkpoint_file,
                stored=(
                    integrals_max_w,
                    dmi_max_w,
                    dmi_posterior_median,
                    dmi_posterior_sigma,
                    dmi_selection_sigma_posterior_median,
                ),
                recomputed=recomputed_blob_summaries[:5],
            )
        
        median_params = dict(zip(model_labels, median_samples))
        if "log_f" in median_params:  # the latent-lf EIV likelihood has no magnitude scatter
            print("1 sigma scatter on HD (magnitudes)")
            sigma_intrinsic = float(
                np.exp(
                    evaluate_log_f(
                        median_params,
                        np.array([z_pivot_agn]),
                        z_pivot=z_pivot_agn,
                        use_redshift_log_f_term=use_redshift_log_f_term,
                    )[0]
                )
            )
            print("  sigma_intrinsic(z_pivot):", sigma_intrinsic)

        print("Debias correction summary:")
        print("  median |dmi_max_w|:", float(np.nanmedian(np.abs(dmi_max_w))))
        print("  median |dmi_posterior_median|:", float(np.nanmedian(np.abs(dmi_posterior_median))))
        print("  median sigma_dmi:", float(np.nanmedian(dmi_posterior_sigma)))
        if dmi_selection_sigma_posterior_median is not None:
            print(
                "  median sigma_sel:",
                float(np.nanmedian(dmi_selection_sigma_posterior_median)),
            )

        checkpoint_payload = dict(
            run_tag=run_tag,
            bright_subsample_json=(
                "" if bright_subsample_cut is None else bright_subsample_cut.to_json()
            ),
            flat_samples=flat_samples,
            model_labels=np.asarray(model_labels, dtype=str),
            prior_profile=prior_profile,
            prior_bounds_json=prior_bounds_json,
            early_de_guard=bool(early_de_guard),
            fixed_h0=np.nan if fixed_h0 is None else float(fixed_h0),
            rng_seed=-1 if rng_seed is None else int(rng_seed),
            dmi_max_w=dmi_max_w,
            dmi_posterior_median=dmi_posterior_median,
            dmi_posterior_sigma=dmi_posterior_sigma,
            dmi_selection_sigma_posterior_median=dmi_selection_sigma_posterior_median,
            object_id_fit_selection=df_agn["object_id"].astype(str).to_numpy(),
            sigma_clip_pass_stage="single",
            logZ=logZ,
            logZerr=logZerr,
            logZ_is_approximate=bool(logZ_is_approximate),
            integrals_max_w=integrals_max_w,
            cut_tier=str(df_agn.attrs.get("cut_tier", "")),
            cut_configuration_json=str(df_agn.attrs.get("cut_configuration_json", "")),
            z_range_semantics=Z_RANGE_SEMANTICS,
            selection_attenuation_mode=selection_attenuation_mode,
            light_curve_uncertainty_mode=light_curve_uncertainty_mode,
            use_f_agn_psf_2500_sigmoid_term=bool(
                use_f_agn_psf_2500_sigmoid_term
            ),
            use_redshift_mean_term=bool(use_redshift_mean_term),
            use_f_agn_psf_2500_flux_fraction_term=bool(
                use_f_agn_psf_2500_flux_fraction_term
            ),
        )
        if completeness:
            # Re-evaluate the highest-weight point so the persisted tail audit
            # corresponds to the same sample as integrals_max_w and dmi_max_w.
            loglike_func(samples[idx_max_weight], **logl_kwargs)
            selection_components = getattr(
                completeness_params[0], "_last_selection_components", {}
            )
            warn_if_selection_tails_dominate(selection_components)
            for region, diagnostics in selection_components.items():
                for quantity, values in diagnostics.items():
                    checkpoint_payload[
                        f"completeness_{region}_{quantity}"
                    ] = np.asarray(values, dtype=float)
            checkpoint_payload.update(
                completeness_checkpoint_metadata(
                    completeness_sim_file,
                    magnitude_support_mode=df_agn.attrs.get(
                        "completeness_magnitude_support_mode", "hard-cut"
                    ),
                    completeness_model=completeness_params[0],
                )
            )
        if not only_sna:
            checkpoint_payload.update(
                _agn_pivot_checkpoint_payload(agn_pivot_context)
            )
        if completeness:
            # Provenance of the per-target-selection completeness maps.
            grouped_cut = isinstance(bright_subsample_cut, GroupedBrightSubsampleCut)
            checkpoint_payload["completeness_map_groups"] = (
                bright_subsample_cut.group_mode if grouped_cut else "single"
            )
            if grouped_cut:
                checkpoint_payload["completeness_map_group_names"] = np.asarray(
                    bright_subsample_cut.groups, dtype=str
                )
                checkpoint_payload["completeness_map_group_rule"] = bright_subsample_cut.group_rule
                checkpoint_payload["completeness_group_index_fit_selection"] = (
                    df_agn[COMPLETENESS_GROUP_COL].to_numpy(dtype=np.int64)
                )
        if eiv_active:
            checkpoint_payload.update(
                eiv_mode=eiv_mode,
                eiv_free_error_scale=bool(eiv_free_error_scale),
                eiv_tau_z_fixed=(
                    np.nan if hubble_eiv_lf.EIV_TAU_Z_FIXED is None else float(hubble_eiv_lf.EIV_TAU_Z_FIXED)
                ),
                eiv_hyper_labels=np.asarray(eiv_hyper_labels_run, dtype=str),
                eiv_hyper_samples=np.asarray(eiv_hyper_samples, dtype=float),
                eiv_full_prior_bounds_json=prior_bounds_json,
                eiv_log_evidence_note=(
                    "logZ is for ln p(x_obs | m, z): not comparable with "
                    "eiv_mode=none runs"
                ),
            )
        checkpoint_payload.update(getattr(sampler, "checkpoint_extra", {}))  # nss: sampler summary; dynesty: none
        save_chains(checkpoint_file, **checkpoint_payload)

        # Bin dmi in redshift
        # Interpolate dmi vs redshift for smooth plotting or further analysis (no binning)
        #dmi_interp = interp1d(z, dmi_max_w)
    debias_magnitude = (
        df_agn[COMPLETENESS_MAG_COL]
        if completeness
        else df_agn["apparent_mag_2500"]
    )
    dm_interp = make_dm_function(
        debias_magnitude.values,
        df_agn['z'].values,
        dmi_posterior_median,
        f_host_2500_psf=df_agn[COMPLETENESS_FHOST_COL].values if COMPLETENESS_FHOST_COL in df_agn.columns else None,
        alpha_lambda=df_agn["alpha_lambda"].values if "alpha_lambda" in df_agn.columns else None,
    )
    dmi_selection_sigma_interp = None
    if dmi_selection_sigma_posterior_median is not None:
        dmi_selection_sigma_interp = make_dm_function(
            df_agn[COMPLETENESS_MAG_COL].values,
            df_agn['z'].values,
            dmi_selection_sigma_posterior_median,
            f_host_2500_psf=df_agn[COMPLETENESS_FHOST_COL].values if COMPLETENESS_FHOST_COL in df_agn.columns else None,
            alpha_lambda=df_agn["alpha_lambda"].values if "alpha_lambda" in df_agn.columns else None,
        )

    if not plot_completeness or compare_sigma_only or not completeness:
        print("Skipping completeness diagnostics plots (enable --plot-completeness).")
    else:
        print("Plotting completeness diagnostics...")
        plot_completeness_diagnostics(
            dmi_posterior_median,
            agn_data['z'],
            agn_data[COMPLETENESS_MAG_COL] if completeness else agn_data["apparent_mag_2500"],
            integrals_max_w,
            plot_path=plot_path,
            z_range=z_range,
        )

    return (
        flat_samples,
        model_labels,
        dm_interp,
        dmi_selection_sigma_interp,
        logZ,
        logZerr,
        dmi_posterior_median,
        dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median,
    )


def print_debiased_fit_quality(summary, *, cosmo_model, prefix):
    """Present the existing debiased-plot statistics without recomputing them."""
    if not summary:
        return
    from rich import box
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    def number(value, *, signed=False, decimals=3):
        if value is None or not np.isfinite(value):
            return "unavailable"
        return format(value, f"{'+' if signed else ''}.{decimals}f")

    console = Console()
    console.print()
    console.print("Debiased Hubble fit quality", style="bold")
    console.print(Text(f"Run: {prefix}"))
    console.print(Text(f"Model: {cosmo_model}"))
    table = Table(box=box.ROUNDED, border_style="dim", show_header=True,
                  header_style="bold", expand=False)
    table.add_column("Quantity", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Units / interpretation")
    lo, hi = summary["z_range"]
    table.add_row("Fitted AGNs", f"{summary['n_fit']:,}", "objects")
    table.add_row("Fitting redshift range", f"{number(lo)} – {number(hi)}", "z")
    table.add_row("Valid selected widths", f"{summary['n_selected']:,}",
                  "objects", end_section=True)
    table.add_row("Residual RMS", number(summary["residual_rms"]), "mag")
    for label, value in zip(("full", "data only", "selected"), summary["median_sigmas"]):
        table.add_row(f"Median σ: {label}", number(value), "mag")
    table.add_section()
    for label, key in (("full", "chi2_full"), ("data only", "chi2_data_only"),
                       ("selected", "chi2_selected")):
        table.add_row(f"Reduced χ²: {label}", number(summary[key]),
                      "individual AGNs")
    table.add_section()
    trend = summary.get("redshift_trend") or {}
    slope = number(trend.get("slope_mag_per_dex"), signed=True)
    error = number(trend.get("slope_err_mag_per_dex"))
    slope_value = f"{slope} ± {error}" if "unavailable" not in (slope, error) else "unavailable"
    table.add_row("Selection-weighted γ_z", slope_value, "mag / dex in log₁₀(1+z)")
    table.add_row("Trend significance",
                  number(trend.get("slope_significance_sigma"), signed=True, decimals=2), "σ (signed)")
    table.add_row("Trend Δχ²", number(trend.get("delta_chi2")), "vs. constant residual")
    console.print(table)
    console.print("Selected = selection-conditioned uncertainty.", style="dim")


EIV_SKIPPED_FORWARD_PRODUCTS = (
    "completeness replay of the forward-model debias (dmi, sigma_dmi, sigma_sel)",
    "plot_completeness_diagnostics (forward-model dmi panels)",
    "forward-model Hubble diagrams, residual CSV and error budget (plot_hubble)",
    "forward-model L2500/M2500 predicted-vs-actual (the latent-lf versions are written instead), sigma-tau and residual "
    "diagnostics built on forward-model errors and dmi",
    "alpha_OX residual panels and debias-impact / redshift-bin summaries",
)


def _run_single_eiv_plots(
    flat_samples,
    model_labels,
    df_plot,
    *,
    plot_path,
    cosmo_model,
    agn_pivot_context,
    eiv_lf_model,
    dm_interp,
    logZ,
    logZerr,
    age,
    age_err,
    speed,
    only_agn,
    z_pivot_sna,
    z_pivot_agn,
    df_pantheon=None,
):
    """Hubble-diagram products of a --eiv-mode latent-lf run (EIV model only).

    For joint SN + AGN fits (M0_sn in the parameter vector) the curves are drawn
    as fitted, without shifting to the AGN median, and the SNe are overplotted.
    The residual-driver diagnostics (hubble_eiv_drivers) go to <plot_path>/diagnostics.
    """
    from qvc.hubble.hubble_eiv_plots import eiv_posterior_hubble_products, write_eiv_hubble_products

    if not _LAST_EIV_POSTERIOR:
        raise RuntimeError("EIV plotting needs the latent-lf hyperparameter samples of this run.")
    for item in EIV_SKIPPED_FORWARD_PRODUCTS:
        print(f"[EIV] Skipping {item}: it has no meaning for --eiv-mode latent-lf.")
    print(
        "[EIV] Building Hubble-diagram products from the latent-lf model "
        f"(hyperparameters from {_LAST_EIV_POSTERIOR['checkpoint_file']})."
    )
    products = eiv_posterior_hubble_products(
        flat_samples,
        model_labels,
        _LAST_EIV_POSTERIOR["hyper_samples"],
        _LAST_EIV_POSTERIOR["hyper_labels"],
        df_plot,
        cosmo_model=cosmo_model,
        pivots=agn_pivot_context.values,
        lf_model=eiv_lf_model,
    )
    fit_mask = df_plot["is_fit_selection"].to_numpy(dtype=bool)
    n_params = len(model_labels) + len(_LAST_EIV_POSTERIOR["hyper_labels"])
    joint = "M0_sn" in model_labels
    sn_points = None
    if joint and df_pantheon is not None and len(df_pantheon):
        m0_sn = float(np.median(np.asarray(flat_samples)[:, list(model_labels).index("M0_sn")]))
        sn_sel = np.asarray(df_pantheon["zHD"], dtype=float) > 0.01
        sn_points = (
            np.asarray(df_pantheon["zHD"], dtype=float)[sn_sel],
            np.asarray(df_pantheon["m_b_corr"], dtype=float)[sn_sel] - m0_sn,
            np.asarray(df_pantheon["MU_SH0ES_ERR_DIAG"], dtype=float)[sn_sel],
        )
    run_label = f"{'AGN + SN' if joint else 'AGN only'}, EIV latent-lf, {'/'.join(Path(plot_path).parts[-2:])}"
    csv_path, summary, _tables = write_eiv_hubble_products(
        products, df_plot, fit_mask, plot_path, n_params=n_params,
        label="EIV latent-lf joint SN+AGN" if joint else "EIV latent-lf",
        shift_to_agn_scale=not joint, sn_points=sn_points,
        run_label=run_label,
    )
    print(f"[EIV] Wrote {csv_path}, hubble_diagram_eiv, the L2500 and binned M2500 figures (inversion and predictor) in {plot_path}")
    for key, value in summary.items():
        print(f"[EIV]   {key}: {value}")
    # residual-driver diagnostics (least squares on the posterior-median products, not likelihood fits);
    # a failure here must not lose the fit's other products
    diagnostics_path = os.path.join(plot_path, "diagnostics")
    try:
        from qvc.hubble.hubble_eiv_drivers import write_eiv_residual_driver_figures

        drivers = write_eiv_residual_driver_figures(products, df_plot, fit_mask, diagnostics_path, title=run_label)
        print(f"[EIV] Wrote the residual-driver diagnostics {[os.path.basename(f) for f in drivers['files']]} in {diagnostics_path}")
        for key, reason in drivers["skipped"].items():
            print(f"[EIV]   residual-driver candidate {key} skipped: {reason}")
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"[EIV] WARNING: residual-driver diagnostics failed: {exc!r}")
    plot_cosmo_corner(None, flat_samples, cosmo_model, z_pivot_sna, z_pivot_agn, show=False,
                      plot_path=plot_path, speed=speed, gauss_sigma=1.5, kde_bw_scale=1.5,
                      include_alpha_beta=True, only_agn=only_agn, model_labels=model_labels)
    debiased_residuals = products["resid"]
    return flat_samples, model_labels, dm_interp, logZ, logZerr, debiased_residuals, age, age_err


def run_single(df_agn, df_agn_all, df_pantheon, _sna_L, _sna_Lower, _sna_LogdetCov, 
               cosmo_model, completeness=True, use_full_cov=True, 
               N=None, resume=False, only_sna=False, only_agn=False, speed="production", 
               cosmo_model_joint_samples={}, cosmo_model_sna_samples={},
               verbose=True,
               z_range=(0.44, 3.16),
               skip_plots=False, residuals_sigma_clip=None, df_calibrators=None,
               disable_sigma_clip_pass=False, sigma_clip_threshold=3.0,
               resume_stage="both",
               sigma_clip_second_pass_mode="warm",
               prefix="default", uniform_redshift_distribution=False,
               completeness_sim_file=DEFAULT_COMPLETENESS_SIM_FILE,
               completeness_mode="2d",
               completeness_magnitude="dereddened",
               completeness_lf_model="shen",
               selection_attenuation_mode="fixed-offset",
               light_curve_uncertainty_mode="covariance",
               compare_sigma_only=False,
               minimal_plots=False,
               plot_completeness=False,
               disable_ceph_dist_calibration=False,
               use_planck_h0_prior=False,
               use_planck_om_prior=False,
               prior_profile=DEFAULT_PRIOR_PROFILE,
               use_alpha_lambda_term=False,
               use_eta_sigma_term=False,
               use_redshift_mean_term=False,
               use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
               use_redshift_log_f_term=False,
               early_de_guard=False,
               resume_replot_with_cuts=False,
               agn_pivot_context=None,
               df_agn_completeness_parent=None,
               bright_subsample_cut=None,
               bright_subsample_plot_data=None,
               skip_debiased_residual_plot=False,
               agn_xray_counts=None,
               eiv_mode=None,
               eiv_free_error_scale=False,
               eiv_lf_model=None):
    # eiv_mode None: the default (latent-lf; none for SN-only fits). "none" gives the forward likelihood.
    eiv_mode = resolve_eiv_mode(eiv_mode, only_sna=only_sna)
    if eiv_lf_model is None:
        eiv_lf_model = completeness_lf_model
    if only_sna:
        completeness = False
        plot_completeness = False
        bright_subsample_cut = None
        completeness_mode = "2d"
        completeness_magnitude = "dereddened"
        selection_attenuation_mode = "fixed-offset"
        light_curve_uncertainty_mode = "covariance"
        completeness_lf_model = "shen"
        df_agn_completeness_parent = None
        completeness_z_range = None
    else:
        validate_completeness_mode(completeness_mode)
        if bright_subsample_cut is not None and not isinstance(
            bright_subsample_cut, (BrightSubsampleCut, GroupedBrightSubsampleCut)
        ):
            raise TypeError("bright_subsample_cut must be a (Grouped)BrightSubsampleCut or None.")
        completeness_magnitude = normalize_completeness_magnitude(
            completeness_magnitude
        )
        completeness_lf_model = str(completeness_lf_model).strip().lower().replace("-", "_")
        if completeness_lf_model not in COMPLETENESS_LF_MODELS:
            raise ValueError(
                f"Unknown completeness LF model {completeness_lf_model!r}; "
                f"expected one of {COMPLETENESS_LF_MODELS}."
            )
        shen_lf_mode = (
            normalize_shen_lf_mode(
                os.environ.get(SHEN_LF_MODE_ENV, SHEN_DEFAULT_LF_MODE)
            )
            if completeness_lf_model == "shen"
            else None
        )
        expected_magnitude = (
            shen_lf_expected_completeness_magnitude(shen_lf_mode)
            if shen_lf_mode is not None
            else "attenuated"
        )
        if (
            completeness_magnitude != expected_magnitude
            and shen_lf_mode != SHEN_DEFAULT_LF_MODE
        ):
            if shen_lf_mode is None:
                raise ValueError(
                    "Empirical Type-1 completeness LFs require "
                    "completeness_magnitude='attenuated'."
                )
            raise ValueError(
                f"Completeness LF {completeness_lf_model!r}"
                + (
                    f"/{shen_lf_mode!s}" if shen_lf_mode is not None else ""
                )
                + f" requires completeness_magnitude={expected_magnitude!r}."
            )
        df_agn = prepare_completeness_magnitude_columns(
            df_agn,
            completeness_magnitude,
        )
        df_agn_all = prepare_completeness_magnitude_columns(
            df_agn_all,
            completeness_magnitude,
        )
        selection_attenuation_mode = validate_selection_attenuation_configuration(
            df_agn,
            selection_attenuation_mode=selection_attenuation_mode,
            completeness=completeness,
            completeness_magnitude=completeness_magnitude,
            only_sna=only_sna,
        )
        light_curve_uncertainty_mode = validate_light_curve_uncertainty_configuration(
            df_agn,
            light_curve_uncertainty_mode=light_curve_uncertainty_mode,
            selection_attenuation_mode=selection_attenuation_mode,
            only_sna=only_sna,
            df_calibrators=df_calibrators,
        )
        if df_agn_completeness_parent is None:
            df_agn_completeness_parent = df_agn.copy()
        else:
            df_agn_completeness_parent = prepare_completeness_magnitude_columns(
                df_agn_completeness_parent,
                completeness_magnitude,
            )
        completeness_z_range = (
            resolve_completeness_redshift_support(
                df_agn_completeness_parent, z_range
            )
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
    speed = normalize_speed(speed)
    prior_profile = normalize_prior_profile(prior_profile)
    _fit_mode_label(only_sna, only_agn)
    use_planck_h0_prior = use_planck_h0_prior or disable_ceph_dist_calibration
    sigma_clip_second_pass_mode = normalize_sigma_clip_second_pass_mode(sigma_clip_second_pass_mode)
    # QVC_HUBBLE_SAMPLER=nss has no warm start: refuse a warm second pass before anything runs
    from qvc.hubble.hubble_nss import check_sigma_clip_second_pass
    check_sigma_clip_second_pass(
        not (disable_sigma_clip_pass or resume_replot_with_cuts or only_sna), sigma_clip_second_pass_mode
    )
    plot_path = model_plot_path(prefix, cosmo_model, only_sna=only_sna, only_agn=only_agn)
    os.makedirs(plot_path, exist_ok=True)
    print(f"Saving plots to ", plot_path)
    if bright_subsample_cut is not None:
        completeness_plot_path = Path(plot_path) / "completeness"
        completeness_plot_path.mkdir(parents=True, exist_ok=True)
        if bright_subsample_plot_data is not None:
            bright_subsample_plot_data.write(
                bright_subsample_cut, plot_path=plot_path, z_range=z_range,
                completeness_magnitude=completeness_magnitude,
                plot=plot_completeness and not skip_plots and not compare_sigma_only,
            )
        else:
            bright_subsample_cut.summary_frame().to_csv(
                completeness_plot_path / "bright_subsample_thresholds.csv", index=False
            )
        print(
            "Bright-subsample diagnostic: fitting only objects at least "
            f"{bright_subsample_cut.margin:g} mag brighter than the completeness >= "
            f"{bright_subsample_cut.completeness_min:g} limit; the likelihood treats "
            "the cut as a hard selection."
        )
    if completeness:
        print(
            "Completeness magnitude: "
            f"{completeness_magnitude} "
            f"({df_agn.attrs['completeness_magnitude_source']})."
        )
        if completeness_sim_file is None:
            if resume_replot_with_cuts:
                print("Completeness diagnostics enabled with a freshly generated mock catalog.")
            else:
                print("Completeness enabled with a freshly generated mock catalog.")
            completeness_area_deg2 = estimate_sky_box_area_deg2(df_agn_all)
            completeness_sim_file = generate_fresh_completeness_sim_file(
                plot_path,
                area_deg2=completeness_area_deg2,
                z_range=completeness_z_range,
                completeness_magnitude=completeness_magnitude,
                lf_model=completeness_lf_model,
            )
        else:
            print(f"Completeness enabled with mock catalog file: {completeness_sim_file}")

    disable_sigma_clip_pass = bool(disable_sigma_clip_pass)
    if resume_replot_with_cuts:
        if not resume:
            raise ValueError("resume_replot_with_cuts=True requires resume to point at an existing posterior H5 file.")
        if not disable_sigma_clip_pass and not only_sna:
            print(
                "[INFO] resume_replot_with_cuts=True: bypassing the internal two-pass "
                "sigma-clipping refit and regenerating plots for the current cut sample."
            )
        disable_sigma_clip_pass = True
    apply_two_pass_sigma_clip = (not disable_sigma_clip_pass) and (not only_sna)
    if apply_two_pass_sigma_clip and skip_plots:
        raise ValueError("Two-pass sigma clipping requires skip_plots=False so Hubble residuals can be computed.")
    if apply_two_pass_sigma_clip and uniform_redshift_distribution:
        raise ValueError(
            "Two-pass sigma clipping does not support uniform_redshift_distribution=True "
            "because fit rows are resampled with replacement."
        )
    resume_stage = _normalize_resume_stage(resume_stage)
    if not apply_two_pass_sigma_clip and resume_stage != "both":
        print(
            f"[INFO] Ignoring resume_stage={resume_stage!r} because two-pass sigma clipping is disabled."
        )

    checkpoint_paths = _build_checkpoint_paths(
        prefix,
        cosmo_model,
        only_sna=only_sna,
        only_agn=only_agn,
    )
    if isinstance(resume, ResumeIfExists):
        resume = _resolve_resume_if_available(
            resume,
            checkpoint_paths=checkpoint_paths,
            resume_stage=resume_stage,
            apply_two_pass=apply_two_pass_sigma_clip,
        ) or False
        if resume_replot_with_cuts and not resume:
            raise ValueError(
                "--resume_replot_with_cuts requires an existing checkpoint; "
                "--resume-if-exists did not find one."
            )

    df_agn_full_sample_preclip = df_agn.copy()
    df_agn_pass2_plot_sample = df_agn_full_sample_preclip.copy()
    if resume_replot_with_cuts:
        if uniform_redshift_distribution:
            raise ValueError("--resume_replot_with_cuts does not support uniform_redshift_distribution=True.")
        if N is not None:
            print(
                "[INFO] --resume_replot_with_cuts uses the current cuts for the fit/debias "
                "selection; N is ignored for the resumed fit selection."
            )
        print(
            "[INFO] --resume_replot_with_cuts will use the checkpoint object_id list "
            "only to remap and validate saved per-AGN debias arrays."
        )
        df_agn_pass2_fit_selection = _select_agn_fit_selection(
            df_agn_pass2_plot_sample,
            z_range=z_range,
            N=None,
            uniform_redshift_distribution=False,
        )
    else:
        df_agn_pass2_fit_selection = _select_agn_fit_selection(
            df_agn_pass2_plot_sample,
            z_range=z_range,
            N=N,
            uniform_redshift_distribution=uniform_redshift_distribution,
        )
    pass1_diagnostics_df = None
    keep_mask_full = None
    pass1_checkpoint_file = checkpoint_paths["pass1"]
    pass2_checkpoint_file = checkpoint_paths["pass2"]
    single_checkpoint_file = checkpoint_paths["single"]
    initial_agn_fit_selection = df_agn_pass2_fit_selection.copy()

    if only_sna:
        if agn_pivot_context is not None:
            raise ValueError("SNe-only runs must not receive an AGN pivot context.")
    elif resume:
        if apply_two_pass_sigma_clip:
            pivot_checkpoint_file = _resolve_two_pass_resume_checkpoint(
                resume,
                resume_stage,
                checkpoint_paths,
            )
        else:
            pivot_checkpoint_file = resolve_resume_checkpoint_path(
                resume,
                single_checkpoint_file,
            )
        pivot_checkpoint_results = load_chains(pivot_checkpoint_file)
        stored_pivot_context = _load_agn_pivot_context_from_checkpoint(
            pivot_checkpoint_results,
            checkpoint_file=pivot_checkpoint_file,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        )
        _validate_agn_pivot_checkpoint_reference_provenance(
            stored_pivot_context,
            pivot_checkpoint_results,
            checkpoint_file=pivot_checkpoint_file,
        )
        if agn_pivot_context is None:
            agn_pivot_context = stored_pivot_context
        elif agn_pivot_context != stored_pivot_context:
            raise RuntimeError(
                f"AGN checkpoint '{pivot_checkpoint_file}' does not share the "
                "same immutable pivot context as the other cosmology runs."
            )
        _validate_agn_pivot_context_for_reference(
            agn_pivot_context,
            initial_agn_fit_selection,
            z_range=z_range,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            require_reference_ids=not resume_replot_with_cuts,
        )
    else:
        if agn_pivot_context is None:
            agn_pivot_context = build_agn_pivot_context(
                initial_agn_fit_selection,
                z_range,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            )
        _validate_agn_pivot_context_for_reference(
            agn_pivot_context,
            initial_agn_fit_selection,
            z_range=z_range,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            require_reference_ids=True,
        )
    direct_completeness_params = None

    def _get_direct_completeness_params():
        nonlocal direct_completeness_params
        if not completeness:
            return None
        if direct_completeness_params is None:
            direct_completeness_params = wrap_completeness_params(
                _build_completeness_params(
                    df_agn_completeness_parent,
                    df_agn_all,
                    completeness=completeness,
                    completeness_mode=completeness_mode,
                    completeness_sim_file=completeness_sim_file,
                    plot_path=plot_path,
                    plot=False,
                    completeness_z_range=completeness_z_range,
                    bright_subsample_cut=bright_subsample_cut,
                ),
                bright_subsample_cut,
            )
        return direct_completeness_params

    skip_pass1_sampling = False
    pass1_resume_arg = False
    pass2_resume_arg = False
    selected_resume_checkpoint = None
    selected_resume_results = None
    pass2_warm_start_flat_samples = None

    if apply_two_pass_sigma_clip:
        if resume:
            selected_resume_checkpoint = _resolve_two_pass_resume_checkpoint(
                resume,
                resume_stage,
                checkpoint_paths,
            )
            selected_resume_results = load_chains(selected_resume_checkpoint)
            selected_resume_stage = _checkpoint_stage_from_results(selected_resume_results)
            if resume_stage == "pass1":
                if selected_resume_stage == "pass2":
                    raise RuntimeError(
                        f"Checkpoint '{selected_resume_checkpoint}' is a pass-2 checkpoint and cannot be used with resume_stage='pass1'."
                    )
                pass1_resume_arg = selected_resume_checkpoint
            elif selected_resume_stage in {"pass1", "pass2"}:
                extracted_state = _extract_pass1_state_from_checkpoint(
                    selected_resume_results,
                    selected_resume_checkpoint,
                    df_agn_full_sample_preclip,
                    sigma_clip_threshold=sigma_clip_threshold,
                )
                keep_mask_full = extracted_state["keep_mask_full"]
                pass1_diagnostics_df = extracted_state["pass1_diagnostics_df"]
                skip_pass1_sampling = True
                if selected_resume_stage == "pass2":
                    pass2_resume_arg = selected_resume_checkpoint
            elif resume_stage == "pass2":
                raise RuntimeError(
                    f"Checkpoint '{selected_resume_checkpoint}' does not contain embedded pass-1 clipping state needed for resume_stage='pass2'."
                )
            else:
                pass1_resume_arg = selected_resume_checkpoint

        if not skip_pass1_sampling:
            df_agn_pass1_fit_selection = df_agn_pass2_fit_selection.copy()
            print(
                f"Running Hubble fit for {len(df_agn_pass1_fit_selection)} AGN "
                f"with sigma clipping threshold |mu_zscore| < {sigma_clip_threshold:.2f}."
            )
            (
                flat_samples_pass1,
                model_labels_pass1,
                dm_interp_pass1,
                dmi_selection_sigma_interp_pass1,
                _logZ_pass1,
                _logZerr_pass1,
                dmi_posterior_median_pass1,
                dmi_posterior_sigma_pass1,
                dmi_selection_sigma_posterior_median_pass1,
                _age_pass1,
                _age_err_pass1,
            ) = _run_fit_stage(
                df_agn_pass1_fit_selection,
                df_agn_all,
                df_pantheon,
                _sna_L,
                _sna_Lower,
                _sna_LogdetCov,
                agn_pivot_context=agn_pivot_context,
                df_calibrators=df_calibrators,
                cosmo_model=cosmo_model,
                only_sna=only_sna,
                only_agn=only_agn,
                completeness=completeness,
                use_full_cov=use_full_cov,
                z_range=z_range,
                N=N,
                resume=pass1_resume_arg,
                speed=speed,
                prefix=prefix,
                completeness_sim_file=completeness_sim_file,
                completeness_mode=completeness_mode,
                selection_attenuation_mode=selection_attenuation_mode,
                light_curve_uncertainty_mode=light_curve_uncertainty_mode,
                compare_sigma_only=compare_sigma_only,
                minimal_plots=minimal_plots,
                plot_completeness=plot_completeness,
                disable_ceph_dist_calibration=disable_ceph_dist_calibration,
                use_planck_h0_prior=use_planck_h0_prior,
                use_planck_om_prior=use_planck_om_prior,
                prior_profile=prior_profile,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
                early_de_guard=early_de_guard,
                checkpoint_file_override=pass1_checkpoint_file,
                resume_replot_with_cuts=False,
                df_agn_completeness=df_agn_completeness_parent,
                completeness_z_range=completeness_z_range,
                bright_subsample_cut=bright_subsample_cut,
                eiv_mode=eiv_mode,
                eiv_free_error_scale=eiv_free_error_scale,
                eiv_lf_model=eiv_lf_model,
            )
            posterior_sample_indices_pass1 = (
                _completeness_replay_sample_indices(
                    len(flat_samples_pass1)
                )
            )
            (
                dmi_posterior_median_pass1_full,
                dmi_posterior_sigma_pass1_full,
                dmi_selection_sigma_pass1_full,
                dmi_posterior_draws_pass1_full,
            ) = _compute_direct_full_sample_completeness_summaries(
                flat_samples_pass1,
                df_agn_fit_selection=df_agn_pass1_fit_selection,
                df_agn_plot_sample=df_agn_full_sample_preclip,
                df_pantheon=df_pantheon,
                _sna_L=_sna_L,
                _sna_Lower=_sna_Lower,
                _sna_LogdetCov=_sna_LogdetCov,
                cosmo_model=cosmo_model,
                completeness_params=_get_direct_completeness_params(),
                z_pivot_agn=z_pivot_agn,
                agn_pivot_context=agn_pivot_context,
                use_full_cov=use_full_cov,
                disable_ceph_dist_calibration=disable_ceph_dist_calibration,
                use_planck_h0_prior=use_planck_h0_prior,
                use_planck_om_prior=use_planck_om_prior,
                prior_profile=prior_profile,
                only_agn=only_agn,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
                early_de_guard=early_de_guard,
                selection_attenuation_mode=selection_attenuation_mode,
                light_curve_uncertainty_mode=light_curve_uncertainty_mode,
                dmi_draw_indices=posterior_sample_indices_pass1,
            )
            pass1_residuals_full, pass1_clipping_sigma_full, _, _, _ = plot_hubble(
                flat_samples_pass1,
                df_agn_full_sample_preclip,
                df_pantheon,
                cosmo_model=cosmo_model,
                z_pivot_agn=z_pivot_agn,
                show_true=False,
                show=False,
                debias=True,
                dm_interp=dm_interp_pass1,
                plot_path=plot_path,
                cosmo_model_samples=cosmo_model_joint_samples,
                verbose=verbose,
                residuals_sigma_clip=residuals_sigma_clip,
                df_calibrators=df_calibrators,
                dmi_values=dmi_posterior_median_pass1_full,
                dmi_sigma=dmi_posterior_sigma_pass1_full,
                dmi_selection_sigma=dmi_selection_sigma_pass1_full,
                dmi_posterior_draws=dmi_posterior_draws_pass1_full,
                posterior_sample_indices=posterior_sample_indices_pass1,
                filename="hubble_diagram_pass1_full_sample_debiased.pdf",
                residuals_csv_filename=None if minimal_plots else "hubble_plot_residuals_pass1.csv",
                compute_only=minimal_plots,
                sigma_clip_threshold=sigma_clip_threshold,
                z_range=z_range,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
                only_agn=only_agn,
                agn_pivot_context=agn_pivot_context,
            )
            pass1_diagnostics_df, keep_mask_full = _build_sigma_clip_diagnostics(
                df_agn_full_sample_preclip,
                pass1_residuals_full,
                pass1_clipping_sigma_full,
                sigma_clip_threshold=sigma_clip_threshold,
                eligible_mask=df_agn_full_sample_preclip["z"].between(
                    z_range[0], z_range[1], inclusive="both"
                ).to_numpy(dtype=bool),
            )
            df_agn_pass2_plot_sample = df_agn_full_sample_preclip.loc[keep_mask_full].copy()
            df_agn_pass2_fit_selection = _select_agn_fit_selection(
                df_agn_pass2_plot_sample,
                z_range=z_range,
                N=N,
                uniform_redshift_distribution=uniform_redshift_distribution,
            )
            if sigma_clip_second_pass_mode == "warm":
                pass2_warm_start_flat_samples = flat_samples_pass1
            _write_sigma_clip_diagnostics(
                pass1_diagnostics_df,
                plot_path,
                residuals_filename="residuals_pass1.csv",
                clipped_filename="clipped_objects_pass1.csv",
            )
            _write_sigma_clip_membership_audit(
                df_agn_full_sample_preclip,
                keep_mask_full,
                plot_path,
                filename="sigma_clip_membership_pass1.csv",
                df_agn_fit_selection=df_agn_pass2_fit_selection,
            )
            _write_stage_checkpoint(
                pass1_checkpoint_file,
                source_checkpoint_file=pass1_resume_arg if pass1_resume_arg else pass1_checkpoint_file,
                sigma_clip_pass_stage="pass1",
                sigma_clip_threshold=sigma_clip_threshold,
                df_agn_full_sample=df_agn_full_sample_preclip,
                df_agn_plot_sample=df_agn_pass2_plot_sample,
                df_agn_fit_selection=df_agn_pass1_fit_selection,
                df_agn_initial_fit_selection=initial_agn_fit_selection,
                keep_mask_full=keep_mask_full,
                pass1_diagnostics_df=pass1_diagnostics_df,
            )
            n_before = len(df_agn_full_sample_preclip)
            n_after = int(np.count_nonzero(keep_mask_full))
            print(f"Sigma-clipping pass 1 kept {n_after} / {n_before} AGN and clipped {n_before - n_after}.")
            clipped_mask_pass1_full = ~keep_mask_full
            if not minimal_plots:
                plot_hubble(
                    flat_samples_pass1,
                    df_agn_full_sample_preclip,
                    df_pantheon,
                    cosmo_model=cosmo_model,
                    z_pivot_agn=z_pivot_agn,
                    show_true=False,
                    show=False,
                    debias=True,
                    dm_interp=dm_interp_pass1,
                    plot_path=plot_path,
                    cosmo_model_samples=cosmo_model_joint_samples,
                    verbose=verbose,
                    residuals_sigma_clip=residuals_sigma_clip,
                    df_calibrators=df_calibrators,
                    dmi_values=dmi_posterior_median_pass1_full,
                    dmi_sigma=dmi_posterior_sigma_pass1_full,
                    dmi_selection_sigma=dmi_selection_sigma_pass1_full,
                    dmi_posterior_draws=dmi_posterior_draws_pass1_full,
                    posterior_sample_indices=posterior_sample_indices_pass1,
                    clipped_mask=clipped_mask_pass1_full,
                    filename="hubble_diagram_pass1_full_sample_clipped_debiased.pdf",
                    residuals_csv_filename="hubble_plot_residuals_pass1_clipped.csv",
                    sigma_clip_threshold=sigma_clip_threshold,
                    z_range=z_range,
                    use_alpha_lambda_term=use_alpha_lambda_term,
                    use_eta_sigma_term=use_eta_sigma_term,
                    use_redshift_mean_term=use_redshift_mean_term,
                    use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                    use_redshift_log_f_term=use_redshift_log_f_term,
                    only_agn=only_agn,
                    agn_pivot_context=agn_pivot_context,
                )
            if resume_stage == "pass1":
                print("Stopping after resumed pass-1 fit as requested by resume_stage='pass1'.")
                return flat_samples_pass1, model_labels_pass1, dm_interp_pass1, _logZ_pass1, _logZerr_pass1, None, _age_pass1, _age_err_pass1
        else:
            df_agn_pass2_plot_sample = df_agn_full_sample_preclip.loc[keep_mask_full].copy()
            df_agn_pass2_fit_selection = _select_agn_fit_selection(
                df_agn_pass2_plot_sample,
                z_range=z_range,
                N=N,
                uniform_redshift_distribution=uniform_redshift_distribution,
            )
            if sigma_clip_second_pass_mode == "warm" and not pass2_resume_arg:
                if selected_resume_results is None or "flat_samples" not in selected_resume_results:
                    raise RuntimeError(
                        "Cannot warm-start sigma-clipped pass 2 from the resumed pass-1 checkpoint "
                        "because it does not contain flat_samples."
                    )
                expected_pass1_fit_selection = _select_agn_fit_selection(
                    df_agn_full_sample_preclip,
                    z_range=z_range,
                    N=N,
                    uniform_redshift_distribution=uniform_redshift_distribution,
                )
                if "object_id_fit_selection" not in selected_resume_results:
                    raise RuntimeError(
                        f"Cannot warm-start sigma-clipped pass 2 from '{selected_resume_checkpoint}' "
                        "because the pass-1 checkpoint does not contain object_id_fit_selection. "
                        "Rerun pass 1 with the current code."
                    )
                saved_pass1_ids = _normalize_object_id_array(
                    selected_resume_results["object_id_fit_selection"],
                    field_name="object_id_fit_selection",
                    checkpoint_file=selected_resume_checkpoint,
                )
                expected_pass1_ids = expected_pass1_fit_selection["object_id"].astype(str).to_numpy()
                if saved_pass1_ids.shape != expected_pass1_ids.shape or not np.array_equal(saved_pass1_ids, expected_pass1_ids):
                    raise RuntimeError(
                        f"Cannot warm-start sigma-clipped pass 2 from '{selected_resume_checkpoint}' "
                        "because its pass-1 object_id_fit_selection does not match the current pass-1 fit selection."
                    )
                expected_resume_priors, expected_resume_labels, _ = get_model_params(
                        cosmo_model,
                        only_sna=only_sna,
                        only_agn=only_agn,
                        use_planck_h0_prior=use_planck_h0_prior,
                        use_planck_om_prior=use_planck_om_prior,
                        prior_profile=prior_profile,
                        use_alpha_lambda_term=use_alpha_lambda_term,
                        use_eta_sigma_term=use_eta_sigma_term,
                        use_redshift_mean_term=use_redshift_mean_term,
                        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                        use_redshift_log_f_term=use_redshift_log_f_term,
                    )
                validate_resume_checkpoint(
                    selected_resume_results,
                    checkpoint_file=selected_resume_checkpoint,
                    ndim=len(expected_resume_labels),
                    n_agn=len(expected_pass1_fit_selection),
                    expected_selection_attenuation_mode=selection_attenuation_mode,
                    expected_light_curve_uncertainty_mode=(
                        light_curve_uncertainty_mode
                    ),
                    expected_cut_tier=expected_pass1_fit_selection.attrs.get("cut_tier"),
                    expected_cut_configuration_json=expected_pass1_fit_selection.attrs.get("cut_configuration_json"),
                    expected_z_range_semantics=(
                        Z_RANGE_SEMANTICS
                        if expected_pass1_fit_selection.attrs.get(
                            "cut_configuration_json"
                        )
                        else None
                    ),
                    expected_use_f_agn_psf_2500_sigmoid_term=(
                        use_f_agn_psf_2500_sigmoid_term
                    ),
                    expected_use_f_agn_psf_2500_flux_fraction_term=(
                        use_f_agn_psf_2500_flux_fraction_term
                    ),
                    expected_use_redshift_mean_term=use_redshift_mean_term,
                    expected_prior_profile=prior_profile,
                    expected_prior_bounds_json=canonical_prior_bounds_json(
                        expected_resume_priors
                    ),
                    expected_early_de_guard=early_de_guard,
                    bright_subsample_cut=bright_subsample_cut,
                    only_sna=only_sna,
                )
                pass2_warm_start_flat_samples = selected_resume_results["flat_samples"]
            _write_sigma_clip_diagnostics(
                pass1_diagnostics_df,
                plot_path,
                residuals_filename="residuals_pass1.csv",
                clipped_filename="clipped_objects_pass1.csv",
            )
            _write_sigma_clip_membership_audit(
                df_agn_full_sample_preclip,
                keep_mask_full,
                plot_path,
                filename="sigma_clip_membership_pass1.csv",
                df_agn_fit_selection=df_agn_pass2_fit_selection,
            )

        # Stage 2 removes all pass-1 sigma-clipped objects globally from the
        # plotting sample, while keeping outside-z survivors in the final plots.
        # Only the surviving in-range objects are used for the stage-2 fit.
        if not uniform_redshift_distribution:
            expected_pass2_fit = _select_agn_fit_selection(
                df_agn_pass2_plot_sample,
                z_range=z_range,
                N=N,
                uniform_redshift_distribution=False,
            )
            if not expected_pass2_fit["object_id"].tolist() == df_agn_pass2_fit_selection["object_id"].tolist():
                raise RuntimeError(
                    "Stage-2 fit selection is inconsistent with the surviving in-range plot sample."
                )
        if pass2_resume_arg:
            print("Resuming second Hubble-fit pass from the pass-2 checkpoint.")
        elif sigma_clip_second_pass_mode == "warm":
            print("Running warm-start second Hubble-fit pass on the clipped AGN sample.")
        else:
            print("Running fresh second Hubble-fit pass on the clipped AGN sample.")

    df_agn_pass2_plot_sample = _annotate_agn_fit_membership(
        df_agn_pass2_plot_sample,
        df_agn_pass2_fit_selection,
        z_range,
    )
    df_agn_full_sample_preclip = _annotate_agn_fit_membership(
        df_agn_full_sample_preclip,
        df_agn_pass2_fit_selection,
        z_range,
    )

    if uniform_redshift_distribution:
        if not (compare_sigma_only or minimal_plots):
            plot_redshift_histograms(df_pantheon, df_agn_pass2_fit_selection, xscale="linear", plot_path=plot_path, only_agn=only_agn)
    else:
        if not (compare_sigma_only or minimal_plots):
            plot_redshift_histograms(df_pantheon, df_agn_pass2_plot_sample, xscale="log", plot_path=plot_path, only_agn=only_agn)

    if not (compare_sigma_only or minimal_plots):
        plot_delta_m_flux_recal_vs_redshift(df_agn_pass2_fit_selection, plot_path=plot_path)

    if not only_sna:
        report_pivots(
            df_agn_pass2_fit_selection,
            agn_pivot_context=agn_pivot_context,
        )

    warm_start_pass2 = (
        apply_two_pass_sigma_clip
        and sigma_clip_second_pass_mode == "warm"
        and not pass2_resume_arg
    )
    if warm_start_pass2 and pass2_warm_start_flat_samples is None:
        raise RuntimeError(
            "Sigma-clipped pass 2 is configured for warm-start mode, but no pass-1 posterior samples are available."
        )
    (
        flat_samples,
        model_labels,
        dm_interp,
        dmi_selection_sigma_interp,
        logZ,
        logZerr,
        dmi_posterior_median,
        dmi_posterior_sigma,
        dmi_selection_sigma_posterior_median,
        age,
        age_err,
    ) = _run_fit_stage(
        df_agn_pass2_fit_selection,
        df_agn_all,
        df_pantheon,
        _sna_L,
        _sna_Lower,
        _sna_LogdetCov,
        agn_pivot_context=agn_pivot_context,
        df_calibrators=df_calibrators,
        cosmo_model=cosmo_model,
        only_sna=only_sna,
        only_agn=only_agn,
        completeness=completeness,
        use_full_cov=use_full_cov,
        z_range=z_range,
        N=N,
        resume=pass2_resume_arg if apply_two_pass_sigma_clip else resume,
        speed=speed,
        prefix=prefix,
        checkpoint_file_override=pass2_checkpoint_file if apply_two_pass_sigma_clip else single_checkpoint_file,
        completeness_sim_file=completeness_sim_file,
        completeness_mode=completeness_mode,
        selection_attenuation_mode=selection_attenuation_mode,
        light_curve_uncertainty_mode=light_curve_uncertainty_mode,
        compare_sigma_only=compare_sigma_only,
        minimal_plots=minimal_plots,
        plot_completeness=plot_completeness,
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        early_de_guard=early_de_guard,
        resume_replot_with_cuts=resume_replot_with_cuts,
        warm_start_flat_samples=pass2_warm_start_flat_samples if warm_start_pass2 else None,
        logZ_is_approximate=warm_start_pass2,
        df_agn_completeness=df_agn_completeness_parent,
        completeness_z_range=completeness_z_range,
        bright_subsample_cut=bright_subsample_cut,
        eiv_mode=eiv_mode,
        eiv_free_error_scale=eiv_free_error_scale,
        eiv_lf_model=eiv_lf_model,
    )
    if apply_two_pass_sigma_clip:
        _write_stage_checkpoint(
            pass2_checkpoint_file,
            source_checkpoint_file=pass2_resume_arg if pass2_resume_arg else pass2_checkpoint_file,
            sigma_clip_pass_stage="pass2",
            sigma_clip_threshold=sigma_clip_threshold,
            sigma_clip_second_pass_mode=sigma_clip_second_pass_mode,
            sigma_clip_warm_start_from_pass1=warm_start_pass2,
            logZ_is_approximate=warm_start_pass2,
            df_agn_full_sample=df_agn_full_sample_preclip,
            df_agn_plot_sample=df_agn_pass2_plot_sample,
            df_agn_fit_selection=df_agn_pass2_fit_selection,
            df_agn_initial_fit_selection=initial_agn_fit_selection,
            keep_mask_full=keep_mask_full,
            pass1_diagnostics_df=pass1_diagnostics_df,
        )

    if agn_xray_counts is not None:
        agn_xray_counts["NumAGNXrayMatched"] = int(
            df_agn_pass2_plot_sample.get("xray_matched", pd.Series(False, index=df_agn_pass2_plot_sample.index)).fillna(False).sum()
        )
        agn_xray_counts["NumAGNAlphaOXPlotted"] = 0
    if compare_sigma_only or skip_plots or only_sna:
        print("Skipping plots, returning results...")
        return flat_samples, model_labels, dm_interp, logZ, logZerr, None, age, age_err

    from qvc.hubble.paper_diagnostics import write_hubble_diagnostics
    write_hubble_diagnostics(
        df_agn_pass2_fit_selection, plot_path, _get_direct_completeness_params()
    )

    if plot_completeness and completeness:
        # Plot the same parent and configuration used by inference. Rebuilding
        # from bright-selected or sigma-clipped rows changes the map numerator.
        plot_completeness_params = _build_completeness_params(
            df_agn_completeness_parent,
            df_agn_all,
            completeness=True,
            completeness_mode=completeness_mode,
            completeness_sim_file=completeness_sim_file,
            plot=True,
            plot_path=plot_path,
            completeness_z_range=completeness_z_range,
            bright_subsample_cut=bright_subsample_cut,
        )
        if completeness_mode == "2d":
            with trace_completeness_step("completeness_vs_mag_at_redshifts.pdf"):
                plot_completeness_vs_mag_at_redshifts(
                    *plot_completeness_params[:3], plot_path=plot_path
                )

    if eiv_is_active(eiv_mode):
        return _run_single_eiv_plots(
            flat_samples,
            model_labels,
            df_agn_pass2_plot_sample,
            plot_path=plot_path,
            cosmo_model=cosmo_model,
            agn_pivot_context=agn_pivot_context,
            eiv_lf_model=eiv_lf_model,
            dm_interp=dm_interp,
            logZ=logZ,
            logZerr=logZerr,
            age=age,
            age_err=age_err,
            speed=speed,
            only_agn=only_agn,
            z_pivot_sna=z_pivot_sna,
            z_pivot_agn=z_pivot_agn,
            df_pantheon=None if only_agn else df_pantheon,
        )

    fit_quality_summary = {}
    if minimal_plots:
        posterior_sample_indices = _completeness_replay_sample_indices(
            len(flat_samples)
        )
        (
            dmi_posterior_median_full,
            dmi_posterior_sigma_full,
            dmi_selection_sigma_full,
            dmi_posterior_draws_full,
        ) = _compute_direct_full_sample_completeness_summaries(
            flat_samples,
            df_agn_fit_selection=df_agn_pass2_fit_selection,
            df_agn_plot_sample=df_agn_pass2_plot_sample,
            df_pantheon=df_pantheon,
            _sna_L=_sna_L,
            _sna_Lower=_sna_Lower,
            _sna_LogdetCov=_sna_LogdetCov,
            cosmo_model=cosmo_model,
            completeness_params=_get_direct_completeness_params(),
            z_pivot_agn=z_pivot_agn,
            agn_pivot_context=agn_pivot_context,
            use_full_cov=use_full_cov,
            disable_ceph_dist_calibration=disable_ceph_dist_calibration,
            use_planck_h0_prior=use_planck_h0_prior,
            use_planck_om_prior=use_planck_om_prior,
            prior_profile=prior_profile,
            only_agn=only_agn,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=use_redshift_log_f_term,
            early_de_guard=early_de_guard,
            selection_attenuation_mode=selection_attenuation_mode,
            light_curve_uncertainty_mode=light_curve_uncertainty_mode,
            dmi_draw_indices=posterior_sample_indices,
        )
        if plot_completeness and completeness and dmi_posterior_median_full is not None:
            plot_completeness_diagnostics(
                dmi_posterior_median_full,
                df_agn_pass2_plot_sample["z"].values,
                df_agn_pass2_plot_sample[COMPLETENESS_MAG_COL].values,
                integrals_max_w=None,
                plot_path=plot_path,
                z_range=z_range,
            )
        (
            debiased_residuals,
            _debiased_clipping_sigma,
            _mu_pred_median_debiased,
            _mu_pred_std_debiased,
            _mu_pred_std_debiased_with_scatter,
        ) = plot_hubble(
            flat_samples,
            df_agn_pass2_plot_sample,
            df_pantheon,
            cosmo_model=cosmo_model,
            z_pivot_agn=z_pivot_agn,
            show_true=False,
            show=False,
            debias=True,
            dm_interp=dm_interp,
            plot_path=plot_path,
            cosmo_model_samples=cosmo_model_joint_samples,
            verbose=verbose,
            residuals_sigma_clip=residuals_sigma_clip,
            df_calibrators=df_calibrators,
            dmi_values=dmi_posterior_median_full,
            dmi_sigma=dmi_posterior_sigma_full,
            dmi_selection_sigma=dmi_selection_sigma_full,
            dmi_posterior_draws=dmi_posterior_draws_full,
            posterior_sample_indices=posterior_sample_indices,
            fit_quality_summary=fit_quality_summary,
            residuals_csv_filename="hubble_plot_residuals.csv",
            sigma_clip_threshold=sigma_clip_threshold if apply_two_pass_sigma_clip else None,
            z_range=z_range,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=use_redshift_log_f_term,
            only_agn=only_agn,
            agn_pivot_context=agn_pivot_context,
        )
        plot_predicted_L2500_vs_sigmahat(
            flat_samples,
            df_agn_pass2_plot_sample,
            cosmo_model=cosmo_model,
            z_pivot_agn=z_pivot_agn,
            debias=True,
            dm_interp=dm_interp,
            dmi_values=dmi_posterior_median_full,
            dmi_selection_sigma=dmi_selection_sigma_full,
            show_residuals=True,
            show=False,
            plot_path=plot_path,
            df_calibrators=df_calibrators,
            z_range=z_range,
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=use_redshift_log_f_term,
            agn_pivot_context=agn_pivot_context,
        )
        print(
            "minimal_plots=True: retained the debiased Hubble diagram and "
            "its residual CSV, and the debiased luminosity plot with residuals; "
            "retained the Dynesty corner plot for fresh "
            "sampling runs; skipped other figures."
        )
        print_debiased_fit_quality(fit_quality_summary, cosmo_model=cosmo_model, prefix=prefix)
        return (
            flat_samples,
            model_labels,
            dm_interp,
            logZ,
            logZerr,
            debiased_residuals,
            age,
            age_err,
        )

    # if only_sna:
    #     print("Skipping AGN-specific plots for SNe-only run.")
    #     return flat_samples, model_labels, dm_interp, logZ, logZerr, None, age, age_err

    alpha_agn_idx = model_labels.index("alpha_agn")
    alpha_agn_median = float(np.nanmedian(flat_samples[:, alpha_agn_idx]))
    plot_sigma_uv_mpred_correction(
        df_agn_pass2_plot_sample,
        alpha_agn_median,
        plot_path=plot_path,
        show=False,
        filename="sigma_uv_mpred_correction_postcut.pdf",
    )

    posterior_sample_indices = _completeness_replay_sample_indices(
        len(flat_samples)
    )
    (
        dmi_posterior_median_full_direct,
        dmi_posterior_sigma_full_direct,
        dmi_selection_sigma_full_direct,
        dmi_posterior_draws_full_direct,
    ) = _compute_direct_full_sample_completeness_summaries(
        flat_samples,
        df_agn_fit_selection=df_agn_pass2_fit_selection,
        df_agn_plot_sample=df_agn_pass2_plot_sample,
        df_pantheon=df_pantheon,
        _sna_L=_sna_L,
        _sna_Lower=_sna_Lower,
        _sna_LogdetCov=_sna_LogdetCov,
        cosmo_model=cosmo_model,
        completeness_params=_get_direct_completeness_params(),
        z_pivot_agn=z_pivot_agn,
        agn_pivot_context=agn_pivot_context,
        use_full_cov=use_full_cov,
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        only_agn=only_agn,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        early_de_guard=early_de_guard,
        selection_attenuation_mode=selection_attenuation_mode,
        light_curve_uncertainty_mode=light_curve_uncertainty_mode,
        dmi_draw_indices=posterior_sample_indices,
    )
    dmi_posterior_median_full = dmi_posterior_median_full_direct
    dmi_posterior_sigma_full = dmi_posterior_sigma_full_direct
    dmi_selection_sigma_full = dmi_selection_sigma_full_direct
    dmi_posterior_draws_full = dmi_posterior_draws_full_direct

    print("Plotting predicted L2500 vs ...")
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=False,
        show_residuals=False,
        show=False,
        plot_path=plot_path,
        df_calibrators=df_calibrators,
        z_range=z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=False,
        show_residuals=True,
        show=False,
        plot_path=plot_path,
        df_calibrators=df_calibrators,
        z_range=z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=False,
        show=False,
        plot_path=plot_path,
        df_calibrators=df_calibrators,
        z_range=z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=False,
        contours_only=True,
        show=False,
        plot_path=plot_path,
        df_calibrators=df_calibrators,
        z_range=z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    L_residuals_debiased, L_pred_std_debiased = plot_predicted_L2500_vs_sigmahat(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        show_residuals=True,
        show=False,
        plot_path=plot_path,
        df_calibrators=df_calibrators,
        z_range=z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    plot_L2500_vs_sigma_tau_separate(
        flat_samples,
        df_agn_pass2_plot_sample,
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
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    plot_L2500_vs_sigma_tau_separate(
        flat_samples,
        df_agn_pass2_plot_sample,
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
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    plot_catalog_quantity_vs_sigma_tau_separate(
        df_agn_pass2_plot_sample,
        y_col="LOGMBH",
        yerr_col="LOGMBH_ERR",
        y_label=r"$\log M_{\rm BH}$",
        filename="MBH_vs_sigma_tau_separate.pdf",
        plot_path=plot_path,
        show=False,
        z_range=z_range,
    )
    plot_catalog_quantity_vs_sigma_tau_separate(
        df_agn_pass2_plot_sample,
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
        df_agn_pass2_plot_sample,
        cosmo_model,
        z_pivot_agn,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        plot_path=plot_path,
        show=False,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    plot_blr_diagnostics_summary(
        df_agn_pass2_plot_sample,
        plot_path=plot_path,
        show=False,
    )

    fit_stat_mask = df_agn_pass2_plot_sample["is_fit_selection"].to_numpy(
        dtype=bool
    )
    chisq_red_L2500, _ = reduced_chi_squared(
        np.asarray(L_residuals_debiased)[fit_stat_mask],
        np.asarray(L_pred_std_debiased)[fit_stat_mask],
        n_params=len(model_labels) - 1,
    )
    df_agn_agn_likelihood_chi2_selection = df_agn_pass2_fit_selection
    if resume_replot_with_cuts:
        df_agn_agn_likelihood_chi2_selection = df_agn_pass2_plot_sample[
            df_agn_pass2_plot_sample["z"].between(z_range[0], z_range[1])
        ].copy()
    chisq_red_agn_likelihood_space, _ = compute_agn_likelihood_space_reduced_chi2(
        flat_samples,
        model_labels,
        df_agn_agn_likelihood_chi2_selection,
        cosmo_model,
        z_pivot_agn=z_pivot_agn,
        agn_pivot_context=agn_pivot_context,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
    )
    print("Plotting Hubble diagram...")
    if plot_completeness and completeness and dmi_posterior_median_full is not None:
        plot_completeness_diagnostics(
            dmi_posterior_median_full,
            df_agn_pass2_plot_sample["z"].values,
            df_agn_pass2_plot_sample[COMPLETENESS_MAG_COL].values,
            integrals_max_w=None,
            plot_path=plot_path,
            z_range=z_range,
        )
    # Debiased (Bias corrected)
    r = plot_hubble(flat_samples, df_agn_pass2_plot_sample, df_pantheon,
                    cosmo_model=cosmo_model, z_pivot_agn=z_pivot_agn, 
                    show_true=False, show=False, debias=True, dm_interp=dm_interp, plot_path=plot_path,
                    cosmo_model_samples=cosmo_model_joint_samples, verbose=verbose, residuals_sigma_clip=residuals_sigma_clip,
                    df_calibrators=df_calibrators,
                    dmi_values=dmi_posterior_median_full,
                    dmi_sigma=dmi_posterior_sigma_full,
                    dmi_selection_sigma=dmi_selection_sigma_full,
                    dmi_posterior_draws=dmi_posterior_draws_full,
                    posterior_sample_indices=posterior_sample_indices,
                    fit_quality_summary=fit_quality_summary,
                    residuals_csv_filename="hubble_plot_residuals.csv",
                    sigma_clip_threshold=sigma_clip_threshold if apply_two_pass_sigma_clip else None,
                    z_range=z_range,
                    use_alpha_lambda_term=use_alpha_lambda_term,
                    use_eta_sigma_term=use_eta_sigma_term,
                    use_redshift_mean_term=use_redshift_mean_term,
                    use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                    use_redshift_log_f_term=use_redshift_log_f_term,
                    only_agn=only_agn,
                    agn_pivot_context=agn_pivot_context)
    debiased_residuals, debiased_clipping_sigma, mu_pred_median_debiased, mu_pred_std_debiased, mu_pred_std_debiased_with_scatter = r
    if apply_two_pass_sigma_clip:
        final_diagnostics_df, keep_mask_pass2 = _build_sigma_clip_diagnostics(
            df_agn_pass2_plot_sample,
            debiased_residuals,
            debiased_clipping_sigma,
            sigma_clip_threshold=sigma_clip_threshold,
            eligible_mask=df_agn_pass2_plot_sample["z"].between(
                z_range[0], z_range[1], inclusive="both"
            ).to_numpy(dtype=bool),
        )
        final_diagnostics_df = final_diagnostics_df.rename(
            columns={
                "mu_zscore": "mu_zscore_pass2",
                "was_clipped": "was_clipped_pass2",
            }
        )
        if pass1_diagnostics_df is not None:
            final_diagnostics_df["mu_zscore_pass1"] = pass1_diagnostics_df.loc[
                final_diagnostics_df.index, "mu_zscore"
            ].to_numpy(dtype=float)
            final_diagnostics_df["was_clipped_pass1"] = pass1_diagnostics_df.loc[
                final_diagnostics_df.index, "was_clipped"
            ].to_numpy(dtype=bool)
        final_diagnostics_df["is_in_pass2_sample"] = True
        final_diagnostics_df["is_in_pass2_plot_sample"] = True
        final_diagnostics_df["is_in_pass2_fit_selection"] = (
            final_diagnostics_df.index.isin(
                pd.Index(df_agn_pass2_fit_selection.index)
            )
        )
        _write_sigma_clip_diagnostics(
            final_diagnostics_df,
            plot_path,
            residuals_filename="residuals.csv",
        )
        if keep_mask_full is not None:
            if pass1_diagnostics_df is None:
                pass2_membership_audit = df_agn_full_sample_preclip.copy()
                pass2_membership_audit["is_in_pass2_sample"] = True
                pass2_membership_audit["is_in_pass2_plot_sample"] = True
                pass2_membership_audit["is_in_pass2_fit_selection"] = False
                pass2_membership_audit["was_clipped_pass1"] = False
            else:
                pass2_membership_audit = pass1_diagnostics_df.copy()
                pass2_membership_audit = pass2_membership_audit.rename(
                    columns={
                        "mu_zscore": "mu_zscore_pass1",
                        "was_clipped": "was_clipped_pass1",
                    }
                )
                pass2_membership_audit["is_in_pass2_sample"] = keep_mask_full
                pass2_membership_audit["is_in_pass2_plot_sample"] = keep_mask_full
                pass2_membership_audit["is_in_pass2_fit_selection"] = False
            fit_indices_pass2 = pd.Index(df_agn_pass2_fit_selection.index)
            pass2_membership_audit.loc[fit_indices_pass2, "is_in_pass2_fit_selection"] = True
            pass2_membership_audit["mu_zscore_pass2"] = np.nan
            pass2_membership_audit["was_clipped_pass2"] = pd.Series(
                pd.array([pd.NA] * len(pass2_membership_audit), dtype="boolean"),
                index=pass2_membership_audit.index,
            )
            pass2_membership_audit.loc[final_diagnostics_df.index, "mu_zscore_pass2"] = (
                final_diagnostics_df["mu_zscore_pass2"].to_numpy(dtype=float)
            )
            pass2_membership_audit.loc[final_diagnostics_df.index, "was_clipped_pass2"] = (
                final_diagnostics_df["was_clipped_pass2"].to_numpy(dtype=bool)
            )
            pass2_membership_audit.to_csv(
                Path(plot_path) / "sigma_clip_membership_pass2.csv",
                index=False,
            )
    if cosmo_model == "Flatw0waCDM":
        # Keep both published tables aligned with the exact object sample and
        # posterior summaries returned by the debiased Hubble plot above.
        make_agn_csv_table(
            df_agn_pass2_plot_sample,
            mu_pred_median_debiased,
            mu_pred_std_debiased_with_scatter,
            dm_interp,
            dmi_values=dmi_posterior_median_full,
            sort_by="z",
            ascending=True,
            write_path=plot_path,
        )
        make_agn_latex_table(
            df_agn_pass2_plot_sample,
            mu_pred_median_debiased,
            mu_pred_std_debiased_with_scatter,
            dm_interp,
            dmi_values=dmi_posterior_median_full,
            sort_by="z",
            ascending=True,
            max_rows=30,
            write_path=plot_path,
        )
    # Biased
    r = plot_hubble(flat_samples, df_agn_pass2_plot_sample, df_pantheon,
                cosmo_model=cosmo_model, z_pivot_agn=z_pivot_agn, show_residuals=True,
                show_true=False, show=False, debias=False, plot_path=plot_path, verbose=False,
                dmi_selection_sigma=dmi_selection_sigma_full,
                sigma_clip_threshold=sigma_clip_threshold if apply_two_pass_sigma_clip else None,
                z_range=z_range,
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
                only_agn=only_agn,
                agn_pivot_context=agn_pivot_context)
    biased_residuals, biased_residuals_err, _, _, _ = r

    n_agn_params = sum(label != "M0_sn" for label in model_labels)
    hubble_chi2_mask = (
        df_agn_pass2_plot_sample["is_fit_selection"].to_numpy(dtype=bool)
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
    chisq_red_hubble_debiased = chisq_red_hubble_debiased_full
    chisq_red_hubble_debiased_no_mpred_err = np.nan
    hdbudget_path = Path(plot_path) / "diagnostics" / "hubble_error_budget_per_object_debiased.csv"
    if np.any(hubble_chi2_mask) and hdbudget_path.exists():
        hdbudget_df = pd.read_csv(hdbudget_path)
        required_no_mpred_cols = {
            "z",
            "residuals",
            "apparent_mag_2500_err_term",
            "sigma_lens_term",
            "z_err_term",
            "intrinsic_scatter_term",
            "sigma_dmi_term",
        }
        if required_no_mpred_cols.issubset(hdbudget_df.columns):
            budget_mask = hdbudget_df["z"].between(z_range[0], z_range[1]).to_numpy(dtype=bool)
            sigma_no_mpred = np.sqrt(
                np.square(hdbudget_df["apparent_mag_2500_err_term"].to_numpy(dtype=float))
                + np.square(hdbudget_df["sigma_lens_term"].to_numpy(dtype=float))
                + np.square(hdbudget_df["z_err_term"].to_numpy(dtype=float))
                + np.square(hdbudget_df["intrinsic_scatter_term"].to_numpy(dtype=float))
                + np.square(
                    np.nan_to_num(
                        hdbudget_df["sigma_dmi_term"].to_numpy(dtype=float),
                        nan=0.0,
                    )
                )
            )
            if np.count_nonzero(budget_mask) > n_agn_params:
                chisq_red_hubble_debiased_no_mpred_err, _ = reduced_chi_squared(
                    hdbudget_df["residuals"].to_numpy(dtype=float)[budget_mask],
                    sigma_no_mpred[budget_mask],
                    n_params=n_agn_params,
                )
        else:
            missing_no_mpred_cols = sorted(required_no_mpred_cols.difference(hdbudget_df.columns))
            print(
                "[WARNING] Skipping 'Hubble no Mpred err' reduced chi-squared "
                f"because diagnostics CSV is missing required columns: {missing_no_mpred_cols}"
            )
    plot_hubble_residual_normality(
        debiased_residuals[hubble_chi2_mask],
        mu_pred_std_debiased_with_scatter[hubble_chi2_mask],
        plot_path=plot_path,
        show=False,
        filename="hubble_residual_normality_debiased.pdf",
    )
    plot_hubble(
        flat_samples,
        df_agn_pass2_plot_sample,
        df_pantheon,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        show_true=False,
        show=False,
        debias=True,
        dm_interp=dm_interp,
        plot_path=plot_path,
        cosmo_model_samples=cosmo_model_joint_samples,
        verbose=False,
        residuals_sigma_clip=residuals_sigma_clip,
        df_calibrators=df_calibrators,
        dmi_values=dmi_posterior_median_full,
        dmi_sigma=dmi_posterior_sigma_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        dmi_posterior_draws=dmi_posterior_draws_full,
        posterior_sample_indices=posterior_sample_indices,
        filename="hubble_diagram_debiased_no_logf.pdf",
        residuals_csv_filename="hubble_plot_residuals_no_logf.csv",
        sigma_clip_threshold=sigma_clip_threshold if apply_two_pass_sigma_clip else None,
        z_range=z_range,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        only_agn=only_agn,
        use_intrinsic_scatter_in_residual_sigma=False,
        diagnostics_suffix="_debiased_no_logf",
        agn_pivot_context=agn_pivot_context,
    )
    plot_hubble_residual_normality(
        debiased_residuals[hubble_chi2_mask],
        mu_pred_std_debiased[hubble_chi2_mask],
        plot_path=plot_path,
        show=False,
        filename="hubble_residual_normality_debiased_no_logf.pdf",
    )
    plot_hubble_residual_tail_diagnostics(
        df_agn_pass2_plot_sample.loc[hubble_chi2_mask].copy(),
        debiased_residuals[hubble_chi2_mask],
        mu_pred_std_debiased_with_scatter[hubble_chi2_mask],
        sigma_dmi=dmi_posterior_sigma_full[hubble_chi2_mask] if dmi_posterior_sigma_full is not None else None,
        sigma_sel=dmi_selection_sigma_full[hubble_chi2_mask] if dmi_selection_sigma_full is not None else None,
        plot_path=plot_path,
        show=False,
    )



    print("Plotting predicted vs actual M2500...")
    plot_predicted_vs_actual_M2500(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=False,
        show=False,
        plot_path=plot_path,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    M2500_residuals_debiased, M2500_std_debiased, M2500_binned_residuals_debiased, _ = plot_predicted_vs_actual_M2500(
        flat_samples,
        df_agn_pass2_plot_sample,
        cosmo_model=cosmo_model,
        z_pivot_agn=z_pivot_agn,
        debias=True,
        show=False,
        dm_interp=dm_interp,
        dmi_values=dmi_posterior_median_full,
        dmi_selection_sigma=dmi_selection_sigma_full,
        plot_path=plot_path,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        agn_pivot_context=agn_pivot_context,
    )
    chisq_red_M2500_debiased, _ = reduced_chi_squared(
        np.asarray(M2500_residuals_debiased)[fit_stat_mask],
        np.asarray(M2500_std_debiased)[fit_stat_mask],
        n_params=len(model_labels) - 1,
    )
    if skip_debiased_residual_plot:
        print("Skipping debiased residual partial-control plot (--skip-debiased-residual-plot).")
    else:
        print("Plotting debiased residuals...")
        plot_full_residuals_debiased_partial_controls(
            df_agn_pass2_plot_sample,
            debiased_residuals,
            plot_path=plot_path,
            z_range=z_range,
            show=False,
        )
    plot_debias_impact_diagnostics(
        df_agn_pass2_plot_sample,
        biased_residuals,
        debiased_residuals,
        plot_path=plot_path,
        show=False,
    )
    plot_redshift_bin_residual_summary(
        df_agn_pass2_plot_sample,
        biased_residuals,
        biased_residuals_err,
        debiased_residuals,
        debiased_clipping_sigma,
        plot_path=plot_path,
        show=False,
    )
    if skip_debiased_residual_plot:
        print("Skipping redshift-wiggle diagnostics (--skip-debiased-residual-plot).")
    else:
        plot_redshift_wiggle_diagnostics(
            df_agn_pass2_plot_sample,
            biased_residuals,
            biased_residuals_err,
            debiased_residuals,
            debiased_clipping_sigma,
            plot_path=plot_path,
            z_range=z_range,
            show=False,
        )
    if skip_debiased_residual_plot:
        print("Skipping parameter-residual diagnostics (--skip-debiased-residual-plot).")
    else:
        plot_parameter_residual_diagnostics(
            df_agn_pass2_plot_sample,
            debiased_residuals,
            debiased_clipping_sigma,
            plot_path=plot_path,
            z_range=z_range,
            show=False,
        )
    plot_fast_vs_uv_variability(df_agn_pass2_plot_sample, plot_path=plot_path, show=False)

    
    print("Plotting cosmological posteriors corner plot...")
    plot_cosmo_corner(None, flat_samples, cosmo_model, z_pivot_sna, z_pivot_agn, show=False, 
                      plot_path=plot_path, speed=speed,
                      gauss_sigma=1.5, kde_bw_scale=1.5,
                      include_alpha_beta=True,
                      only_agn=only_agn,
                      use_alpha_lambda_term=use_alpha_lambda_term,
                      use_eta_sigma_term=use_eta_sigma_term,
                      use_redshift_mean_term=use_redshift_mean_term,
                      use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                      use_redshift_log_f_term=use_redshift_log_f_term)

    print(f"\033[94mReduced chi-squared (debiased) M2500: {chisq_red_M2500_debiased:.3f}\033[0m")
    print(
        "\033[94mReduced chi-squared (debiased) Hubble, full: "
        f"{chisq_red_hubble_debiased_full:.3f}\033[0m"
    )
    print(
        "\033[94mReduced chi-squared (debiased) Hubble, data only: "
        f"{chisq_red_hubble_debiased_data_only:.3f}\033[0m"
    )
    print(f"\033[94mReduced chi-squared (AGN likelihood-space residuals): {chisq_red_agn_likelihood_space:.3f}\033[0m")
    print(f"\033[94mReduced chi-squared (debiased) Hubble no Mpred err: {chisq_red_hubble_debiased_no_mpred_err:.3f}\033[0m")
    print(f"\033[94mReduced chi-squared (debiased) L2500: {chisq_red_L2500:.3f}\033[0m")
    chisq_dict = {
        'M2500': chisq_red_M2500_debiased,
        'Hubble': chisq_red_hubble_debiased_full,
        'Hubble_data_only': chisq_red_hubble_debiased_data_only,
        'AGN_likelihood_space': chisq_red_agn_likelihood_space,
        'L2500': chisq_red_L2500
    }

    df_agn_alpha_ox = _compute_alpha_ox_from_posterior_median(
        df_agn_pass2_plot_sample,
        flat_samples,
        model_labels,
        cosmo_model=cosmo_model,
        z_pivot=z_pivot_agn,
    )
    plot_residuals_vs_alphaOX(
        df_agn_alpha_ox,
        debiased_residuals,
        debiased_clipping_sigma,
        show=False,
        plot_path=plot_path,
        sample_counts=agn_xray_counts,
    )

    print_debiased_fit_quality(fit_quality_summary, cosmo_model=cosmo_model, prefix=prefix)
    return flat_samples, model_labels, dm_interp, logZ, logZerr, debiased_residuals, age, age_err


def run_all(df_agn, df_agn_all, df_pantheon, _sna_L, _sna_Lower, _sna_LogdetCov, 
            cosmo_models, skip_plots=False,
            minimal_plots=False,
            plot_completeness=False,
            residuals_sigma_clip=None,
            disable_sigma_clip_pass=False,
            sigma_clip_threshold=3.0,
            z_range=(0.44, 3.16),
            speed="production", resume=False, N=None,
            resume_stage="both",
            sigma_clip_second_pass_mode="warm",
            completeness=True,
            prefix="default", result_prefix="", uniform_redshift_distribution=False,
            completeness_sim_file=DEFAULT_COMPLETENESS_SIM_FILE,
            completeness_mode="2d",
            completeness_magnitude="dereddened",
            compare_sigma_only=False,
            disable_ceph_dist_calibration=False,
            use_planck_h0_prior=False,
            use_planck_om_prior=False,
            prior_profile=DEFAULT_PRIOR_PROFILE,
            only_agn=False,
            use_alpha_lambda_term=False,
            use_eta_sigma_term=False,
            use_redshift_mean_term=False,
            use_f_agn_psf_2500_sigmoid_term=False,
    use_f_agn_psf_2500_flux_fraction_term=False,
            use_redshift_log_f_term=False,
            early_de_guard=False,
            light_curve_uncertainty_mode="covariance",
            round_pivots=True,
            agn_sigma_pivot=None,
            agn_tau_pivot=None,
            completeness_lf_model="shen",
            selection_attenuation_mode="fixed-offset",
            df_agn_completeness_parent=None,
            bright_subsample_cut=None,
            bright_subsample_plot_data=None,
            skip_debiased_residual_plot=False):

    validate_completeness_mode(completeness_mode)
    completeness_magnitude = normalize_completeness_magnitude(
        completeness_magnitude
    )
    completeness_lf_model = str(completeness_lf_model).strip().lower().replace("-", "_")
    if completeness_lf_model not in COMPLETENESS_LF_MODELS:
        raise ValueError(f"Unknown completeness LF model {completeness_lf_model!r}")
    selection_attenuation_mode = normalize_selection_attenuation_mode(selection_attenuation_mode)
    if bright_subsample_cut is not None and not isinstance(
        bright_subsample_cut, (BrightSubsampleCut, GroupedBrightSubsampleCut)
    ):
        raise TypeError("bright_subsample_cut must be a (Grouped)BrightSubsampleCut or None.")
    speed = normalize_speed(speed)
    prior_profile = normalize_prior_profile(prior_profile)
    if only_agn:
        print("Running full model comparison in AGN-only mode; SNe-only comparison branch is disabled.")
    use_planck_h0_prior = use_planck_h0_prior or disable_ceph_dist_calibration
    sigma_clip_second_pass_mode = normalize_sigma_clip_second_pass_mode(sigma_clip_second_pass_mode)
    zmin, zmax = z_range
    n_tag = "all" if N is None else f"N{N}"
    z_tag = f"z{zmin:.2f}_{zmax:.2f}".replace(".", "p")
    completeness_tag = (
        f"_{completeness_mode}_compmag-{completeness_magnitude}"
        if completeness
        else "_disable_completeness"
    )
    ceph_tag = "_nocephdist_planckh0" if disable_ceph_dist_calibration else ""
    planck_h0_tag = "_planckh0" if use_planck_h0_prior and not disable_ceph_dist_calibration else ""
    planck_om_tag = "_planckom" if use_planck_om_prior else ""
    prior_profile_tag = (
        "" if prior_profile == WA_OFFCENTER_PRIOR_PROFILE
        else f"_prior-{prior_profile}"
    )
    mode_tag = _fit_mode_label(False, only_agn)
    compare_run_tag = f"model_compare_{mode_tag}_{speed}_{n_tag}_{z_tag}{completeness_tag}{ceph_tag}{planck_h0_tag}{planck_om_tag}{prior_profile_tag}"
    if agn_sigma_pivot is not None:
        compare_run_tag += "_pivots-fixed"
    elif not round_pivots:
        compare_run_tag += "_pivots-median"
    if use_alpha_lambda_term:
        compare_run_tag += "_alphaLam"
    if use_eta_sigma_term:
        compare_run_tag += "_etaSigma"
    if use_redshift_mean_term:
        compare_run_tag += "_meanz"
    if use_redshift_log_f_term:
        compare_run_tag += "_logfz"
    if normalize_light_curve_uncertainty_mode(
        light_curve_uncertainty_mode
    ) == "posterior-draws":
        compare_run_tag += "_lcpost128"
    selection_tag = ""
    if completeness:
        selection_tag += f"_lf-{completeness_lf_model}"
        selection_tag += f"_attsel-{selection_attenuation_mode}"
        selection_tag += completeness_map_variant_tag()
    if bright_subsample_cut is not None:
        selection_tag += bright_subsample_cut.run_tag()
    compare_run_tag += selection_tag
    compare_plot_path = f"plots/hubble/{prefix}/model_compare"
    os.makedirs(compare_plot_path, exist_ok=True)

    cosmo_models_result_dict = {k: {} for k in cosmo_models}
    cosmo_models_sna_result_dict = {k: {} for k in cosmo_models}
    results_latex = []
    cosmo_model_joint_samples = {}
    agn_xray_counts = {}
    cosmo_model_sna_samples = {}
    resume_by_model = (
        dict(resume)
        if isinstance(resume, dict)
        else normalize_resume_by_model(resume, cosmo_models)
    )
    agn_pivot_context = _prepare_shared_agn_pivot_context(
        df_agn,
        cosmo_models=cosmo_models,
        resume_by_model=resume_by_model,
        z_range=z_range,
        N=N,
        uniform_redshift_distribution=uniform_redshift_distribution,
        only_sna=False,
        only_agn=only_agn,
        speed=speed,
        completeness=completeness,
        completeness_mode=completeness_mode,
        completeness_magnitude=completeness_magnitude,
        disable_ceph_dist_calibration=disable_ceph_dist_calibration,
        use_planck_h0_prior=use_planck_h0_prior,
        use_planck_om_prior=use_planck_om_prior,
        prior_profile=prior_profile,
        use_alpha_lambda_term=use_alpha_lambda_term,
        use_eta_sigma_term=use_eta_sigma_term,
        use_redshift_mean_term=use_redshift_mean_term,
        use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
        use_redshift_log_f_term=use_redshift_log_f_term,
        disable_sigma_clip_pass=disable_sigma_clip_pass,
        resume_stage=resume_stage,
        prefix=prefix,
        light_curve_uncertainty_mode=light_curve_uncertainty_mode,
        round_pivots=round_pivots,
        agn_sigma_pivot=agn_sigma_pivot,
        agn_tau_pivot=agn_tau_pivot,
        bright_subsample_cut=bright_subsample_cut,
        selection_attenuation_mode=selection_attenuation_mode,
    )
    for cosmo_model in cosmo_models:
        model_resume = resume_by_model[cosmo_model]
        agn_xray_counts[cosmo_model] = {
            "NumAGNXrayMatched": int(df_agn.get("xray_matched", pd.Series(False, index=df_agn.index)).fillna(False).sum()),
            "NumAGNAlphaOXPlotted": 0,
        }
        r = run_single(df_agn, df_agn_all, df_pantheon, _sna_L, _sna_Lower, _sna_LogdetCov, 
                       cosmo_model=cosmo_model, only_sna=False, 
                       agn_xray_counts=agn_xray_counts[cosmo_model],
                       only_agn=only_agn,
                       completeness=completeness,
                       resume=model_resume, speed=speed, N=N,
                       skip_plots=skip_plots,
                       residuals_sigma_clip=residuals_sigma_clip,
                       disable_sigma_clip_pass=disable_sigma_clip_pass,
                       sigma_clip_threshold=sigma_clip_threshold,
                       resume_stage=resume_stage,
                       sigma_clip_second_pass_mode=sigma_clip_second_pass_mode,
                       z_range=z_range,
                       cosmo_model_joint_samples=cosmo_model_joint_samples,
                       prefix=prefix, uniform_redshift_distribution=uniform_redshift_distribution,
                       completeness_sim_file=completeness_sim_file,
                       completeness_mode=completeness_mode,
                       completeness_magnitude=completeness_magnitude,
                       compare_sigma_only=compare_sigma_only,
                       minimal_plots=minimal_plots,
                       plot_completeness=plot_completeness,
                       disable_ceph_dist_calibration=disable_ceph_dist_calibration,
                       use_planck_h0_prior=use_planck_h0_prior,
                       use_planck_om_prior=use_planck_om_prior,
                       prior_profile=prior_profile,
                       use_alpha_lambda_term=use_alpha_lambda_term,
                       use_eta_sigma_term=use_eta_sigma_term,
                       use_redshift_mean_term=use_redshift_mean_term,
                       use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                       use_redshift_log_f_term=use_redshift_log_f_term,
                       light_curve_uncertainty_mode=light_curve_uncertainty_mode,
                       early_de_guard=early_de_guard,
                       agn_pivot_context=agn_pivot_context,
                       completeness_lf_model=completeness_lf_model,
                       selection_attenuation_mode=selection_attenuation_mode,
                       df_agn_completeness_parent=df_agn_completeness_parent,
                       bright_subsample_cut=bright_subsample_cut,
                       bright_subsample_plot_data=bright_subsample_plot_data,
                       skip_debiased_residual_plot=skip_debiased_residual_plot,
                       eiv_mode=EIV_MODE_NONE)  # --run full supports only the forward likelihood
        
        samples_joint, model_labels_joint, dm_interp_joint, logZ_joint, logZerr_joint, debiased_residuals_joint, age_joint, age_err_joint = r
        cosmo_models_result_dict[cosmo_model]['logZ'] = logZ_joint
        cosmo_models_result_dict[cosmo_model]['logZerr'] = logZerr_joint
        cosmo_models_result_dict[cosmo_model]['age'] = age_joint
        cosmo_models_result_dict[cosmo_model]['age_err'] = age_err_joint
        completed_joint_results = {
            model: result
            for model, result in cosmo_models_result_dict.items()
            if "logZ" in result and "logZerr" in result
        }
        print_incremental_model_significance(
            completed_joint_results,
            total_models=len(cosmo_models),
            just_completed=cosmo_model,
        )
        #print(f"For model {cosmo_model}, universe age: {age:.3f} Gyr")
        if only_agn:
            samples_sna = None
            model_labels_sna = []
            logZ_sna = np.nan
            logZerr_sna = np.nan
            age_sna = np.nan
            age_sna_err = np.nan
        else:
            r = run_single(df_agn, df_agn_all, df_pantheon, _sna_L, _sna_Lower, _sna_LogdetCov, 
                           cosmo_model=cosmo_model, only_sna=True, 
                           completeness=False,
                           skip_plots=skip_plots,
                           residuals_sigma_clip=residuals_sigma_clip,
                           disable_sigma_clip_pass=disable_sigma_clip_pass,
                           sigma_clip_threshold=sigma_clip_threshold,
                           resume_stage=resume_stage,
                           sigma_clip_second_pass_mode=sigma_clip_second_pass_mode,
                           z_range=z_range,
                           resume=model_resume, speed=speed, N=N,
                           prefix=prefix, uniform_redshift_distribution=uniform_redshift_distribution,
                           completeness_sim_file=None,
                           completeness_mode="2d",
                           completeness_magnitude="dereddened",
                           compare_sigma_only=compare_sigma_only,
                           minimal_plots=minimal_plots,
                           plot_completeness=False,
                           disable_ceph_dist_calibration=disable_ceph_dist_calibration,
                           use_planck_h0_prior=use_planck_h0_prior,
                           use_planck_om_prior=use_planck_om_prior,
                           prior_profile=prior_profile,
                           use_alpha_lambda_term=use_alpha_lambda_term,
                           use_eta_sigma_term=use_eta_sigma_term,
                           use_redshift_mean_term=use_redshift_mean_term,
                           use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                           use_redshift_log_f_term=use_redshift_log_f_term,
                           light_curve_uncertainty_mode="covariance",
                           early_de_guard=early_de_guard,
                           agn_pivot_context=None,
                           bright_subsample_cut=None,
                           bright_subsample_plot_data=None,
                           skip_debiased_residual_plot=skip_debiased_residual_plot,
                           df_agn_completeness_parent=None)
            samples_sna, model_labels_sna, dm_interp_sna, logZ_sna, logZerr_sna, debiased_residuals_sna, age_sna, age_sna_err = r
        if not compare_sigma_only and not minimal_plots and not only_agn:
            plot_cosmo_corner(samples_sna, samples_joint, cosmo_model, z_pivot_sna, z_pivot_agn, show=False, 
                              plot_path=compare_plot_path, speed=speed,
                              gauss_sigma=1.5, kde_bw_scale=1.5, include_alpha_beta=False,
                              use_alpha_lambda_term=use_alpha_lambda_term,
                              use_eta_sigma_term=use_eta_sigma_term,
                              use_redshift_mean_term=use_redshift_mean_term,
                              use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                              use_redshift_log_f_term=use_redshift_log_f_term)
            plot_cosmo_corner(samples_sna, samples_joint, cosmo_model, z_pivot_sna, z_pivot_agn, show=False, 
                              plot_path=compare_plot_path, speed=speed,
                              gauss_sigma=1.5, kde_bw_scale=1.5, include_alpha_beta=True,
                              use_alpha_lambda_term=use_alpha_lambda_term,
                              use_eta_sigma_term=use_eta_sigma_term,
                              use_redshift_mean_term=use_redshift_mean_term,
                              use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                              use_redshift_log_f_term=use_redshift_log_f_term)
        
        cosmo_models_sna_result_dict[cosmo_model]['logZ'] = logZ_sna
        cosmo_models_sna_result_dict[cosmo_model]['logZerr'] = logZerr_sna
        cosmo_models_sna_result_dict[cosmo_model]['age'] = age_sna
        cosmo_models_sna_result_dict[cosmo_model]['age_err'] = age_sna_err



        r_sna = None
        if not only_agn:
            r_sna = extract_cosmo_results_from_samples(
                samples_sna,
                cosmo_model,
                True,
                logZ_tuple=(logZ_sna, logZerr_sna),
                format_for_latex=True,
                value_fmt="{:.2f}",
                use_alpha_lambda_term=use_alpha_lambda_term,
                use_eta_sigma_term=use_eta_sigma_term,
                use_redshift_mean_term=use_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=use_redshift_log_f_term,
            )
        r_joint   = extract_cosmo_results_from_samples(
            samples_joint,
            cosmo_model,
            False,
            only_agn=only_agn,
            logZ_tuple=(logZ_joint, logZerr_joint),
            format_for_latex=True,
            value_fmt="{:.2f}",
            use_alpha_lambda_term=use_alpha_lambda_term,
            use_eta_sigma_term=use_eta_sigma_term,
            use_redshift_mean_term=use_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=use_f_agn_psf_2500_sigmoid_term,
        use_f_agn_psf_2500_flux_fraction_term=use_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=use_redshift_log_f_term,
        )

        cosmo_model_joint_samples[cosmo_model] = samples_joint
        if not only_agn:
            cosmo_model_sna_samples[cosmo_model] = samples_sna
            results_latex.append(r_sna)
        results_latex.append(r_joint)

        cosmo_models_result_dict[cosmo_model] |= dict(N=N, z_i=z_range[0], z_f=z_range[1])

        for i, key in enumerate(model_labels_joint):
            median, err, lower, upper = sym_percentile(samples_joint[:, i])
            cosmo_models_result_dict[cosmo_model][key] = median
            cosmo_models_result_dict[cosmo_model][f"{key}_err"] = err
            cosmo_models_result_dict[cosmo_model][f"{key}_err_lower"] = lower
            cosmo_models_result_dict[cosmo_model][f"{key}_err_upper"] = upper

        if not only_agn:
            for i, key in enumerate(model_labels_sna):
                median, err, lower, upper = sym_percentile(samples_sna[:, i])
                cosmo_models_sna_result_dict[cosmo_model][key] = median
                cosmo_models_sna_result_dict[cosmo_model][f"{key}_err"] = err
                cosmo_models_sna_result_dict[cosmo_model][f"{key}_err_lower"] = lower
                cosmo_models_sna_result_dict[cosmo_model][f"{key}_err_upper"] = upper

    compare_r = compare_models_by_log_evidence_all(df_agn, cosmo_models_result_dict, write_path=f"{compare_plot_path}/")
    compare_r_sna = None
    if not only_agn:
        is_calib_bool = np.asarray(df_pantheon['IS_CALIBRATOR'], dtype=bool)
        sn_fit_mask = (df_pantheon['zHD'] > 0.01) | is_calib_bool
        compare_r_sna = compare_models_by_log_evidence_all(
            df_agn,
            cosmo_models_sna_result_dict,
            write_path=f"{compare_plot_path}/",
            sample_label="SNe Ia",
            sample_count=int(np.count_nonzero(sn_fit_mask)),
            output_filename="compare_all_models_sn_only.txt",
        )
    write_results_tex_variables(df_agn, df_agn_all, df_pantheon, z_range, 
                                cosmo_model_joint_samples, cosmo_model_sna_samples, 
                                compare_r, compare_plot_path, 
                                result_prefix=result_prefix, cosmo_models_result_dict=cosmo_models_result_dict,
                                cosmo_models_sna_result_dict=cosmo_models_sna_result_dict,
                                compare_r_sna=compare_r_sna,
                                agn_pivot_context=agn_pivot_context,
                                agn_xray_counts=agn_xray_counts,
                                bright_subsample_cut=bright_subsample_cut,
                                use_redshift_mean_term=use_redshift_mean_term,
                                use_f_agn_psf_2500_sigmoid_term=(
                                    use_f_agn_psf_2500_sigmoid_term
                                ),
                                use_f_agn_psf_2500_flux_fraction_term=(
                                    use_f_agn_psf_2500_flux_fraction_term
                                ))

    cosmo_output_dir = get_qvc_result_dir() / "cosmo" / prefix
    cosmo_output_dir.mkdir(parents=True, exist_ok=True)
    save_cosmo_results_hdf5(
        str(cosmo_output_dir / f"cosmo_results_{compare_run_tag}.hdf5"),
        cosmo_models_result_dict
    )
    
    print("================================================================\n\n")
    return cosmo_models_result_dict, cosmo_model_joint_samples, results_latex, compare_r


def summarize_single_cosmo_result(
    samples,
    model_labels,
    *,
    logZ,
    logZerr,
    age,
    age_err,
    N,
    z_range,
):
    """Build the compact per-model record used by grid-summary HDF5 files."""

    samples = np.asarray(samples)
    if samples.ndim != 2 or samples.shape[1] != len(model_labels):
        raise ValueError(
            "Single-run samples and model labels must have matching parameter dimensions."
        )

    result = {
        "logZ": logZ,
        "logZerr": logZerr,
        "age": age,
        "age_err": age_err,
        "N": N,
        "z_i": z_range[0],
        "z_f": z_range[1],
    }
    for index, key in enumerate(model_labels):
        median, err, lower, upper = sym_percentile(samples[:, index])
        result[key] = median
        result[f"{key}_err"] = err
        result[f"{key}_err_lower"] = lower
        result[f"{key}_err_upper"] = upper
    return result


def save_single_cosmo_results(prefix, mode_tag, models_dict):
    """Persist a single-mode multi-model summary alongside posterior checkpoints."""

    output_dir = get_qvc_result_dir() / "cosmo" / prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"cosmo_results_single_{mode_tag}.hdf5"
    save_cosmo_results_hdf5(str(output_path), models_dict)
    return output_path


def configure_completeness_run_args(args):
    """Validate AGN selection modes, or ignore them for direct SNe-only fits."""
    if args.only_sna:
        args.disable_completeness = True
        args.plot_completeness = False
        args.bright_subsample_completeness_min = None
        args.completeness_map_groups = "single"
        args.completeness_map_groups_explicit = False
        args.completeness_mode = "2d"
        args.completeness_magnitude = "dereddened"
        args.completeness_lf_model = "shen"
        args.selection_attenuation_mode = "fixed-offset"
        args.light_curve_uncertainty_mode = "covariance"
        args.completeness_smooth_sigma_mag = None
        args.completeness_smooth_sigma_z = None
        return
    if args.bright_subsample_completeness_min is not None:
        if not (0.0 < args.bright_subsample_completeness_min <= 1.0):
            raise ValueError("--bright-subsample-completeness-min must lie in (0, 1].")
        if args.bright_subsample_margin < 0.0:
            raise ValueError("--bright-subsample-margin must be nonnegative.")
        if args.disable_completeness:
            raise ValueError(
                "--bright-subsample-completeness-min needs the completeness map; "
                "do not combine it with --disable_completeness."
            )
        if args.completeness_mode != "2d":
            raise NotImplementedError(
                "--bright-subsample-completeness-min supports only --completeness_mode 2d."
            )
        if args.run not in {"single", "full"} or args.use_jax:
            raise NotImplementedError(
                "--bright-subsample-completeness-min supports only the NumPy/Dynesty --run single or full pipelines."
            )
    requested = getattr(args, "completeness_map_groups", None)
    args.completeness_map_groups_explicit = requested is not None
    missing = []
    if args.disable_completeness:
        missing.append("completeness is disabled")
    if args.bright_subsample_completeness_min is None:
        missing.append("no --bright-subsample-completeness-min")
    if args.completeness_mode != "2d":
        missing.append(f"--completeness_mode {args.completeness_mode} (needs 2d)")
    if getattr(args, "completeness_magnitude_support_mode", "hard-cut") == "tails":
        missing.append("--completeness-magnitude-support-mode tails (needs hard-cut)")
    if args.use_jax or args.run not in {"single", "full"}:
        missing.append("only the NumPy/Dynesty --run single or full pipelines are supported")
    if requested is None:
        args.completeness_map_groups = DEFAULT_COMPLETENESS_MAP_GROUPS
        if missing and args.completeness_map_groups != "single":
            print(
                "[NOTICE] Completeness map groups: falling back from the default "
                f"'{args.completeness_map_groups}' to 'single' because "
                + "; ".join(missing) + "."
            )
            args.completeness_map_groups = "single"
    else:
        args.completeness_map_groups = normalize_completeness_map_groups(requested)
        if args.completeness_map_groups != "single" and missing:
            raise NotImplementedError(
                f"--completeness-map-groups {args.completeness_map_groups} requires the 2D "
                "hard-cut completeness map with --bright-subsample-completeness-min in the "
                "NumPy/Dynesty single/full pipeline; " + "; ".join(missing) + "."
            )
    if args.selection_attenuation_mode == "joint-posterior" and (
        args.run not in {"single", "full"} or args.use_jax
    ):
        raise NotImplementedError(
            "joint-posterior selection attenuation currently supports only "
            "the default non-JAX single or full Hubble runs."
        )
    if args.completeness_lf_model != "shen" and (
        args.run not in {"single", "full"} or args.use_jax
    ):
        raise NotImplementedError(
            "Empirical completeness LF selection currently supports only "
            "the default non-JAX single or full Hubble runs."
        )


def validate_plot_mode_args(args):
    """Validate plot modes and enable completeness diagnostics for the full suite."""
    if getattr(args, "plot_completeness", False):
        if args.skip_plots or args.compare_sigma_only:
            raise ValueError("--plot-completeness cannot be combined with --skip_plots or --compare_sigma_only.")
    if args.minimal_plots and args.skip_plots:
        raise ValueError("--minimal-plots cannot be combined with --skip_plots.")
    if args.minimal_plots and args.compare_sigma_only:
        raise ValueError("--minimal-plots cannot be combined with --compare_sigma_only.")
    if args.minimal_plots and args.only_sna:
        raise ValueError("--minimal-plots cannot be used with a direct --only_sna run.")
    if args.minimal_plots and args.use_jax:
        raise ValueError("--minimal-plots is not supported with --use_jax.")
    args.plot_completeness = bool(
        (
            getattr(args, "plot_completeness", False)
            or not args.minimal_plots
        )
        and not args.skip_plots
        and not args.compare_sigma_only
        and not args.only_sna
        and not getattr(args, "disable_completeness", False)
    )


def render_hubble_mode_table(args):
    """Return a concise audit table of scientifically consequential modes."""
    if args.only_sna:
        sample = "SNe Ia only"
    elif args.only_agn:
        sample = "AGN only"
    else:
        sample = "joint AGN + SNe Ia"

    agn_inactive = "inactive (SNe-only)"
    if args.only_sna:
        light_curve_uncertainty = agn_inactive
        sigma_host_correction = agn_inactive
        standardization = agn_inactive
        intrinsic_scatter = agn_inactive
        pivot_rule = agn_inactive
    else:
        light_curve_uncertainty = args.light_curve_uncertainty_mode
        sigma_host_correction = (
            "enabled" if args.correct_sigma_uv_host else "disabled"
        )
        regressors = ["log_sigma_uv", "log_tau_uv_rf"]
        if args.fit_alpha_lambda_term:
            regressors.append("alpha_lambda")
        if args.fit_eta_sigma_term:
            regressors.append("eta_sigma")
        if getattr(args, "fit_redshift_mean_term", False):
            regressors.append("gamma_mean_z * log10((1+z)/(1+z_pivot))")
        if args.fit_f_agn_psf_2500_sigmoid_term:
            regressors.append("f_AGN_psf_2500 sigmoid")
        if args.fit_f_agn_psf_2500_flux_fraction_term:
            regressors.append("f_AGN_psf_2500 physical flux fraction")
        standardization = " + ".join(regressors)
        intrinsic_scatter = (
            "redshift-dependent log_f(z)"
            if args.fit_redshift_log_f_term
            else "constant log_f"
        )
        pivot_rule = (
            "exact log-space medians"
            if getattr(args, "disable_pivot_rounding", False)
            else "rounded sigma/tau medians"
        )

    if not args.only_sna and getattr(args, "agn_sigma_pivot", None) is not None:
        pivot_rule = f"fixed: sigma={args.agn_sigma_pivot:g} mag, tau={args.agn_tau_pivot:g} rest-frame days"

    if args.disable_completeness:
        completeness = "disabled"
        selection_attenuation = "inactive (completeness disabled)"
    else:
        completeness = (
            f"{args.completeness_mode}; m2500={args.completeness_magnitude}; "
            f"LF={args.completeness_lf_model}; "
            f"support={getattr(args, 'completeness_magnitude_support_mode', 'hard-cut')}; "
            f"smooth=({os.environ.get(COMPLETENESS_SMOOTH_SIGMA_MAG_ENV, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG)} mag, "
            f"{os.environ.get(COMPLETENESS_SMOOTH_SIGMA_Z_ENV, DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z)} z)"
        )
        selection_attenuation = args.selection_attenuation_mode

    bright_min = getattr(args, "bright_subsample_completeness_min", None)
    if args.only_sna or bright_min is None:
        bright_subsample = "off (full selected sample)"
    else:
        bright_subsample = (
            f"only AGN >= {getattr(args, 'bright_subsample_margin', 1.0):g} mag brighter "
            f"than the completeness >= {bright_min:g}"
            + (" (absolute)" if getattr(args, "bright_subsample_absolute", False) else " x peak")
            + " limit; hard cut in the likelihood"
        )
    if args.disable_sigma_clip_pass:
        sigma_clipping = "disabled"
    else:
        sigma_clipping = (
            f"two-pass; |mu_zscore| < {args.sigma_clip_threshold:g}; "
            f"pass2={args.sigma_clip_second_pass_mode}"
        )

    sn_covariance = (
        "inactive (AGN-only)"
        if args.only_agn
        else ("diagonal" if args.disable_full_covariance else "full")
    )
    rows = [
        {"mode": "inference engine", "setting": "JAX / NumPyro" if args.use_jax else "NumPy / Dynesty"},
        {"mode": "sample", "setting": sample},
        {"mode": "cosmology", "setting": ", ".join(args.cosmo_models)},
        {
            "mode": "prior profile",
            "setting": getattr(args, "prior_profile", DEFAULT_PRIOR_PROFILE),
        },
        {"mode": "cumulative cut tier", "setting": args.cut_tier},
        {"mode": "Hubble m2500", "setting": args.magnitude_convention},
        {"mode": "LC sigma/tau uncertainty", "setting": light_curve_uncertainty},
        {"mode": "post-hoc sigma host correction", "setting": sigma_host_correction},
        {"mode": "AGN standardization", "setting": standardization},
        {"mode": "AGN observable pivots", "setting": pivot_rule},
        {"mode": "intrinsic scatter", "setting": intrinsic_scatter},
        {"mode": "completeness", "setting": completeness},
        {"mode": "selection attenuation", "setting": selection_attenuation},
        {"mode": "bright-subsample diagnostic", "setting": bright_subsample},
        {"mode": "sigma clipping", "setting": sigma_clipping},
        {"mode": "SN covariance", "setting": sn_covariance},
    ]
    return "HUBBLE ANALYSIS MODES\n" + render_ascii_table(
        rows,
        (("mode", "mode"), ("setting", "active setting")),
    )


if __name__ == "__main__":
    #global _sna_LogdetCov, _sna_L, _sna_Lower

    parser = argparse.ArgumentParser(description="Run Hubble fit pipeline.", allow_abbrev=True)
    parser.add_argument("agn_data_filepath", type=str, help="Path to AGN data file")
    parser.add_argument("--force_populate_fields", action="store_true", help="Force populate fields")
    parser.add_argument("--cosmo_models", type=str, nargs='+',  default=["FlatwCDM"], 
                        choices=["FlatwCDM", "Flatw0waCDM", "FlatLambdaCDM", "FlatwpwaCDM"],
                        help="Cosmological models list (default: FlatwCDM)")
    parser.add_argument("--disable_completeness", action="store_true", default=False, help="Enable completeness correction (default: True)")
    parser.add_argument("--disable_full_covariance", action="store_true", default=False, help="Use full covariance matrix for SNIa likelihood (default: False)")
    parser.add_argument(
        "--disable_ceph_dist_calibration",
        action="store_true",
        default=False,
        help="Disable the Pantheon calibrator CEPH_DIST replacement and switch the H0 prior to the Planck 2018 interval.",
    )
    parser.add_argument(
        "--use_planck_h0_prior",
        action="store_true",
        default=False,
        help="Use the Planck 2018 top-hat H0 prior without changing Cepheid distance calibration.",
    )
    parser.add_argument(
        "--use_planck_om_prior",
        action="store_true",
        default=False,
        help="Use the Planck 2018 top-hat Om0 prior.",
    )
    parser.add_argument(
        "--prior-profile",
        choices=PRIOR_PROFILE_CHOICES,
        default=DEFAULT_PRIOR_PROFILE,
        help=(
            "Named top-hat prior profile. centered_lcdm uses "
            "M0_agn=[-26,-18], w0=[-3,1], and wa=[-30,30] where applicable. "
            "centered_lcdm_om01 changes only the default Om0 prior to [0,1]."
        ),
    )
    parser.add_argument(
        "--early-de-guard",
        action="store_true",
        default=False,
        help="Reject Flatw0waCDM samples with w0 + wa >= 0. Disabled by default.",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        nargs="*",
        default=False,
        help=(
            "Resume previous MCMC run(s). With no paths, each model uses its default checkpoint. "
            "With explicit paths, pass one H5 path per --cosmo_models entry."
        ),
    )
    resume_group.add_argument(
        "--resume-if-exists",
        "--resume_if_exists",
        nargs="*",
        default=None,
        help=(
            "Use an existing checkpoint when available, otherwise start a fresh fit. "
            "With no paths, each model checks its default checkpoint. With explicit "
            "paths, pass one H5 path per --cosmo_models entry."
        ),
    )
    parser.add_argument(
        "--resume_stage",
        type=str,
        choices=["both", "pass1", "pass2"],
        default="both",
        help="For two-pass sigma clipping, choose which stage to resume: overall workflow ('both'), only the first pass ('pass1'), or only the second pass using embedded pass-1 state ('pass2'). Ignored when two-pass sigma clipping is disabled.",
    )
    parser.add_argument("--run", type=str, choices=["full", "single"], default="single", help="Run mode: compare_models, compare_sna, full, or single (default: single)")
    parser.add_argument(
        "--speed",
        type=str,
        choices=SPEED_CHOICES,
        default="production",
        help=(
            "Sampling speed preset. Preferred names, fastest to slowest: "
            "fastest, quicker, quick, medium, standard, production."
        ),
    )
    parser.add_argument("--N", type=int, default=None, help="Number of AGNs to run (default: all)")
    parser.add_argument("--only_sna", action="store_true", default=False, help="Run SNIa-only fit (default: False)")
    parser.add_argument("--only_agn", action="store_true", default=False, help="Run AGN-only fit with the Supernova likelihood and M0_sn disabled (default: False)")
    spectra_group = parser.add_mutually_exclusive_group(required=True)
    spectra_group.add_argument(
        "--spectra_fit_csv",
        type=str,
        nargs="+",
        help=(
            "Path(s) to CSV output from fit_spectra_jaxsedfit_joint.py. "
            "Legacy spectral-fit formats are not supported."
        ),
    )
    spectra_group.add_argument(
        "--spectra_fit_h5",
        type=str,
        nargs="+",
        help="Path(s) to versioned JAXSEDFit joint spectral HDF5 catalogs.",
    )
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
        "--magnitude-convention",
        type=str,
        choices=["dereddened", "attenuated"],
        required=True,
        help=(
            "Choose whether the Hubble workflow uses the joint SED fit's "
            "dereddened or attenuated-model 2500-A magnitude."
        ),
    )
    parser.add_argument(
        "--spectra_sdss_run2d",
        type=str,
        choices=["all", "v5_13_2", "26"],
        default="all",
        help="Optional SDSS_RUN2D filter for spectra-matched AGN rows. Applies only when cuts are enabled.",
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
        "--cut-tier",
        dest="cut_tier",
        type=normalize_cut_tier,
        choices=CUT_TIER_CHOICES,
        default="2",
        help="Maximum AGN cut tier: none, 0 (eligibility), 1 (fit quality), or 2 (science parameters).",
    )
    parser.add_argument("--plot-completeness", action="store_true", default=False,
                        help="Include completeness maps, count/cut audits and correction diagnostics with --minimal-plots; enabled automatically for the full plot suite.")
    parser.add_argument(
        "--skip-debiased-residual-plot", "--skip_debiased_residual_plot",
        action="store_true", default=False,
        help=("Skip the debiased-residual partial-control atlas and its auxiliary "
              "tables, redshift-wiggle diagnostics (overview, tables, and atlas), "
              "plus parameter-residual diagnostics (rankings, summary, "
              "and atlas); retain other plots and Hubble residual CSVs."),
    )
    parser.add_argument("--skip_plots", action="store_true", default=False, help="Skip plotting steps (default: False)")
    parser.add_argument(
        "--minimal-plots",
        action="store_true",
        default=False,
        help=(
            "Run the normal fit and evidence comparison while retaining only the "
            "debiased Hubble diagram, its residual CSV, the debiased luminosity "
            "plot with residuals, and the Dynesty corner "
            "plot (generated during fresh sampling runs). Without this flag, "
            "generate the full plot suite, including completeness diagnostics; "
            "--skip-debiased-residual-plot still suppresses the residual atlas."
        ),
    )
    parser.add_argument(
        "--compare_sigma_only",
        action="store_true",
        default=False,
        help="Run the full fit and evidence calculation, but skip non-essential plots and keep only text/console model-comparison sigma outputs.",
    )
    parser.add_argument("--exclude_object_ids_csv", type=str, nargs='+', default=[], help="Path(s) to CSV file(s) containing object IDs to exclude")
    parser.add_argument("--residuals_sigma_clip", type=float, default=None, help="Optional residual cut value to exclude outliers (default: None)")
    parser.add_argument("--residuals_csv", type=str, default=None, help="Path to CSV file containing residuals for outlier exclusion (default: None)")
    parser.add_argument(
        "--disable_sigma_clip_pass",
        action="store_true",
        default=False,
        help="Disable the internal second-pass AGN sigma-clipping rerun. By default the sigma-clip pass pathway runs.",
    )
    parser.add_argument(
        "--sigma_clip_threshold",
        type=float,
        default=3.0,
        help="Absolute mu_zscore clipping threshold for internal two-pass Hubble fitting (default: 3.0).",
    )
    parser.add_argument(
        "--sigma_clip_second_pass_mode",
        type=str,
        choices=SIGMA_CLIP_SECOND_PASS_MODES,
        default="warm",
        help=(
            "Second-stage behavior after sigma clipping: 'warm' seeds a small approximate "
            "top-up run from the pass-1 posterior; 'fresh' reruns the clipped fit from the prior."
        ),
    )
    parser.add_argument("--agn_calibrators", type=str, default=None, help="Path to H5 or CSV file containing AGN data to use as calibrators (default: None)")
    parser.add_argument("--prefix", type=str, default="default", help="Prefix directory under plots/hubble/ and results/, and result variable prefix.")
    parser.add_argument("--result_prefix", type=str, default="", help="Prefix for result variable names in LaTeX output (default: empty string)")
    parser.add_argument("--z_range", type=float, nargs=2, default=[0.44, 3.16], 
                        help="Redshift range for AGN data (default: [0.44, 3.16])")
    parser.add_argument("--uniform_redshift_distribution", action="store_true", default=False, help="Select AGN subset with uniform redshift distribution (default: False)")
    parser.add_argument(
        "--disable-pivot-rounding",
        action="store_true",
        default=False,
        help=(
            "Use the exact median of each fitted AGN observable as its pivot. "
            "By default, the sigma and tau medians are rounded in linear units."
        ),
    )
    parser.add_argument(
        "--completeness_sim_file",
        type=str,
        default=DEFAULT_COMPLETENESS_SIM_FILE,
        help="Optional mock catalog HDF5 override. If omitted, generate a fresh mock catalog for each run.",
    )
    parser.add_argument(
        "--completeness_mode",
        type=str,
        choices=list(VALID_COMPLETENESS_MODES),
        default="2d",
        help="Completeness model to use: 2D p(det|m,z), 3D p(det|m,z,f_host_2500_psf), or 4D p(det|m,z,f_host_2500_psf,alpha_lambda).",
    )
    parser.add_argument(
        "--completeness_magnitude",
        type=str,
        choices=list(VALID_COMPLETENESS_MAGNITUDES),
        default=None,
        help=(
            "m_2500 definition used by the completeness model and, with "
            "--eiv-mode latent-lf, as the selection magnitude of the parent LF: "
            "'dereddened' or 'attenuated'. Default: 'attenuated' with "
            "--eiv-mode latent-lf (the survey selects on the observed, "
            "attenuated magnitude), 'dereddened' with --eiv-mode none."
        ),
    )
    parser.add_argument(
        "--completeness-magnitude-support-mode",
        choices=list(COMPLETENESS_MAGNITUDE_SUPPORT_MODES),
        default=DEFAULT_COMPLETENESS_MAGNITUDE_SUPPORT_MODE,
        help=(
            "Magnitude selection support: 'tails' uses the physical 14--32 "
            "guard with map extrapolation; 'hard-cut' retains 17.0--27.0."
        ),
    )
    parser.add_argument(
        "--completeness_lf_model",
        choices=list(COMPLETENESS_LF_MODELS),
        default="shen",
        help=(
            "Luminosity function used when a fresh completeness mock is "
            "generated. Empirical Type-1 models require "
            "--completeness_magnitude attenuated."
        ),
    )
    parser.add_argument(
        "--correct-sigma-uv-host",
        action="store_true",
        default=False,
        help="Correct log_sigma_uv using f_host_2500, propagate f_host_2500_err into log_sigma_uv_std_psd, and save diagnostics plots.",
    )
    parser.add_argument(
        "--selection-attenuation-mode",
        choices=SELECTION_ATTENUATION_MODES,
        default="fixed-offset",
        help=(
            "Selection attenuation treatment. 'joint-posterior' marginalizes "
            "the simple 2D completeness integral over paired spectra-v3 draws."
        ),
    )
    parser.add_argument(
        "--light-curve-uncertainty-mode",
        choices=LIGHT_CURVE_UNCERTAINTY_MODES,
        default="covariance",
        help=(
            "Treatment of log_sigma_uv/log_tau_uv_rf uncertainty. "
            "'covariance' keeps the existing Gaussian covariance propagation "
            "(default); 'posterior-draws' marginalizes the Dynesty likelihood "
            "over the paired compact light-curve posterior draws."
        ),
    )
    parser.add_argument(
        "--eiv-mode",
        "--eiv_mode",
        dest="eiv_mode",
        choices=EIV_MODES,
        default=None,
        help=(
            "AGN likelihood. 'latent-lf' (default) is the errors-in-variables "
            "likelihood: latent true regressors and luminosities with the "
            "completeness-mock parent LF as population prior, intrinsic scatter "
            "in log sigma at fixed L (eiv_log_eta; no magnitude scatter term), "
            "and the selection-free conditional likelihood "
            "p(x_obs | m, z) (see qvc.hubble.hubble_eiv_lf). The redshift term "
            "tau_z of the mean log timescale is fixed at 0; set the environment "
            "variable QVC_EIV_TAU_Z_FIXED=free to sample it (eiv_tau_z, uniform "
            "in [-5, 5]) or to a number to fix it there. It requires --run "
            "single, the NumPy/Dynesty backend, covariance light-curve "
            "uncertainties, --selection-attenuation-mode fixed-offset, "
            "completeness enabled, no --agn_calibrators and none of the extra "
            "standardization terms. 'none' is the forward likelihood (the "
            "default before the EIV likelihood). SN-only fits (--only_sna) use "
            "'none' when the option is not given."
        ),
    )
    parser.add_argument(
        "--eiv-free-error-scale",
        action="store_true",
        default=False,
        help="With --eiv-mode latent-lf, sample a global scale of the light-curve covariance.",
    )
    parser.add_argument(
        "--fit_alpha_lambda_term",
        action="store_true",
        default=False,
        help="Fit an additional linear alpha_lambda term in the AGN standardization relation.",
    )
    parser.add_argument(
        "--fit_eta_sigma_term",
        action="store_true",
        default=False,
        help="Fit an additional linear eta_sigma term in the AGN standardization relation.",
    )
    parser.add_argument(
        "--fit_f_agn_psf_2500_sigmoid_term",
        action="store_true",
        default=False,
        help=(
            "Fit a pivot-anchored sigmoid correction in the raw PSF AGN "
            "fraction at 2500 Angstrom."
        ),
    )
    parser.add_argument(
        "--fit_f_agn_psf_2500_flux_fraction_term",
        action="store_true",
        default=False,
        help=(
            "Fit a one-parameter, pivot-anchored physical flux-fraction "
            "correction in the raw PSF AGN fraction at 2500 Angstrom."
        ),
    )
    parser.add_argument(
        "--fit_redshift_mean_term", "--fit-redshift-mean-term",
        action="store_true", default=False,
        help="Fit mean absolute-magnitude evolution gamma_mean_z * log10((1+z)/(1+z_pivot)); gamma prior [-20,20], pivot is the fitted-sample median z.",
    )
    parser.add_argument(
        "--fit_redshift_log_f_term",
        action="store_true",
        default=False,
        help="Fit log_f(z) = log_f0 + gamma_f * log10((1+z)/(1+z_pivot)).",
    )
    parser.add_argument(
        "--use_jax",
        action="store_true",
        default=False,
        help="Use the experimental JAX/NumPyro nested-sampling pipeline instead of the default Dynesty pipeline.",
    )
    parser.add_argument(
        "--resume_replot_with_cuts",
        action="store_true",
        default=False,
        help=(
            "Load posterior samples from --resume, remap saved per-AGN debias arrays by object_id "
            "to the current cut AGN sample, and regenerate plots without rerunning sampling."
        ),
    )

    from qvc.hubble.completeness_grid import add_grid_arguments
    add_grid_arguments(parser)
    parser.add_argument(
        "--completeness-smooth-sigma-mag",
        "--completeness_smooth_sigma_mag",
        type=float,
        default=None,
        help=(
            "Map-sensitivity test: Gaussian smoothing width in magnitude for the "
            f"completeness histograms (default {DEFAULT_COMPLETENESS_SMOOTH_SIGMA_MAG}; "
            f"overrides {COMPLETENESS_SMOOTH_SIGMA_MAG_ENV})."
        ),
    )
    parser.add_argument(
        "--completeness-smooth-sigma-z",
        "--completeness_smooth_sigma_z",
        type=float,
        default=None,
        help=(
            "Map-sensitivity test: Gaussian smoothing width in redshift for the "
            f"completeness histograms (default {DEFAULT_COMPLETENESS_SMOOTH_SIGMA_Z}; "
            f"overrides {COMPLETENESS_SMOOTH_SIGMA_Z_ENV})."
        ),
    )
    parser.add_argument(
        "--bright-subsample-completeness-min",
        "--bright_subsample_completeness_min",
        type=float,
        default=None,
        help=(
            "Bright-subsample diagnostic: keep only AGN whose selection "
            "magnitude is brighter than the faintest magnitude at which the "
            "2D completeness map still exceeds this value at their redshift, "
            "minus --bright-subsample-margin. The likelihood then models the "
            "cut as a hard selection. Omit to disable."
        ),
    )
    parser.add_argument(
        "--completeness-map-groups",
        "--completeness_map_groups",
        choices=COMPLETENESS_MAP_GROUP_MODES,
        default=None,
        help=(
            "Completeness maps per target selection. 'spectrograph' (default): one "
            f"map per spectrum source ({SPECTROGRAPH_GROUP_RULE}), each from the same "
            "mock and that group's parent subsample, with its own bright-subsample "
            "cut; each object uses its own group's map and cut. Needs "
            "--bright-subsample-completeness-min, the 2D hard-cut map and spectrum "
            "mjd; when not given explicitly and these are missing, the fit falls "
            "back to 'single' with a notice. 'single': one map from the whole "
            "parent sample."
        ),
    )
    parser.add_argument(
        "--bright-subsample-margin",
        "--bright_subsample_margin",
        type=float,
        default=1.0,
        help="Magnitude margin below the completeness limit for the bright subsample (default 1).",
    )
    parser.add_argument(
        "--bright-subsample-absolute",
        "--bright_subsample_absolute",
        action="store_true",
        default=False,
        help=(
            "Interpret --bright-subsample-completeness-min as an absolute "
            "detection probability. By default it is a fraction of the peak "
            "completeness at each redshift, because the absolute level of the "
            "estimated map only reflects the catalog size relative to the LF mock."
        ),
    )
    parser.add_argument("--agn-sigma-pivot", type=float, default=None,
                        help="Fixed AGN variability-amplitude pivot in mag; requires --agn-tau-pivot.")
    parser.add_argument("--agn-tau-pivot", type=float, default=None,
                        help="Fixed AGN timescale pivot in rest-frame days; requires --agn-sigma-pivot.")
    args = parser.parse_args()
    try:
        validate_fixed_agn_pivots(args.agn_sigma_pivot, args.agn_tau_pivot,
                                  round_pivots=not args.disable_pivot_rounding)
    except ValueError as exc:
        parser.error(str(exc))
    configure_completeness_run_args(args)
    # The completeness-map variants are consumed by the map builder through
    # environment variables (shared with run_hubble.xonsh); the flags set them
    # before any map is built so run tags, checkpoints and the map agree.
    for value, env_name in (
        (args.completeness_smooth_sigma_mag, COMPLETENESS_SMOOTH_SIGMA_MAG_ENV),
        (args.completeness_smooth_sigma_z, COMPLETENESS_SMOOTH_SIGMA_Z_ENV),
    ):
        if value is not None:
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{env_name} override must be finite and nonnegative; got {value!r}.")
            os.environ[env_name] = repr(float(value))
    args.speed = normalize_speed(args.speed)

    print("Running Hubble fit with the following settings:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    if args.resume_if_exists is None:
        resume_by_model = normalize_resume_by_model(args.resume, args.cosmo_models)
    else:
        resume_by_model = normalize_resume_if_exists_by_model(
            args.resume_if_exists,
            args.cosmo_models,
        )
    if args.fit_redshift_mean_term and args.use_jax:
        raise ValueError("Mean redshift evolution is supported by Dynesty, not the experimental JAX backend.")
    if args.fit_redshift_mean_term and args.only_sna:
        raise ValueError("--fit_redshift_mean_term requires an AGN likelihood.")
    if args.only_sna and args.only_agn:
        raise ValueError("--only_sna and --only_agn cannot be used together.")
    if (
        args.fit_f_agn_psf_2500_sigmoid_term
        and args.fit_f_agn_psf_2500_flux_fraction_term
    ):
        raise ValueError(
            "--fit_f_agn_psf_2500_sigmoid_term and "
            "--fit_f_agn_psf_2500_flux_fraction_term are mutually exclusive."
        )
    if args.use_jax and args.fit_f_agn_psf_2500_sigmoid_term:
        raise NotImplementedError(
            "--fit_f_agn_psf_2500_sigmoid_term is currently supported only "
            "by the CPU/Dynesty Hubble model and cannot be used with --use_jax."
        )
    if args.use_jax and args.fit_f_agn_psf_2500_flux_fraction_term:
        raise NotImplementedError(
            "--fit_f_agn_psf_2500_flux_fraction_term is currently supported "
            "only by the CPU/Dynesty Hubble model and cannot be used with "
            "--use_jax."
        )
    eiv_mode_given = args.eiv_mode is not None
    args.eiv_mode = resolve_eiv_mode(args.eiv_mode, only_sna=args.only_sna)
    if not eiv_mode_given:
        print(
            f"[EIV] --eiv-mode not given: using {args.eiv_mode!r}"
            + (" (SN-only fit)." if args.only_sna else " (the default).")
        )
    if args.completeness_magnitude is None:
        args.completeness_magnitude = "attenuated" if eiv_is_active(args.eiv_mode) else "dereddened"
        if not args.only_sna:
            print(
                f"[EIV] --completeness_magnitude not given: using {args.completeness_magnitude!r} "
                f"(the default for --eiv-mode {args.eiv_mode})."
            )
    elif eiv_is_active(args.eiv_mode) and args.completeness_magnitude == "dereddened":
        print(
            "[EIV] WARNING: --completeness_magnitude dereddened with --eiv-mode latent-lf: the parent LF "
            "then selects on the dereddened magnitude, not on the observed (attenuated) magnitude the "
            "survey selects on."
        )
    if eiv_is_active(args.eiv_mode) and (
        args.use_jax
        or args.run != "single"
        or args.light_curve_uncertainty_mode != "covariance"
        or args.only_sna
        or args.agn_calibrators is not None
        or args.disable_completeness
        or args.selection_attenuation_mode != "fixed-offset"
        or args.fit_alpha_lambda_term
        or args.fit_eta_sigma_term
        or args.fit_redshift_mean_term
        or args.fit_redshift_log_f_term
        or args.fit_f_agn_psf_2500_sigmoid_term
        or args.fit_f_agn_psf_2500_flux_fraction_term
    ):
        raise ValueError(
            "--eiv-mode latent-lf"
            + ("" if eiv_mode_given else " (the default)")
            + " requires --run single, the NumPy/Dynesty "
            "backend, --light-curve-uncertainty-mode covariance, "
            "--selection-attenuation-mode fixed-offset, completeness enabled "
            "(no --disable_completeness), AGN data, no --agn_calibrators and "
            "none of the extra standardization terms (--fit_alpha_lambda_term, "
            "--fit_eta_sigma_term, --fit_redshift_mean_term, "
            "--fit_redshift_log_f_term, --fit_f_agn_psf_2500_*). Pass "
            "--eiv-mode none for the forward likelihood."
        )
    if args.use_jax and args.light_curve_uncertainty_mode != "covariance":
        raise NotImplementedError(
            "--light-curve-uncertainty-mode posterior-draws currently supports "
            "only the default NumPy/Dynesty pipeline."
        )
    validate_plot_mode_args(args)
    print(_wrap_text_in_purple(render_hubble_mode_table(args)))

    if args.disable_full_covariance:
        print("Warning: Running without full covariance may lead to underestimated uncertainties.")
    if args.disable_completeness and not args.only_sna:
        print("Warning: Running without completeness correction may lead to biased results.")
    if args.disable_ceph_dist_calibration:
        print("Warning: Running without CEPH_DIST calibration; using the Planck H0 prior instead.")
    effective_use_planck_h0_prior = args.use_planck_h0_prior or args.disable_ceph_dist_calibration
    if args.use_planck_h0_prior and not args.disable_ceph_dist_calibration:
        print("Using the Planck H0 prior with Cepheid distance calibration enabled.")
    if args.use_planck_om_prior:
        print("Using the Planck Om0 prior.")
    has_resume = any(bool(value) for value in resume_by_model.values())
    if has_resume:
        if args.resume_if_exists is None:
            print("Warning: Resuming previous MCMC run.")
        else:
            print(
                "Resume-if-exists enabled: existing checkpoints will be resumed; "
                "missing checkpoints will start fresh fits."
            )
    if args.resume_replot_with_cuts:
        if not has_resume:
            raise ValueError("--resume_replot_with_cuts requires --resume path/to/posteriors.h5.")
        if args.run != "single":
            raise NotImplementedError("--resume_replot_with_cuts currently supports only --run single.")
        if args.use_jax:
            raise NotImplementedError("--resume_replot_with_cuts is not supported with --use_jax.")

    df_pantheon, _sna_LogdetCov, _sna_L, _sna_Lower = load_pantheon_data()
    agn_plot_path = f"plots/hubble/{args.prefix}"
    cut_report_path = Path(agn_plot_path) / "cut_summary.txt"
    loaded_agn = load_agn_data(args.agn_data_filepath, populate_sdss=args.force_populate_fields,
                           cut_tier=args.cut_tier,
                           residuals_sigma_clip=args.residuals_sigma_clip, residuals_csv=args.residuals_csv,
                           exclude_object_ids_csv=args.exclude_object_ids_csv,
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
                           spectra_sdss_run2d=args.spectra_sdss_run2d,
                           correct_sigma_uv_host=args.correct_sigma_uv_host,
                           light_curve_uncertainty_mode=(
                               args.light_curve_uncertainty_mode
                           ),
                           enforce_completeness_support=not args.disable_completeness,
                           return_completeness_parent=not args.disable_completeness,
                           z_range=tuple(args.z_range), plot_path=agn_plot_path,
                           cut_report_path=cut_report_path,
                           plot_diagnostics=not args.minimal_plots)
    if args.disable_completeness:
        df_agn, df_agn_all = loaded_agn
        df_agn_completeness_parent = df_agn.copy()
    else:
        df_agn, df_agn_all, df_agn_completeness_parent = loaded_agn
    completeness_map_groups = getattr(args, "completeness_map_groups", "single")
    if completeness_map_groups != "single" and not getattr(
        args, "completeness_map_groups_explicit", True
    ):
        problem = next(
            (
                completeness_group_prerequisite_problem(frame)
                for frame in (df_agn, df_agn_completeness_parent)
                if completeness_group_prerequisite_problem(frame)
            ),
            None,
        )
        if problem:
            print(
                "[NOTICE] Completeness map groups: falling back from the default "
                f"'{completeness_map_groups}' to 'single' because {problem}."
            )
            completeness_map_groups = args.completeness_map_groups = "single"
    print(f"Completeness map groups in use: {completeness_map_groups}")
    if completeness_map_groups != "single":
        df_agn = assign_completeness_groups(df_agn, completeness_map_groups)
        df_agn_completeness_parent = assign_completeness_groups(
            df_agn_completeness_parent, completeness_map_groups
        )
        # The pre-cut catalog only feeds plots; rows without an mjd get group -1.
        df_agn_all = assign_completeness_groups(
            df_agn_all, completeness_map_groups, allow_missing=True
        )
        loaded_agn = (df_agn,) + tuple(loaded_agn[1:])
        print(
            f"Completeness map groups: {completeness_map_groups} ({SPECTROGRAPH_GROUP_RULE}); "
            "parent counts "
            + ", ".join(
                f"{name}={int((df_agn_completeness_parent[COMPLETENESS_GROUP_COL] == i).sum())}"
                for i, name in enumerate(("sdss", "boss"))
            )
        )
    if args.minimal_plots:
        # This requested run diagnostic is retained even when the optional
        # diagnostic suite is disabled in load_agn_data.
        spectral_z = pd.to_numeric(df_agn_all["z"], errors="coerce").to_numpy(dtype=float)
        spectral_z = spectral_z[np.isfinite(spectral_z)]
        spectral_xlim = None
        if spectral_z.size:
            z_min, z_max = float(spectral_z.min()), float(spectral_z.max())
            pad = 0.02 * (z_max - z_min) if z_max > z_min else 0.1
            spectral_xlim = (max(0.0, z_min - pad), z_max + pad)
        plot_spectral_fractions_cut_sample(
            df_agn_all, plot_path=agn_plot_path,
            filename="spectral_fractions_vs_redshift_precut.pdf", xlim=spectral_xlim,
        )
        plot_spectral_component_amplitudes(
            df_agn_all, plot_path=agn_plot_path,
            filename="spectral_component_amplitudes_vs_redshift_precut.pdf",
        )
        plot_spectral_fractions_cut_sample(
            df_agn, plot_path=agn_plot_path,
            filename="spectral_fractions_vs_redshift_postcut.pdf", xlim=spectral_xlim,
        )
        plot_spectral_component_amplitudes(
            df_agn, plot_path=agn_plot_path,
            filename="spectral_component_amplitudes_vs_redshift_postcut.pdf",
        )
    bright_subsample_cut = None
    bright_subsample_plot_data = None
    if args.bright_subsample_completeness_min is not None:
        # The cut must be applied before the shared pivot context is built,
        # so build the 2D completeness map here (generating the mock catalog
        # once and reusing it downstream) and filter the fit/plot sample.
        completeness_z_range = resolve_completeness_redshift_support(
            df_agn_completeness_parent, tuple(args.z_range)
        )
        prepared_parent = prepare_completeness_magnitude_columns(
            df_agn_completeness_parent, args.completeness_magnitude
        )
        # Shared preparation uses the first AGN model's destination. The same
        # mock and selection inputs are reused for all subsequent cosmologies.
        bright_plot_path = model_plot_path(
            args.prefix, args.cosmo_models[0], only_agn=args.only_agn
        )
        if args.completeness_sim_file is None:
            args.completeness_sim_file = generate_fresh_completeness_sim_file(
                bright_plot_path,
                area_deg2=estimate_sky_box_area_deg2(df_agn_all),
                z_range=completeness_z_range,
                completeness_magnitude=args.completeness_magnitude,
                lf_model=args.completeness_lf_model,
            )
        completeness_map_groups = getattr(args, "completeness_map_groups", "single")
        if completeness_map_groups == "single":
            bright_completeness_params = _build_completeness_params(
                prepared_parent,
                df_agn_all,
                completeness=True,
                completeness_mode="2d",
                completeness_sim_file=args.completeness_sim_file,
                plot_path=bright_plot_path,
                plot=False,
                completeness_z_range=completeness_z_range,
                magnitude_support_mode=args.completeness_magnitude_support_mode,
            )
            bright_subsample_cut = derive_bright_subsample_cut(
                bright_completeness_params[0],
                bright_completeness_params[1],
                bright_completeness_params[2],
                completeness_min=args.bright_subsample_completeness_min,
                margin=args.bright_subsample_margin,
                relative=not args.bright_subsample_absolute,
            )
        else:
            def _bright_build_map(frame, *, count_scale, plot, plot_path):
                return _build_completeness_params(
                    frame, df_agn_all, completeness=True, completeness_mode="2d",
                    completeness_sim_file=args.completeness_sim_file, plot_path=plot_path,
                    plot=plot, completeness_z_range=completeness_z_range,
                    magnitude_support_mode=args.completeness_magnitude_support_mode,
                    count_scale=count_scale,
                )

            bright_completeness_params, bright_subsample_cut, _, _ = (
                build_grouped_completeness_params(
                    _bright_build_map, prepared_parent,
                    completeness_min=args.bright_subsample_completeness_min,
                    margin=args.bright_subsample_margin,
                    relative=not args.bright_subsample_absolute,
                    group_mode=completeness_map_groups,
                    plot_path=bright_plot_path, plot=False,
                )
            )
            for name, cut in zip(bright_subsample_cut.groups, bright_subsample_cut.cuts):
                print(f"Bright-subsample cut for completeness group {name}:")
                print(cut.summary_frame().round(3).to_string(index=False))
        n_before = len(df_agn)
        df_agn, keep_mask = apply_bright_subsample_cut(
            df_agn, bright_subsample_cut, completeness_magnitude=args.completeness_magnitude
        )
        bright_subsample_plot_data = BrightSubsamplePlotData(
            tuple(bright_completeness_params), loaded_agn[0].copy(), keep_mask.copy()
        )
        bright_summary = summarize_bright_subsample_cut(
            loaded_agn[0], keep_mask, bright_subsample_cut, z_range=tuple(args.z_range)
        )
        print(
            "Bright-subsample diagnostic: kept "
            f"{len(df_agn)} of {n_before} AGN (completeness >= "
            f"{args.bright_subsample_completeness_min:g}"
            + (" absolute" if args.bright_subsample_absolute else " of the per-redshift peak")
            + f", margin {args.bright_subsample_margin:g} mag)."
        )
        print(render_ascii_table(
            [
                {
                    "z_bin": (
                        f"{row.completeness_group} " if hasattr(row, "completeness_group") else ""
                    ) + str(row.z_bin),
                    "n_before": int(row.n_before),
                    "n_kept": int(row.n_kept),
                    "cut_mag": f"{row.bright_cut_magnitude_at_center:.2f}",
                    "peak": f"{row.peak_completeness_at_center:.3f}",
                }
                for row in bright_summary.itertuples(index=False)
            ],
            (
                ("z_bin", "z bin"), ("n_before", "before"), ("n_kept", "kept"),
                ("cut_mag", "bright cut"), ("peak", "peak completeness"),
            ),
        ))
        if len(df_agn) == 0:
            raise ValueError("The bright-subsample cut removed every AGN; relax the margin or completeness minimum.")
    effective_N = args.N
    if args.agn_calibrators:
        if args.agn_calibrators.endswith('.h5'):
            df_calibrators = read_quasars_from_hdf5_flat(args.agn_calibrators)
        elif args.agn_calibrators.endswith('.csv'):
            df_calibrators = pd.read_csv(args.agn_calibrators)
        else:
            raise ValueError("Unsupported file format for agn_calibrators. Use .h5 or .csv")
        df_calibrators = derive_f_agn_psf_2500_columns(df_calibrators)
    else:
        df_calibrators = None

    if args.use_jax:
        if args.run != "single":
            raise NotImplementedError("--use_jax currently supports only --run single.")
        if has_resume:
            raise NotImplementedError("--use_jax does not support --resume yet.")
        if args.agn_calibrators is not None:
            raise NotImplementedError("--use_jax does not support --agn_calibrators yet.")
        from qvc.hubble.hubble_fit_jax import run_single_jax

        agn_pivot_context = _prepare_shared_agn_pivot_context(
            df_agn,
            cosmo_models=args.cosmo_models,
            resume_by_model=resume_by_model,
            z_range=tuple(args.z_range),
            N=effective_N,
            uniform_redshift_distribution=args.uniform_redshift_distribution,
            only_sna=args.only_sna,
            only_agn=args.only_agn,
            speed=args.speed,
            completeness=not args.disable_completeness,
            completeness_mode=args.completeness_mode,
            completeness_magnitude=args.completeness_magnitude,
            disable_ceph_dist_calibration=args.disable_ceph_dist_calibration,
            use_planck_h0_prior=effective_use_planck_h0_prior,
            use_planck_om_prior=args.use_planck_om_prior,
            prior_profile=args.prior_profile,
            use_alpha_lambda_term=args.fit_alpha_lambda_term,
            use_eta_sigma_term=args.fit_eta_sigma_term,
            use_redshift_mean_term=args.fit_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=args.fit_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=args.fit_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=args.fit_redshift_log_f_term,
            disable_sigma_clip_pass=True,
            resume_stage="both",
            prefix=args.prefix,
            light_curve_uncertainty_mode="covariance",
            round_pivots=not args.disable_pivot_rounding,
            agn_sigma_pivot=args.agn_sigma_pivot,
            agn_tau_pivot=args.agn_tau_pivot,
        )
        for cosmo_model in args.cosmo_models:
            run_single_jax(
                df_agn=df_agn,
                df_agn_all=df_agn_all,
                df_pantheon=df_pantheon,
                _sna_L=_sna_L,
                _sna_Lower=_sna_Lower,
                _sna_LogdetCov=_sna_LogdetCov,
                cosmo_model=cosmo_model,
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
                N=effective_N,
                uniform_redshift_distribution=args.uniform_redshift_distribution,
                disable_ceph_dist_calibration=args.disable_ceph_dist_calibration,
                use_planck_h0_prior=effective_use_planck_h0_prior,
                use_planck_om_prior=args.use_planck_om_prior,
                prior_profile=args.prior_profile,
                use_alpha_lambda_term=args.fit_alpha_lambda_term,
                use_eta_sigma_term=args.fit_eta_sigma_term,
                use_redshift_mean_term=args.fit_redshift_mean_term,
                use_redshift_log_f_term=args.fit_redshift_log_f_term,
                early_de_guard=args.early_de_guard,
                agn_pivot_context=agn_pivot_context,
                df_agn_completeness_parent=df_agn_completeness_parent,
            )
    elif args.run == "single" or args.only_sna: # direct SNe-only uses the single pipeline
        cosmo_models_dict = {k: {} for k in args.cosmo_models}
        agn_pivot_context = _prepare_shared_agn_pivot_context(
            df_agn,
            cosmo_models=args.cosmo_models,
            resume_by_model=resume_by_model,
            z_range=tuple(args.z_range),
            N=effective_N,
            uniform_redshift_distribution=args.uniform_redshift_distribution,
            only_sna=args.only_sna,
            only_agn=args.only_agn,
            speed=args.speed,
            completeness=not args.disable_completeness,
            completeness_mode=args.completeness_mode,
            completeness_magnitude=args.completeness_magnitude,
            disable_ceph_dist_calibration=args.disable_ceph_dist_calibration,
            use_planck_h0_prior=effective_use_planck_h0_prior,
            use_planck_om_prior=args.use_planck_om_prior,
            prior_profile=args.prior_profile,
            use_alpha_lambda_term=args.fit_alpha_lambda_term,
            use_eta_sigma_term=args.fit_eta_sigma_term,
            use_redshift_mean_term=args.fit_redshift_mean_term,
            use_f_agn_psf_2500_sigmoid_term=args.fit_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=args.fit_f_agn_psf_2500_flux_fraction_term,
            use_redshift_log_f_term=args.fit_redshift_log_f_term,
            disable_sigma_clip_pass=args.disable_sigma_clip_pass,
            resume_stage=args.resume_stage,
            prefix=args.prefix,
            light_curve_uncertainty_mode=args.light_curve_uncertainty_mode,
            resume_replot_with_cuts=args.resume_replot_with_cuts,
            round_pivots=not args.disable_pivot_rounding,
            agn_sigma_pivot=args.agn_sigma_pivot,
            agn_tau_pivot=args.agn_tau_pivot,
            bright_subsample_cut=bright_subsample_cut,
            selection_attenuation_mode=args.selection_attenuation_mode,
        )
        for cosmo_model in args.cosmo_models:
            r = run_single(df_agn=df_agn, df_agn_all=df_agn_all, df_pantheon=df_pantheon, _sna_L=_sna_L, _sna_Lower=_sna_Lower, _sna_LogdetCov=_sna_LogdetCov, 
                           cosmo_model=cosmo_model,
                completeness=not args.disable_completeness, use_full_cov=not args.disable_full_covariance, resume=resume_by_model[cosmo_model], z_range=args.z_range,
                speed=args.speed, N=effective_N, only_sna=args.only_sna, only_agn=args.only_agn,
                uniform_redshift_distribution=args.uniform_redshift_distribution,
                skip_plots=args.skip_plots, residuals_sigma_clip=args.residuals_sigma_clip,
                disable_sigma_clip_pass=args.disable_sigma_clip_pass,
                sigma_clip_threshold=args.sigma_clip_threshold,
                resume_stage=args.resume_stage,
                sigma_clip_second_pass_mode=args.sigma_clip_second_pass_mode,
                df_calibrators=df_calibrators,
                prefix=args.prefix,
                completeness_sim_file=args.completeness_sim_file,
                completeness_mode=args.completeness_mode,
                completeness_magnitude=args.completeness_magnitude,
                completeness_lf_model=args.completeness_lf_model,
                selection_attenuation_mode=args.selection_attenuation_mode,
                light_curve_uncertainty_mode=args.light_curve_uncertainty_mode,
                compare_sigma_only=args.compare_sigma_only,
                minimal_plots=args.minimal_plots,
                plot_completeness=args.plot_completeness,
                disable_ceph_dist_calibration=args.disable_ceph_dist_calibration,
                use_planck_h0_prior=effective_use_planck_h0_prior,
                use_planck_om_prior=args.use_planck_om_prior,
                prior_profile=args.prior_profile,
                use_alpha_lambda_term=args.fit_alpha_lambda_term,
                use_eta_sigma_term=args.fit_eta_sigma_term,
                use_redshift_mean_term=args.fit_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=args.fit_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=args.fit_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=args.fit_redshift_log_f_term,
                early_de_guard=args.early_de_guard,
                resume_replot_with_cuts=args.resume_replot_with_cuts,
                bright_subsample_cut=bright_subsample_cut,
                bright_subsample_plot_data=bright_subsample_plot_data,
                skip_debiased_residual_plot=args.skip_debiased_residual_plot,
                df_agn_completeness_parent=df_agn_completeness_parent,
                agn_pivot_context=agn_pivot_context,
                eiv_mode=args.eiv_mode,
                eiv_free_error_scale=args.eiv_free_error_scale)
            samples_joint, model_labels, dm_interp, logZ_joint, logZerr_joint, debiased_residuals, age, age_err = r
            cosmo_models_dict[cosmo_model] = summarize_single_cosmo_result(
                samples_joint,
                model_labels,
                logZ=logZ_joint,
                logZerr=logZerr_joint,
                age=age,
                age_err=age_err,
                N=effective_N,
                z_range=args.z_range,
            )
        zmin, zmax = args.z_range
        n_tag = "all" if effective_N is None else f"N{effective_N}"
        z_tag = f"z{zmin:.2f}_{zmax:.2f}".replace(".", "p")
        completeness_tag = (
            f"_{args.completeness_mode}_compmag-{args.completeness_magnitude}"
            if not args.disable_completeness
            else "_disable_completeness"
        )
        ceph_tag = "_nocephdist_planckh0" if args.disable_ceph_dist_calibration else ""
        planck_h0_tag = "_planckh0" if effective_use_planck_h0_prior and not args.disable_ceph_dist_calibration else ""
        planck_om_tag = "_planckom" if args.use_planck_om_prior else ""
        prior_profile_tag = (
            "" if args.prior_profile == WA_OFFCENTER_PRIOR_PROFILE
            else f"_prior-{args.prior_profile}"
        )
        alpha_tag = "_alphaLam" if args.fit_alpha_lambda_term else ""
        eta_sigma_tag = "_etaSigma" if args.fit_eta_sigma_term else ""
        fagn_sigmoid_tag = (
            "_fagnPsf2500Sigmoid"
            if args.fit_f_agn_psf_2500_sigmoid_term
            else ""
        )
        fagn_flux_fraction_tag = (
            "_fagnPsf2500FluxFraction"
            if args.fit_f_agn_psf_2500_flux_fraction_term
            else ""
        )
        logf_tag = "_logfz" if args.fit_redshift_log_f_term else ""
        light_curve_uncertainty_tag = (
            "_lcpost128"
            if args.light_curve_uncertainty_mode == "posterior-draws"
            else ""
        )
        pivot_tag = (
            "_pivots-median"
            if args.disable_pivot_rounding and not args.only_sna
            else ""
        )
        mode_tag = _fit_mode_label(args.only_sna, args.only_agn)
        compare_path = f"plots/hubble/{args.prefix}/single_compare_{mode_tag}"
        os.makedirs(compare_path, exist_ok=True)
        if len(cosmo_models_dict) >= 2:
            compare_r = compare_models_by_log_evidence_all(
                df_agn,
                cosmo_models_dict,
                write_path=f"{compare_path}/",
            )
        else:
            print(
                "Skipping evidence comparison because only one cosmology model was requested: "
                f"{args.cosmo_models}"
            )
        output_path = save_single_cosmo_results(
            args.prefix,
            mode_tag,
            cosmo_models_dict,
        )
        print(f"Saved single-run cosmology summary: {output_path}")
    elif args.run == "full":
        run_all(df_agn=df_agn, df_agn_all=df_agn_all, df_pantheon=df_pantheon, _sna_L=_sna_L, _sna_Lower=_sna_Lower, _sna_LogdetCov=_sna_LogdetCov, 
                cosmo_models=args.cosmo_models, skip_plots=args.skip_plots,
                residuals_sigma_clip=args.residuals_sigma_clip,
                disable_sigma_clip_pass=args.disable_sigma_clip_pass,
                sigma_clip_threshold=args.sigma_clip_threshold,
                z_range=args.z_range,
                speed=args.speed, resume=resume_by_model, N=effective_N,
                resume_stage=args.resume_stage,
                sigma_clip_second_pass_mode=args.sigma_clip_second_pass_mode,
                completeness=not args.disable_completeness,
                prefix=args.prefix, result_prefix=args.result_prefix, uniform_redshift_distribution=args.uniform_redshift_distribution,
                completeness_sim_file=args.completeness_sim_file,
                completeness_mode=args.completeness_mode,
                completeness_magnitude=args.completeness_magnitude,
                compare_sigma_only=args.compare_sigma_only,
                minimal_plots=args.minimal_plots,
                plot_completeness=args.plot_completeness,
                disable_ceph_dist_calibration=args.disable_ceph_dist_calibration,
                use_planck_h0_prior=effective_use_planck_h0_prior,
                use_planck_om_prior=args.use_planck_om_prior,
                prior_profile=args.prior_profile,
                only_agn=args.only_agn,
                use_alpha_lambda_term=args.fit_alpha_lambda_term,
                use_eta_sigma_term=args.fit_eta_sigma_term,
                use_redshift_mean_term=args.fit_redshift_mean_term,
                use_f_agn_psf_2500_sigmoid_term=args.fit_f_agn_psf_2500_sigmoid_term,
            use_f_agn_psf_2500_flux_fraction_term=args.fit_f_agn_psf_2500_flux_fraction_term,
                use_redshift_log_f_term=args.fit_redshift_log_f_term,
                light_curve_uncertainty_mode=args.light_curve_uncertainty_mode,
                early_de_guard=args.early_de_guard,
                round_pivots=not args.disable_pivot_rounding,
                agn_sigma_pivot=args.agn_sigma_pivot,
                agn_tau_pivot=args.agn_tau_pivot,
                completeness_lf_model=args.completeness_lf_model,
                selection_attenuation_mode=args.selection_attenuation_mode,
                df_agn_completeness_parent=df_agn_completeness_parent,
                bright_subsample_cut=bright_subsample_cut,
                bright_subsample_plot_data=bright_subsample_plot_data,
                skip_debiased_residual_plot=args.skip_debiased_residual_plot)
    
    print(f"Finished running Hubble fit pipeline for {args.cosmo_models}")
