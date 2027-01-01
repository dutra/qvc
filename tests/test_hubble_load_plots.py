import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
os.chdir(SRC)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qvc.hubble import hubble_plotting, hubble_utils  # noqa: E402


def _minimal_agn_frame(n=10):
    z = np.linspace(0.7, 2.0, n)
    return pd.DataFrame(
        {
            "object_id": [f"obj{i}" for i in range(n)],
            "sdss_name": [f"sdss{i}" for i in range(n)],
            "z": z,
            "dropped_bands": ["" for _ in range(n)],
            "mags_mean_u": np.full(n, 20.5),
            "mags_mean_g": np.full(n, 20.0),
            "mags_mean_r": np.full(n, 19.8),
            "mags_mean_i": np.full(n, 19.7),
            "log_jitter_u": np.full(n, -4.0),
            "log_jitter_g": np.full(n, -4.0),
            "log_jitter_r": np.full(n, -4.0),
            "log_jitter_i": np.full(n, -4.0),
            "dlog_amp_blr_u": np.full(n, -1.0),
            "dlog_amp_blr_g": np.full(n, -1.0),
            "dlog_amp_blr_r": np.full(n, -1.0),
            "dlog_amp_blr_i": np.full(n, -1.0),
            "log_tau_uv_rf": np.full(n, 2.5),
            "SN_MEDIAN_ALL": np.full(n, 3.0),
            "eta_sigma_kl": np.full(n, 0.05),
            "wrms": np.full(n, 0.5),
            "t_rf_length": np.full(n, 2000.0),
            "f_host_2500": np.full(n, 5e-4),
            "f_host_2500_psf": np.full(n, 0.2),
            "f_bc_3000": np.full(n, 0.04),
            "f_fe_uv_3000": np.full(n, 0.08),
            "frac_host_psf_2500": np.full(n, 5e-4),
            "frac_host_psf_2500_err": np.full(n, 2e-4),
            "alpha_lambda": np.full(n, -1.5),
            "variability_chi_sq_red_g": np.full(n, 30.0),
            "log_sigma_uv": np.full(n, -0.6),
            "log_sigma_uv_std_psd": np.full(n, 0.05),
            "log_sigma_uv_bpl": np.full(n, -0.62),
            "log_sigma_uv_bpl_err": np.full(n, 0.06),
            "log_sigma_ls": np.full(n, -0.58),
            "log_sigma_ls_err": np.full(n, 0.05),
            "log_tau_uv_rf_bpl": np.full(n, 2.45),
            "log_tau_uv_rf_bpl_err": np.full(n, 0.09),
            "log_tau_ls": np.full(n, 2.52),
            "log_tau_ls_err": np.full(n, 0.08),
            "apparent_mag_2500": np.linspace(20.0, 21.0, n),
            "apparent_mag_2500_err": np.full(n, 0.01),
            "m_2500_dereddened": np.linspace(20.0, 21.0, n),
            "m_2500_dereddened_err": np.full(n, 0.01),
            "m_2500_attenuated_model": np.linspace(20.0, 21.0, n),
            "m_2500_attenuated_model_err": np.full(n, 0.01),
            "chi2_definition": ["fitted_sigma_v1"] * n,
            "sed_reduced_chi2": np.full(n, 1.0),
            "spectroscopy_reduced_chi2": np.full(n, 1.0),
            "joint_reduced_chi2": np.full(n, 1.0),
            "loo_chi2_eff": np.full(n, 1.0),
            "num_divergences": np.zeros(n),
            "ebv_gal": np.full(n, 0.02),
            "ebv_agn": np.full(n, 0.02),
            "a_2500_total": np.full(n, 1.0),
            "m_2500_dereddened_rhat": np.full(n, 1.01),
            "m_2500_attenuated_model_rhat": np.full(n, 1.01),
            "log_tau_uv_rf_rhat": np.full(n, 1.01),
            "log_sigma_uv_rhat": np.full(n, 1.01),
            "SDSS_RUN2D": np.full(n, "v5_13_2"),
            "number_points_g": np.full(n, 300),
            "number_points_r": np.full(n, 300),
            "log_sigma0": np.full(n, -1.2),
            "log_sigma0_err": np.full(n, 0.04),
            "log_amp_delta_blr_u": np.full(n, -0.25),
            "log_amp_delta_blr_u_err": np.full(n, 0.03),
            "log_amp_delta_blr_g": np.full(n, -0.20),
            "log_amp_delta_blr_g_err": np.full(n, 0.03),
            "log_amp_delta_blr_r": np.full(n, -0.15),
            "log_amp_delta_blr_r_err": np.full(n, 0.03),
            "log_amp_delta_blr_i": np.full(n, -0.10),
            "log_amp_delta_blr_i_err": np.full(n, 0.03),
            "log_sigma_band_u": np.full(n, -1.0),
            "log_sigma_band_u_err": np.full(n, 0.04),
            "log_sigma_band_g": np.full(n, -0.95),
            "log_sigma_band_g_err": np.full(n, 0.04),
            "log_sigma_band_r": np.full(n, -0.90),
            "log_sigma_band_r_err": np.full(n, 0.04),
            "log_sigma_band_i": np.full(n, -0.85),
            "log_sigma_band_i_err": np.full(n, 0.04),
            "log_sigma_band_z": np.full(n, -0.80),
            "log_sigma_band_z_err": np.full(n, 0.04),
            "log_tau_band_u_RF": np.full(n, 2.40),
            "log_tau_band_u_RF_err": np.full(n, 0.05),
            "log_tau_band_g_RF": np.full(n, 2.45),
            "log_tau_band_g_RF_err": np.full(n, 0.05),
            "log_tau_band_r_RF": np.full(n, 2.50),
            "log_tau_band_r_RF_err": np.full(n, 0.05),
            "log_tau_band_i_RF": np.full(n, 2.55),
            "log_tau_band_i_RF_err": np.full(n, 0.05),
            "log_tau_band_z_RF": np.full(n, 2.60),
            "log_tau_band_z_RF_err": np.full(n, 0.05),
        }
    )


def _patch_load_agn_plotters(monkeypatch):
    plot_noops = (
        "plot_adf_pvalue_g_diagnostic",
        "plot_alpha_lambda_vs_l2500_by_redshift",
        "plot_alpha_lambda_vs_l2500",
        "plot_alpha_lambda_vs_eta_sigma",
        "plot_alpha_lambda_histogram",
        "plot_alpha_lambda_vs_redshift",
        "plot_blr_amp_vs_redshift_by_band",
        "plot_bc_lag_vs_l2500",
        "plot_blr_line_lags_vs_l2500_fiducial",
        "plot_blr_lag_vs_amp_by_band",
        "plot_blr_lag_vs_redshift_by_band",
        "plot_eta_tau_sigma_vs_redshift",
        "plot_fast_vs_uv_variability",
        "plot_f_host_2500_vs_redshift",
        "plot_g_band_drift_slope_histograms",
        "plot_l2500_vs_eta_sigma_fiducial",
        "plot_l2500_vs_uv_variability_fiducial",
        "plot_linear_trend_vs_redshift",
        "plot_Mi_relation",
        "plot_light_curve_n_points_vs_apparent_mag",
        "plot_cut_diagnostics",
        "plot_m2500_vs_z_colorpanels",
        "plot_spectral_fraction_vs_redshift",
        "plot_spectral_fractions_cut_sample",
        "plot_sf_ref_band_vs_model_g",
        "plot_sf_vs_uv_variability",
        "plot_sigma_bc_vs_frac_bc",
        "plot_sigma_bc_vs_redshift",
        "plot_sigma_tau_err_std_psd_comparison",
        "plot_sigma_tau_vs_lambda_broken_pl_fit",
        "plot_sigma_uv_vs_variability_chi_sq_red_g",
        "plot_sigma_uv_vs_tau_uv_rf",
        "plot_sigma_uv_host_correction",
        "plot_suberlak_style_sigma_tau_fits",
        "plot_tau_sigma_vs_wu_catalog",
        "plot_tau_sigma_vs_redshift",
        "plot_tier1_cuts_vs_redshift",
        "plot_f_host_2500_vs_l2500",
        "plot_blr_diagnostics_summary",
    )
    for name in plot_noops:
        monkeypatch.setattr(hubble_plotting, name, lambda *_args, **_kwargs: None)


def test_load_agn_data_makes_default_combined_tier1_diagnostic(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=4)
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    calls = []
    monkeypatch.setattr(
        hubble_plotting,
        "plot_tier1_cuts_vs_redshift",
        lambda data, **kwargs: calls.append((data.copy(), kwargs)),
    )

    hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="none",
        plot_path=str(tmp_path / "plots"),
    )

    assert len(calls) == 1
    plotted, kwargs = calls[0]
    assert plotted["object_id"].tolist() == frame["object_id"].tolist()
    assert kwargs["filename"] == "tier1_cuts_vs_redshift_precut.pdf"
    assert kwargs["plot_path"] == str(tmp_path / "plots")


def test_load_agn_data_makes_spectral_fraction_pre_and_postcut_plots(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=25)
    monkeypatch.setattr(
        hubble_utils, "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)
    calls = []
    amplitude_calls = []
    monkeypatch.setattr(
        hubble_plotting, "plot_spectral_component_amplitudes",
        lambda data, **kwargs: amplitude_calls.append((data.copy(), kwargs)),
    )
    monkeypatch.setattr(
        hubble_plotting, "plot_spectral_fractions_cut_sample",
        lambda data, **kwargs: calls.append((data.copy(), kwargs)),
    )

    hubble_utils.load_agn_data(
        source_path, magnitude_convention="dereddened", cut_tier="none",
        plot_path=str(tmp_path / "plots"),
    )

    assert [call[1]["filename"] for call in calls] == [
        "spectral_fractions_vs_redshift_precut.pdf",
        "spectral_fractions_vs_redshift_postcut.pdf",
    ]
    assert [len(call[0]) for call in calls] == [25, 25]
    assert calls[0][1]["xlim"] == calls[1][1]["xlim"]


    assert [call[1]["filename"] for call in amplitude_calls] == [
        "spectral_component_amplitudes_vs_redshift_precut.pdf",
        "spectral_component_amplitudes_vs_redshift_postcut.pdf",
    ]
    for (actual, _), (expected, _) in zip(amplitude_calls, calls):
        pd.testing.assert_frame_equal(actual, expected)


def test_load_agn_data_makes_pre_and_postcut_joint_sed_and_blr_plots(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame()
    frame["eta_sigma"] = np.linspace(-0.9, -0.6, len(frame))
    frame["eta_sigma_err"] = np.full(len(frame), 0.2)
    frame["eta_sigma_kl"] = np.linspace(0.0, 1.0, len(frame))
    frame["eta_tau"] = np.full(len(frame), 0.3)
    frame["eta_prior_profile"] = "modified"
    frame["a_2500_total"] = np.zeros(len(frame))
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda df: df)

    captured_calls = []

    def capture_plot(*_args, **kwargs):
        captured_calls.append(kwargs)
        return None

    plot_noops = (
        "plot_adf_pvalue_g_diagnostic",
        "plot_alpha_lambda_vs_l2500_by_redshift",
        "plot_alpha_lambda_vs_l2500",
        "plot_alpha_lambda_vs_eta_sigma",
        "plot_alpha_lambda_histogram",
        "plot_alpha_lambda_vs_redshift",
        "plot_blr_amp_vs_redshift_by_band",
        "plot_bc_lag_vs_l2500",
        "plot_blr_line_lags_vs_l2500_fiducial",
        "plot_blr_lag_vs_amp_by_band",
        "plot_blr_lag_vs_redshift_by_band",
        "plot_eta_tau_sigma_vs_redshift",
        "plot_fast_vs_uv_variability",
        "plot_f_host_2500_vs_redshift",
        "plot_g_band_drift_slope_histograms",
        "plot_l2500_vs_eta_sigma_fiducial",
        "plot_l2500_vs_uv_variability_fiducial",
        "plot_linear_trend_vs_redshift",
        "plot_Mi_relation",
        "plot_light_curve_n_points_vs_apparent_mag",
        "plot_cut_diagnostics",
        "plot_m2500_vs_z_colorpanels",
        "plot_spectral_fraction_vs_redshift",
        "plot_spectral_fractions_cut_sample",
        "plot_sf_ref_band_vs_model_g",
        "plot_sf_vs_uv_variability",
        "plot_sigma_bc_vs_frac_bc",
        "plot_sigma_bc_vs_redshift",
        "plot_sigma_tau_err_std_psd_comparison",
        "plot_sigma_tau_vs_lambda_broken_pl_fit",
        "plot_sigma_uv_vs_variability_chi_sq_red_g",
        "plot_sigma_uv_vs_tau_uv_rf",
        "plot_sigma_uv_host_correction",
        "plot_suberlak_style_sigma_tau_fits",
        "plot_tau_sigma_vs_wu_catalog",
        "plot_tau_sigma_vs_redshift",
        "plot_tier1_cuts_vs_redshift",
    )
    for name in plot_noops:
        monkeypatch.setattr(hubble_plotting, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(hubble_plotting, "plot_f_host_2500_vs_l2500", capture_plot)
    monkeypatch.setattr(hubble_plotting, "plot_alpha_lambda_vs_l2500", capture_plot)
    monkeypatch.setattr(hubble_plotting, "plot_blr_diagnostics_summary", capture_plot)
    monkeypatch.setattr(hubble_plotting, "plot_sigma_tau_vs_lambda_broken_pl_fit", capture_plot)
    monkeypatch.setattr(
        hubble_plotting,
        "plot_eta_sigma_vs_redshift_colored_by_kl",
        capture_plot,
    )

    hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_csv=None,
        lc_info_csv=None,
        cut_tier="2",
        plot_path=str(tmp_path / "figures"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    captured_by_filename = {call.get("filename"): call for call in captured_calls}
    assert captured_by_filename["f_host_2500_vs_l2500_precut.pdf"]["f_host_col"] == "f_host_2500_psf"
    assert captured_by_filename["f_host_2500_vs_l2500_postcut.pdf"]["f_host_col"] == "f_host_2500_psf"
    assert "alpha_lambda_vs_l2500_precut.pdf" in captured_by_filename
    assert "alpha_lambda_vs_l2500_postcut.pdf" in captured_by_filename
    assert "blr_precut.pdf" in captured_by_filename
    assert "blr_postcut.pdf" in captured_by_filename
    assert "sigma_tau_vs_lambda_broken_pl_fit_postcut.pdf" in captured_by_filename
    assert captured_by_filename["sigma_tau_vs_lambda_broken_pl_fit_postcut.pdf"]["fit_mode"] == "common_bootstrap"
    precut_eta = captured_by_filename[
        "eta_sigma_vs_redshift_colored_by_kl_precut.pdf"
    ]
    postcut_eta = captured_by_filename[
        "eta_sigma_vs_redshift_colored_by_kl_postcut.pdf"
    ]
    assert precut_eta["sample_label"] == "Pre-cut sample"
    assert postcut_eta["sample_label"] == "Post-cut sample"
    assert precut_eta["kl_color_limits"] == pytest.approx((0.01, 0.99))
    assert postcut_eta["kl_color_limits"] == pytest.approx((0.01, 0.99))


def test_load_agn_data_writes_psd_uv_recovery_comparisons(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame()
    frame["log_sigma_uv_err"] = 0.05
    frame["log_tau_uv_rf_err"] = 0.08
    frame["alpha_high_ls"] = -2.0
    frame["alpha_high_ls_err"] = 0.05
    frame["psd_ls_valid"] = True
    frame["log_sigma_ls_fixed"] = -0.65
    frame["log_sigma_ls_fixed_err"] = 0.05
    frame["log_tau_ls_fixed"] = 2.45
    frame["log_tau_ls_fixed_err"] = 0.08
    frame["psd_ls_fixed_valid"] = True
    frame["eta_sigma"] = -0.5
    frame["psd_bpl_ref_band"] = "g"
    frame["psd_bpl_ref_lambda_rf"] = 2500.0
    frame["log_sigma_total_rms_band_g"] = -0.60
    frame["log_sigma_total_rms_band_g_err"] = 0.05
    frame["ebv_gal"] = 0.02
    frame["ebv_agn"] = 0.02

    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    calls = []
    monkeypatch.setattr(
        hubble_plotting,
        "plot_psd_uv_recovery_comparison",
        lambda data, **kwargs: calls.append((data.copy(), kwargs)),
    )

    hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="1",
        plot_path=str(tmp_path / "plots"),
    )

    assert [call[1]["filename"] for call in calls] == [
        "sigma_tau_psd_free_vs_fixed_precut.pdf",
        "sigma_tau_psd_free_precut.pdf",
        "sigma_tau_psd_fixed_precut.pdf",
        "sigma_tau_psd_free_vs_fixed_postcut.pdf",
        "sigma_tau_psd_free_postcut.pdf",
        "sigma_tau_psd_fixed_postcut.pdf",
    ]
    assert all(call[1]["plot_path"] == str(tmp_path / "plots") for call in calls)
    assert all(call[1]["tau_resolution_mode"] == "filter" for call in calls)
    assert [call[1].get("free_only", False) for call in calls] == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    assert [call[1].get("fixed_only", False) for call in calls] == [
        False,
        False,
        True,
        False,
        False,
        True,
    ]

    calls.clear()
    missing_total_tau_error = frame.drop(columns="log_tau_band_g_RF_err")
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: missing_total_tau_error.copy(),
    )
    hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="1",
        plot_path=str(tmp_path / "plots_missing_current_schema"),
    )
    assert calls == []

    legacy_frame = frame.drop(
        columns=[
            "log_sigma_total_rms_band_g",
            "log_sigma_total_rms_band_g_err",
        ]
    )
    for column, value in {
        "tau_fast_driver": 30.0,
        "tau_slow_driver": 300.0,
        "lag_disk_g": 5.0,
        "lag_blr_g": 80.0,
        "amp_cont_relflux_g": 0.08,
        "amp_blr_relflux_g": 0.04,
    }.items():
        legacy_frame[column] = value
        legacy_frame[f"{column}_err"] = 0.05 * value
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: legacy_frame.copy(),
    )
    hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="1",
        plot_path=str(tmp_path / "plots_legacy_total_rms"),
    )
    assert [call[1]["filename"] for call in calls] == [
        "sigma_tau_psd_free_vs_fixed_precut.pdf",
        "sigma_tau_psd_free_precut.pdf",
        "sigma_tau_psd_fixed_precut.pdf",
        "sigma_tau_psd_free_vs_fixed_postcut.pdf",
        "sigma_tau_psd_free_postcut.pdf",
        "sigma_tau_psd_fixed_postcut.pdf",
    ]


def test_plot_f_host_2500_vs_l2500_accepts_psf_column(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    df = _minimal_agn_frame(n=12).drop(columns=["f_host_2500"])
    df["f_host_2500_psf"] = df["frac_host_psf_2500"]

    out = hubble_plotting.plot_f_host_2500_vs_l2500(
        df,
        plot_path=str(tmp_path / "figures"),
        show=False,
        fit_logL_max=99.0,
        filename="f_host_2500_psf_vs_l2500.pdf",
        f_host_col="f_host_2500_psf",
        f_host_label=r"$f_{\rm host,2500}^{\rm PSF}$",
    )

    assert out is not None
    assert os.path.exists(out)
    assert out.endswith("f_host_2500_psf_vs_l2500.pdf")


def test_plot_blr_diagnostics_summary_writes_default_pdf(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    old_schema_cols = [
        "log_sigma0",
        "log_sigma0_err",
        "log_amp_delta_blr_u",
        "log_amp_delta_blr_u_err",
        "log_amp_delta_blr_g",
        "log_amp_delta_blr_g_err",
        "log_amp_delta_blr_r",
        "log_amp_delta_blr_r_err",
        "log_amp_delta_blr_i",
        "log_amp_delta_blr_i_err",
    ]
    df = _minimal_agn_frame(n=12).drop(columns=old_schema_cols)

    out = hubble_plotting.plot_blr_diagnostics_summary(
        df,
        plot_path=str(tmp_path / "figures"),
        show=False,
    )

    assert out is not None
    assert os.path.exists(out)
    assert out.endswith(os.path.join("diagnostics", "blr.pdf"))


def test_plot_blr_diagnostics_summary_marks_out_of_range_redshifts(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    df = _minimal_agn_frame(n=6)
    df["z"] = [0.2, 0.7, 1.2, 2.0, 3.0, 3.8]
    errorbar_calls = []
    original_errorbar = hubble_plotting.mpl.axes.Axes.errorbar

    def capture_errorbar(self, *args, **kwargs):
        errorbar_calls.append(kwargs)
        return original_errorbar(self, *args, **kwargs)

    monkeypatch.setattr(hubble_plotting.mpl.axes.Axes, "errorbar", capture_errorbar)

    out = hubble_plotting.plot_blr_diagnostics_summary(
        df,
        plot_path=str(tmp_path / "figures"),
        show=False,
    )

    formats = [call.get("fmt") for call in errorbar_calls]
    assert out is not None
    assert "o" in formats
    assert "D" in formats
    assert any(call.get("markersize") == 4 for call in errorbar_calls if call.get("fmt") == "o")
    assert any(call.get("markersize") == 3 for call in errorbar_calls if call.get("fmt") == "D")
    for call in errorbar_calls:
        if call.get("fmt") == "D":
            np.testing.assert_allclose(
                call["mfc"], hubble_plotting.mpl.colors.to_rgba("black", alpha=0.2)
            )
            np.testing.assert_allclose(
                call["ecolor"], hubble_plotting.mpl.colors.to_rgba("0.2", alpha=0.05)
            )


def test_plot_blr_diagnostics_summary_returns_none_when_columns_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    df = _minimal_agn_frame(n=8).drop(columns=["dlog_amp_blr_u"])

    out = hubble_plotting.plot_blr_diagnostics_summary(
        df,
        plot_path=str(tmp_path / "figures"),
        show=False,
    )

    assert out is None


def test_load_agn_data_run2d_filter_v5_13_2_and_drop_missing(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    df = _minimal_agn_frame(n=5)
    df["object_id"] = ["a", "b", "c", "d", "e"]
    df["SDSS_RUN2D"] = ["v5_13_2", "26", "", None, "v5_13_2"]
    df["frac_host_psf_2500"] = np.full(len(df), 5e-4)

    monkeypatch.setattr(hubble_utils, "read_quasars_from_hdf5_flat", lambda *_args, **_kwargs: df.copy())
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda frame: frame)
    _patch_load_agn_plotters(monkeypatch)

    filtered, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_csv=None,
        lc_info_csv=None,
        cut_tier="2",
        spectra_sdss_run2d="v5_13_2",
        plot_path=str(tmp_path / "figures"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    assert filtered["object_id"].tolist() == ["a", "e"]


def test_load_agn_data_run2d_filter_26(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    df = _minimal_agn_frame(n=4)
    df["object_id"] = ["a", "b", "c", "d"]
    df["SDSS_RUN2D"] = ["v5_13_2", "26", "26", "v5_13_2"]
    df["frac_host_psf_2500"] = np.full(len(df), 5e-4)

    monkeypatch.setattr(hubble_utils, "read_quasars_from_hdf5_flat", lambda *_args, **_kwargs: df.copy())
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda frame: frame)
    _patch_load_agn_plotters(monkeypatch)

    filtered, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_csv=None,
        lc_info_csv=None,
        cut_tier="2",
        spectra_sdss_run2d="26",
        plot_path=str(tmp_path / "figures"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    assert filtered["object_id"].tolist() == ["b", "c"]


def test_load_agn_data_run2d_filter_bypassed_at_cut_tier_none(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    df = _minimal_agn_frame(n=4)
    df["object_id"] = ["a", "b", "c", "d"]
    df["SDSS_RUN2D"] = ["v5_13_2", "26", "", None]
    df["log_tau_uv_rf"] = 0.0
    df["fracAGN_5100_fit"] = 0.0
    df["apparent_mag_2500"] = 30.0
    df["apparent_mag_2500_err"] = 5.0

    monkeypatch.setattr(hubble_utils, "read_quasars_from_hdf5_flat", lambda *_args, **_kwargs: df.copy())
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda frame: frame)
    _patch_load_agn_plotters(monkeypatch)

    filtered, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_csv=None,
        lc_info_csv=None,
        cut_tier="none",
        spectra_sdss_run2d="v5_13_2",
        plot_path=str(tmp_path / "figures"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    assert filtered["object_id"].tolist() == ["a", "b", "c", "d"]


def test_extreme_magnitude_tier0_guard_is_bypassed_at_cut_tier_none(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=4)
    frame["object_id"] = ["bright", "lower-edge", "upper-edge", "faint"]
    values = [13.99, 14.0, 32.0, 32.01]
    frame["m_2500_dereddened"] = values
    frame["m_2500_attenuated_model"] = values

    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    enabled, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        completeness_magnitude="dereddened",
        completeness_magnitude_support_mode="tails",
        enforce_completeness_support=True,
        cut_tier="none",
        plot_path=str(tmp_path / "enabled"),
        cut_report_path=tmp_path / "enabled.txt",
    )
    disabled, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        completeness_magnitude="dereddened",
        completeness_magnitude_support_mode="tails",
        enforce_completeness_support=False,
        cut_tier="none",
        plot_path=str(tmp_path / "disabled"),
        cut_report_path=tmp_path / "disabled.txt",
    )

    assert enabled["object_id"].tolist() == [
        "bright", "lower-edge", "upper-edge", "faint"
    ]
    assert disabled["object_id"].tolist() == [
        "bright", "lower-edge", "upper-edge", "faint"
    ]
    config = json.loads(enabled.attrs["cut_configuration_json"])
    assert config["completeness_support_enforced"] is True
    assert (
        config["completeness_interpolation_policy"]
        == "constant-bright-supported-transition-faint-v2"
    )
    assert config["completeness_magnitude_support"] == [14.0, 32.0]


def test_tier0_applies_science_magnitude_support_before_completeness_parent(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=7)
    frame["object_id"] = ["map-bright-oob", "pad-bright", "lower", "upper", "pad-faint", "map-faint-oob", "middle"]
    values = [13.9, 14.0, 18.5, 24.0, 31.9, 32.1, 21.0]
    frame["m_2500_dereddened"] = values
    frame["m_2500_attenuated_model"] = values

    monkeypatch.setattr(hubble_utils, "read_quasars_from_hdf5_flat", lambda *_args, **_kwargs: frame.copy())
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    analysis, _all, parent = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        completeness_magnitude="dereddened",
        completeness_magnitude_support_mode="tails",
        enforce_completeness_support=True,
        return_completeness_parent=True,
        cut_tier="0",
        plot_path=str(tmp_path / "figures"),
        cut_report_path=tmp_path / "cuts.txt",
    )

    for selected in (analysis, _all, parent):
        assert selected.attrs["agn_data_filepath"] == str(source_path)
    expected = ["pad-bright", "lower", "upper", "pad-faint", "middle"]
    assert parent["object_id"].tolist() == expected
    assert analysis["object_id"].tolist() == expected


def test_load_agn_data_target_selection_is_tier0_eligibility(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    df = _minimal_agn_frame(n=4)
    df["object_id"] = ["var", "var-core", "var-other", "boss-var"]
    df["SDSS_SURVEY"] = ["eBOSS", "eboss", "eboss", "boss"]
    df["SDSS_EBOSS_TARGET0"] = [0, 0, 0, 0]
    df["SDSS_EBOSS_TARGET1"] = [1 << 9, (1 << 9) | (1 << 10), (1 << 9) | (1 << 14), 1 << 9]
    df["SDSS_EBOSS_TARGET2"] = [0, 0, 0, 0]
    df["SDSS_SPECOBJ_MATCHED"] = [True, True, True, True]

    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: df.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda frame: frame)
    _patch_load_agn_plotters(monkeypatch)

    filtered, parent = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        lc_info_csv=None,
        cut_tier="0",
        sdss_target_selection="eboss-var-s82-only",
        plot_path=str(tmp_path / "figures"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    assert filtered["object_id"].tolist() == ["var"]
    assert parent["object_id"].tolist() == ["var"]
    summary = (tmp_path / "cut_summary.txt").read_text(encoding="utf-8")
    assert "sample:sdss_target_selection" in summary
    assert "eboss-var-s82-only" in summary

def test_load_agn_data_run2d_filter_requires_sdss_run2d_column(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    df = _minimal_agn_frame(n=3).drop(columns=["SDSS_RUN2D"])

    monkeypatch.setattr(hubble_utils, "read_quasars_from_hdf5_flat", lambda *_args, **_kwargs: df.copy())
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda frame: frame)
    _patch_load_agn_plotters(monkeypatch)

    with pytest.raises(ValueError, match="SDSS_RUN2D is not available"):
        hubble_utils.load_agn_data(
            source_path,
            magnitude_convention="dereddened",
            spectra_fit_csv=None,
            lc_info_csv=None,
            cut_tier="2",
            spectra_sdss_run2d="v5_13_2",
            plot_path=str(tmp_path / "figures"),
            cut_report_path=tmp_path / "cut_summary.txt",
        )


def test_load_agn_data_cut_tiers_apply_cumulatively(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=4)
    frame["object_id"] = ["keep", "tier0", "tier1", "tier2"]
    frame.loc[1, ["m_2500_dereddened", "m_2500_attenuated_model"]] = 32.5
    frame.loc[2, "joint_reduced_chi2"] = 10.0
    frame.loc[3, "log_tau_uv_rf"] = 1.2

    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    expected = {
        "none": ["keep", "tier0", "tier1", "tier2"],
        "0": ["keep", "tier1", "tier2"],
        "1": ["keep", "tier2"],
        "2": ["keep"],
    }
    for cut_tier, expected_ids in expected.items():
        selected, _parent = hubble_utils.load_agn_data(
            source_path,
            magnitude_convention="dereddened",
            spectra_fit_h5=None,
            cut_tier=cut_tier,
            plot_diagnostics=False,
            plot_path=str(tmp_path / cut_tier),
            cut_report_path=tmp_path / cut_tier / "cut_summary.txt",
        )
        assert selected["object_id"].tolist() == expected_ids
        assert selected.attrs["cut_tier"] == cut_tier


def test_load_agn_data_defers_z_range_to_fit_selection(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=8)
    frame["object_id"] = [
        "below-support",
        "lower-edge",
        "below-fit",
        "inside",
        "above-fit",
        "upper-edge",
        "regression-outlier",
        "nonfinite",
    ]
    frame["z"] = [0.04999, 0.05, 0.2, 1.5, 3.5, 4.45, 4.45594, np.nan]

    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    selected, _all, parent = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="0",
        enforce_completeness_support=True,
        return_completeness_parent=True,
        z_range=(1.0, 3.16),
        plot_diagnostics=False,
        plot_path=str(tmp_path / "plots"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    expected = ["lower-edge", "below-fit", "inside", "above-fit", "upper-edge"]
    assert selected["object_id"].tolist() == expected
    assert parent["object_id"].tolist() == expected
    assert selected.loc[
        selected["z"].between(1.0, 3.16), "object_id"
    ].tolist() == ["inside"]
    summary = (tmp_path / "cut_summary.txt").read_text(encoding="utf-8")
    assert "deferred to fit selection" in summary
    assert "tier0:agn_scalar:z" in summary
    assert "z in [0.05, 4.45]" in summary
    config = json.loads(selected.attrs["cut_configuration_json"])
    assert config["z_range_semantics"] == "fit_only_v1"
    assert config["completeness_redshift_support"] == [0.05, 4.45]
    assert ["z", 0.05, 4.45] in config["tier0"]


def test_tier0_redshift_support_is_bypassed_at_cut_tier_none(tmp_path, monkeypatch):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=2)
    frame["object_id"] = ["below-support", "above-support"]
    frame["z"] = [0.04999, 4.45594]

    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    selected, parent = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="none",
        plot_diagnostics=False,
        plot_path=str(tmp_path / "plots"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )

    expected = ["below-support", "above-support"]
    assert selected["object_id"].tolist() == expected
    assert parent["object_id"].tolist() == expected
    config = json.loads(selected.attrs["cut_configuration_json"])
    assert config["tier0"] == []


def test_tier1_fails_when_a_mandatory_diagnostic_column_is_missing(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=2).drop(columns=["joint_reduced_chi2"])
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)

    with pytest.raises(ValueError, match="Tier 1.*joint_reduced_chi2"):
        hubble_utils.load_agn_data(
            source_path,
            magnitude_convention="dereddened",
            spectra_fit_h5=None,
            cut_tier="1",
            plot_diagnostics=False,
        )


def test_tier2_excludes_only_joint_low_l2500_low_psf_host_region(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=2)
    frame["object_id"] = ["low-l-low-host", "high-l-low-host"]
    frame["z"] = 0.7
    frame["m_2500_dereddened"] = [21.0, 20.0]
    frame["m_2500_attenuated_model"] = [21.0, 20.0]
    frame["f_host_2500_psf"] = 0.05
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    monkeypatch.setattr(hubble_utils, "LOW_L2500_FHOST_LOG_L_MAX", 45.0)
    monkeypatch.setattr(hubble_utils, "LOW_L2500_FHOST_PSF_MAX", 0.1)
    _patch_load_agn_plotters(monkeypatch)

    selected, _parent = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="2",
        plot_diagnostics=False,
    )

    assert selected["object_id"].tolist() == ["high-l-low-host"]


def test_tier2_requires_total_fitted_reddening_below_point_zero_five(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=3)
    frame["object_id"] = ["below", "at-boundary", "above"]
    frame["ebv_gal"] = [0.019, 0.020, 0.021]
    frame["ebv_agn"] = 0.030
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    default_tier2_cuts = hubble_utils.build_tier2_cuts
    monkeypatch.setattr(
        hubble_utils,
        "build_tier2_cuts",
        lambda **kwargs: default_tier2_cuts(**kwargs)
        + [("ebv_gal_plus_ebv_agn", None, 0.05)],
    )
    _patch_load_agn_plotters(monkeypatch)

    tier1, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="1",
        plot_diagnostics=False,
    )
    tier2, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="2",
        plot_diagnostics=False,
    )

    assert tier1["object_id"].tolist() == ["below", "at-boundary", "above"]
    assert tier2["object_id"].tolist() == ["below"]
    assert tier2["ebv_gal_plus_ebv_agn"].tolist() == pytest.approx([0.049])


def test_tier2_applies_configured_bc_and_iron_fraction_upper_limits(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    frame = _minimal_agn_frame(n=6)
    frame["object_id"] = [
        "below",
        "bc-boundary",
        "bc-above",
        "iron-boundary",
        "iron-above",
        "missing",
    ]
    frame["f_bc_3000"] = [
        0.04,
        0.05,
        np.nextafter(0.05, np.inf),
        0.04,
        0.04,
        np.nan,
    ]
    frame["f_fe_uv_3000"] = [
        0.08,
        0.08,
        0.08,
        0.10,
        np.nextafter(0.10, np.inf),
        np.nan,
    ]
    monkeypatch.setattr(
        hubble_utils,
        "read_quasars_from_hdf5_flat",
        lambda *_args, **_kwargs: frame.copy(),
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    monkeypatch.setattr(hubble_utils, "F_BC_3000_MAX", 0.05)
    monkeypatch.setattr(hubble_utils, "F_FE_UV_3000_MAX", 0.10)
    monkeypatch.setattr(hubble_utils, "LOG_F_BC_3000_MAX", np.log10(0.05))
    monkeypatch.setattr(hubble_utils, "LOG_F_FE_UV_3000_MAX", np.log10(0.10))
    _patch_load_agn_plotters(monkeypatch)

    selected, _ = hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier="2",
        plot_diagnostics=False,
    )

    assert selected["object_id"].tolist() == [
        "below",
        "bc-boundary",
        "iron-boundary",
        "missing",
    ]
    config = json.loads(selected.attrs["cut_configuration_json"])
    assert config["tier2_spectral_component_fraction_max"] == {
        "f_bc_3000": 0.05,
        "f_fe_uv_3000": 0.10,
    }


def test_fast_vs_uv_diagnostic_skips_catalog_without_fast_timescale(tmp_path):
    frame = pd.DataFrame(
        {
            "z": [1.0],
            "log_tau_uv_rf": [2.5],
            "log_sigma_uv": [-0.5],
        }
    )

    with pytest.warns(
        RuntimeWarning,
        match="Skipping optional fast-vs-UV diagnostic plot.*log_tau_fast_uv",
    ):
        result = hubble_plotting.plot_fast_vs_uv_variability(
            frame,
            plot_path=str(tmp_path),
            show=False,
        )

    assert result is None
    assert not (tmp_path / "diagnostics" / "fast_vs_uv_variability.pdf").exists()


def test_completeness_diagnostics_color_by_complementary_variable(
    tmp_path, monkeypatch
):
    from matplotlib.axes import Axes

    phase = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    z = np.concatenate([0.5 + 2.5 * np.arange(40) / 39.0, [0.3, 3.3]])
    m2500 = np.concatenate([20.5 + 0.8 * np.sin(phase), [19.0, 22.0]])
    dmi = np.concatenate([0.15 * np.cos(phase) + 0.03 * np.sin(2 * phase), [0.2, -0.3]])
    fit_mask = (z >= 0.44) & (z <= 3.16)
    out_mask = ~fit_mask
    scatter_calls = []
    contour_calls = []
    legend_calls = []
    original_scatter = Axes.scatter
    original_contour = Axes.contour
    original_legend = Axes.legend

    def capture_scatter(self, *args, **kwargs):
        scatter_calls.append(kwargs.copy())
        return original_scatter(self, *args, **kwargs)

    def capture_contour(self, *args, **kwargs):
        contour_calls.append(kwargs.copy())
        return original_contour(self, *args, **kwargs)

    def capture_legend(self, *args, **kwargs):
        legend_calls.append(kwargs.copy())
        return original_legend(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "scatter", capture_scatter)
    monkeypatch.setattr(Axes, "contour", capture_contour)
    monkeypatch.setattr(Axes, "legend", capture_legend)
    hubble_plotting.plot_completeness_diagnostics(
        dmi,
        z,
        m2500,
        plot_path=str(tmp_path),
        z_range=(0.44, 3.16),
    )

    assert len(scatter_calls) == 4
    np.testing.assert_allclose(scatter_calls[0]["c"], m2500[fit_mask])
    assert scatter_calls[1]["c"] == hubble_plotting._OUT_OF_RANGE_AGN_COLOR
    np.testing.assert_allclose(scatter_calls[2]["c"], z[fit_mask])
    assert scatter_calls[3]["c"] == hubble_plotting._OUT_OF_RANGE_AGN_COLOR
    for call in (scatter_calls[1], scatter_calls[3]):
        assert call["marker"] == "D"
        assert "cmap" not in call and "norm" not in call
    assert len(contour_calls) == 2
    for contour_call in contour_calls:
        levels = np.asarray(contour_call["levels"])
        assert levels.shape == (2,)
        assert levels[0] < levels[1]
        assert contour_call["linestyles"] == ["--", "-"]
        assert contour_call["colors"] == "black"
    assert legend_calls == []
    assert (
        tmp_path / "completeness" / "dmi_vs_z_posterior_median.pdf"
    ).exists()
    assert (
        tmp_path / "completeness" / "dmi_vs_m2500_posterior_median.pdf"
    ).exists()


@pytest.mark.parametrize('tier', ['0', '1', '2'])
def test_psf_host_cut_tiers_and_provenance(tmp_path, monkeypatch, tier):
    source = tmp_path / 'agn.h5'
    source.touch()
    frame = _minimal_agn_frame(n=7)
    frame['f_host_2500_psf'] = [0., .90, .90001, -.01, np.nan, np.inf, -np.inf]
    monkeypatch.setattr(hubble_utils, 'read_quasars_from_hdf5_flat', lambda *a, **k: frame.copy())
    monkeypatch.setattr(hubble_utils, 'populate_xray', lambda x: x)
    monkeypatch.setattr(hubble_utils, 'LOW_L2500_FHOST_LOG_L_MAX', None)
    default_tier2_cuts = hubble_utils.build_tier2_cuts
    monkeypatch.setattr(
        hubble_utils,
        'build_tier2_cuts',
        lambda **kwargs: default_tier2_cuts(**kwargs)
        + [('f_host_2500_psf', 0., .9)],
    )
    _patch_load_agn_plotters(monkeypatch)
    selected, _ = hubble_utils.load_agn_data(source, magnitude_convention='dereddened', cut_tier=tier, plot_diagnostics=False, plot_path=str(tmp_path))
    assert selected.object_id.tolist() == (['obj0', 'obj1'] if tier == '2' else frame.object_id.tolist())
    config = json.loads(selected.attrs['cut_configuration_json'])
    assert (['f_host_2500_psf', 0., .9] in config['tier2']) == (tier == '2')
    assert config['completeness_magnitude_support'] == [17., 24.]
    if tier == '2':
        frame.drop(columns='f_host_2500_psf', inplace=True)
        with pytest.raises(ValueError, match="Tier 2 cut requires missing column 'f_host_2500_psf'"):
            hubble_utils.load_agn_data(source, magnitude_convention='dereddened', cut_tier=tier, plot_diagnostics=False, plot_path=str(tmp_path))


@pytest.mark.parametrize('tier', ['0', '1', '2'])
@pytest.mark.parametrize('column,lower', [('light_curve_n_points', 400.), ('SN_MEDIAN_ALL', 3.), ('eta_sigma_kl', .05)])
def test_coverage_sn_information_selection_and_provenance(tmp_path, monkeypatch, tier, column, lower):
    source = tmp_path / 'agn.h5'
    source.touch()
    frame = _minimal_agn_frame(n=3)
    if column == 'light_curve_n_points':
        frame['number_points_g'] = [200, 199, 201]
        frame['number_points_r'] = 200
        frame['number_points_u'] = 1000  # excluded from the science count
    else:
        frame[column] = [lower, np.nextafter(lower, -np.inf), lower + 1.]
    monkeypatch.setattr(hubble_utils, 'read_quasars_from_hdf5_flat', lambda *a, **k: frame.copy())
    monkeypatch.setattr(hubble_utils, 'populate_xray', lambda x: x)
    default_tier2_cuts = hubble_utils.build_tier2_cuts

    def configured_tier2_cuts(**kwargs):
        cuts = [cut for cut in default_tier2_cuts(**kwargs) if cut[0] != column]
        return cuts + [(column, lower, None)]

    monkeypatch.setattr(hubble_utils, 'build_tier2_cuts', configured_tier2_cuts)
    _patch_load_agn_plotters(monkeypatch)
    selected, _ = hubble_utils.load_agn_data(source, magnitude_convention='dereddened', cut_tier=tier, plot_diagnostics=False, plot_path=str(tmp_path))
    assert selected.object_id.tolist() == (['obj0', 'obj2'] if tier == '2' else frame.object_id.tolist())
    config = json.loads(selected.attrs['cut_configuration_json'])
    assert ([column, lower, None] in config['tier2']) == (tier == '2')
    if tier == '2':
        frame.drop(columns=['number_points_g', 'number_points_r', 'number_points_u'] if column == 'light_curve_n_points' else [column], inplace=True)
        with pytest.raises(ValueError, match=f"Tier 2 cut requires missing column '{column}'"):
            hubble_utils.load_agn_data(source, magnitude_convention='dereddened', cut_tier=tier, plot_diagnostics=False, plot_path=str(tmp_path))


def test_load_agn_data_missing_csc_preserves_selected_sample(tmp_path, monkeypatch):
    source = tmp_path / 'input.h5'
    source.touch()
    frame = _minimal_agn_frame(4)
    monkeypatch.setattr(hubble_utils, 'read_quasars_from_hdf5_flat', lambda *a, **k: frame.copy())
    monkeypatch.setenv('QVC_XRAY_CATALOG', str(tmp_path / 'missing-csc.vot'))
    _patch_load_agn_plotters(monkeypatch)
    kwargs = dict(magnitude_convention='dereddened', cut_tier='2',
                  plot_diagnostics=False, plot_path=str(tmp_path / 'plots'))
    with pytest.warns(RuntimeWarning, match='skipping X-ray enrichment'):
        selected, all_rows = hubble_utils.load_agn_data(source, **kwargs)
    monkeypatch.setattr(hubble_utils, 'populate_xray', lambda f: f)
    baseline, baseline_all = hubble_utils.load_agn_data(source, **kwargs)
    assert len(selected) > 0
    pd.testing.assert_frame_equal(selected[baseline.columns], baseline)
    pd.testing.assert_frame_equal(all_rows[baseline_all.columns], baseline_all)
    assert selected.attrs['csc_catalog_available'] is False
    assert all_rows.attrs['csc_catalog_available'] is False
    assert not selected.xray_matched.any()
    assert 'alphaOX' not in selected


def test_spectral_fractions_cut_sample_custom_panels_wrap_into_rows(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 60
    frame = pd.DataFrame({
        "z": rng.uniform(0.5, 3.0, n),
        **{name: rng.uniform(1e-3, 0.5, n) for name in ("a", "b", "c", "d")},
    })
    figures = []
    monkeypatch.setattr(
        hubble_plotting, "_save_figure",
        lambda fig, path, **_kwargs: figures.append((fig, path)) or path,
    )
    panels = [(name, name.upper()) for name in ("a", "b", "c", "d")]

    path = hubble_plotting.plot_spectral_fractions_cut_sample(
        frame, plot_path=str(tmp_path), filename="custom.pdf", panels=panels,
    )

    assert path == str(tmp_path / "diagnostics" / "custom.pdf")
    fig = figures[0][0]
    axes = fig.axes
    assert len(axes) == 6 and tuple(fig.get_size_inches()) == (12, 8)
    assert [ax.get_visible() for ax in axes] == [True] * 4 + [False] * 2
    assert [ax.get_legend().get_texts()[0].get_text() for ax in axes[:4]] == ["A", "B", "C", "D"]
    assert [ax.get_ylabel() != "" for ax in axes[:4]] == [True, False, False, True]
    # Panel "b" and "c" have no panel below them, so they carry the x label.
    assert [ax.get_xlabel() for ax in axes[:4]] == ["", "$z$", "$z$", "$z$"]
    hubble_plotting.plot_spectral_fractions_cut_sample(
        frame, plot_path=str(tmp_path), panels=panels, max_columns=len(panels),
    )
    one_row = figures[1][0]
    assert len(one_row.axes) == 4 and tuple(one_row.get_size_inches()) == (16, 4)
    assert [ax.get_xlabel() for ax in one_row.axes] == ["$z$"] * 4
    assert hubble_plotting.plot_spectral_fractions_cut_sample(
        frame, plot_path=str(tmp_path), panels=[("missing", "M")],
    ) is None


def test_spectral_fractions_cut_sample_default_panels_unchanged(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 40
    frame = pd.DataFrame({
        "z": rng.uniform(0.5, 3.0, n),
        **{name: rng.uniform(1e-3, 0.5, n)
           for name in ("f_bc_3000", "f_fe_uv_3000", "f_host_2500_psf")},
    })
    figures = []
    monkeypatch.setattr(
        hubble_plotting, "_save_figure",
        lambda fig, path, **_kwargs: figures.append(fig) or path,
    )
    hubble_plotting.plot_spectral_fractions_cut_sample(frame, plot_path=str(tmp_path))
    fig = figures[0]
    assert len(fig.axes) == 3 and tuple(fig.get_size_inches()) == (12, 4)
    assert [ax.get_xlabel() for ax in fig.axes] == ["$z$"] * 3
    assert [ax.get_ylabel() for ax in fig.axes] == ["Component fraction", "", ""]
    assert hubble_plotting.plot_spectral_fractions_cut_sample(
        frame.drop(columns="f_fe_uv_3000"), plot_path=str(tmp_path),
    ) is None


def test_spectral_fractions_cut_sample_panel_axes_are_independent(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    n = 400
    amplitude = 10 ** rng.uniform(-4.0, -2.0, n)
    amplitude[:3] = [1e3, -1.0, np.nan]  # one high outlier, one non-positive, one NaN
    log_mass = rng.uniform(9.0, 10.0, n)
    log_mass[0] = 30.0  # far above the robust range
    covering = rng.uniform(0.05, 0.95, n)
    frame = pd.DataFrame({
        "z": rng.uniform(1.0, 2.0, n), "amp": amplitude, "logm": log_mass, "fcov": covering,
    })
    figures = []
    monkeypatch.setattr(
        hubble_plotting, "_save_figure",
        lambda fig, path, **_kwargs: figures.append(fig) or path,
    )
    panels = [("amp", "Amp"), ("logm", "Mass"), ("fcov", "Torus")]
    panel_axes = [
        {"scale": "log", "ylabel": "A [mJy]"},
        {"scale": "linear", "ylabel": "log M"},
        {"scale": "linear", "ylim": (0.0, 1.0)},
    ]

    hubble_plotting.plot_spectral_fractions_cut_sample(
        frame, plot_path=str(tmp_path), panels=panels, panel_axes=panel_axes,
        max_columns=len(panels),
    )

    amp_ax, mass_ax, cov_ax = figures[0].axes
    assert [ax.get_yscale() for ax in (amp_ax, mass_ax, cov_ax)] == ["log", "linear", "linear"]
    assert [ax.get_ylabel() for ax in (amp_ax, mass_ax, cov_ax)] == ["A [mJy]", "log M", ""]
    # x range follows the sample's own redshift span when xlim is not given.
    assert 0.95 < amp_ax.get_xlim()[0] < 1.0 and 2.0 < amp_ax.get_xlim()[1] < 2.05
    # Robust limits: the outliers do not stretch the axes.
    low, high = amp_ax.get_ylim()
    assert 1e-6 < low < 1e-4 and 1e-2 < high < 1.0
    low, high = mass_ax.get_ylim()
    assert 7.0 < low < 9.0 and 10.0 < high < 12.0
    assert cov_ax.get_ylim() == (0.0, 1.0)

    def arrow_counts(ax):
        return {line.get_marker(): line.get_xdata().size for line in ax.lines}

    # Outliers become edge arrows instead of disappearing; NaN is dropped.
    assert arrow_counts(amp_ax)[r"$\uparrow$"] == 1
    assert arrow_counts(amp_ax)[r"$\downarrow$"] == 1
    assert arrow_counts(amp_ax)["o"] == n - 3
    assert arrow_counts(mass_ax)[r"$\uparrow$"] == 1
    assert arrow_counts(cov_ax) == {"o": n}
    # Each panel gets 68.3%/95.4% density contours drawn in its own coordinate.
    for ax in (amp_ax, mass_ax, cov_ax):
        assert len(ax.collections) >= 1
    assert [ax.get_legend().get_texts()[0].get_text() for ax in figures[0].axes] == [
        "Amp", "Mass", "Torus",
    ]

    with pytest.raises(ValueError):
        hubble_plotting.plot_spectral_fractions_cut_sample(
            frame, plot_path=str(tmp_path), panels=panels, panel_axes=panel_axes[:2],
        )
    with pytest.raises(ValueError):
        hubble_plotting.plot_spectral_fractions_cut_sample(
            frame, plot_path=str(tmp_path), panels=panels[:1],
            panel_axes=[{"scale": "symlog"}],
        )
