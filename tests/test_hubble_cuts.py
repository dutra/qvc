import os
from ast import literal_eval
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
os.chdir(SRC)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qvc.hubble.cuts import (  # noqa: E402
    A_2500_TOTAL_MAX,
    AGN_TIER0_ELIGIBILITY_CUTS,
    AGN_TIER0_EXTREME_MAGNITUDE_CUTS,
    AGN_TIER1_FIT_QUALITY_CUTS,
    AGN_TIER2_PARAMETER_CUTS,
    ALLOW_MISSING_SCALAR_CUT_COLUMNS,
    APPARENT_MAG_2500_ERR_MAX,
    COMPLETENESS_MAG_2500_MIN,
    COMPLETENESS_MAG_2500_MAX,
    COMPLETENESS_TAIL_MAG_2500_MAX,
    COMPLETENESS_TAIL_MAG_2500_MIN,
    COMPLETENESS_Z_BIN_WIDTH,
    COMPLETENESS_Z_MAX,
    COMPLETENESS_Z_MIN,
    EBV_GAL_PLUS_EBV_AGN_COLUMN,
    EBV_GAL_PLUS_EBV_AGN_MAX,
    EXCLUDED_SDSS_NAMES,
    FRAC_AGN_5100_MIN,
    JAXSEDFIT_JOINT_REDUCED_CHI2_MAX,
    LIGHT_CURVE_N_POINTS_COLUMN,
    LIGHT_CURVE_N_POINTS_EXCLUDED_BANDS,
    LOO_CHI2_EFF_MAX,
    LIGHT_CURVE_RHAT_MAX,
    SED_REDUCED_CHI2_MAX,
    SPECTRAL_RHAT_MAX,
    SPECTROSCOPY_REDUCED_CHI2_MAX,
    T_RF_OVER_TAU_UV_RF_COLUMN,
    REL_APPARENT_MAG_2500_ERR_MAX,
    add_light_curve_point_count_column,
    light_curve_point_count_series,
    normalize_sdss_target_selection,
    normalize_cut_tier,
)
from qvc.hubble.hubble_cut_config import (  # noqa: E402
    build_agn_cuts,
    build_dlog_amp_blr_cuts,
    build_tier0_cuts,
    build_tier1_cuts,
    build_tier2_cuts,
)
from qvc.hubble.hubble_utils import (  # noqa: E402
    _append_cut_report_row,
    _count_redshift_bin_removals,
    _render_cut_summary_table,
    _scalar_cut_has_inclusive_upper,
    _scalar_parameter_cut_mask,
    populate_spectra_fit,
)


def test_build_agn_cuts_are_partitioned_in_tier_order():
    cuts = build_agn_cuts()
    cut_map = {column: (lower, upper) for column, lower, upper in cuts}

    assert cuts == build_tier0_cuts() + build_tier1_cuts() + build_tier2_cuts()
    assert tuple(build_tier0_cuts()) == AGN_TIER0_ELIGIBILITY_CUTS
    assert tuple(build_tier1_cuts()) == AGN_TIER1_FIT_QUALITY_CUTS
    assert cut_map == {
        "SN_MEDIAN_ALL": (3.0, None),
        "z": (COMPLETENESS_Z_MIN, COMPLETENESS_Z_MAX),
        "log_tau_uv_rf": (1.3, None),
        "m_2500_dereddened": (
            COMPLETENESS_MAG_2500_MIN,
            COMPLETENESS_MAG_2500_MAX,
        ),
        "sed_reduced_chi2": (None, 1.5),
        "spectroscopy_reduced_chi2": (None, 1.1),
        "joint_reduced_chi2": (None, 1.2),
        "loo_chi2_eff": (None, 1.0),
        "num_divergences": (0.0, 0.0),
        "m_2500_dereddened_rhat": (None, 1.1),
        "m_2500_attenuated_model_rhat": (None, 1.1),
        "log_tau_uv_rf_rhat": (None, 1.05),
        "log_sigma_uv_rhat": (None, 1.05),
    }
    assert LIGHT_CURVE_N_POINTS_EXCLUDED_BANDS == ("u",)
    assert A_2500_TOTAL_MAX is None
    assert APPARENT_MAG_2500_ERR_MAX is None
    assert EBV_GAL_PLUS_EBV_AGN_MAX is None
    assert COMPLETENESS_MAG_2500_MIN == 17.0
    assert COMPLETENESS_MAG_2500_MAX == 24.0
    assert COMPLETENESS_Z_BIN_WIDTH == 0.1
    assert COMPLETENESS_Z_MIN == 0.05
    assert COMPLETENESS_Z_MAX == 4.45


def test_library_cut_defaults_match_run_hubble_profile_with_clean_environment():
    names = (
        "COMPLETENESS_MAG_2500_MIN",
        "COMPLETENESS_MAG_2500_MAX",
        "JAXSEDFIT_JOINT_REDUCED_CHI2_MAX",
        "SED_REDUCED_CHI2_MAX",
        "SPECTROSCOPY_REDUCED_CHI2_MAX",
        "LOO_CHI2_EFF_MAX",
        "SPECTRAL_RHAT_MAX",
        "LIGHT_CURVE_RHAT_MAX",
        "NUM_DIVERGENCES_MAX",
        "LOG_TAU_UV_RF_MIN",
        "T_RF_LENGTH_MIN",
        "LIGHT_CURVE_N_POINTS_MIN",
        "SN_MEDIAN_ALL_MIN",
        "ETA_SIGMA_KL_MIN",
        "LOG_TAU_UV_RF_MAX",
        "T_RF_OVER_TAU_UV_RF_MIN",
        "APPARENT_MAG_2500_ERR_MAX",
        "F_BC_3000_MAX",
        "F_FE_UV_3000_MAX",
        "F_HOST_2500_PSF_MAX",
        "A_2500_TOTAL_MAX",
        "EBV_GAL_PLUS_EBV_AGN_MAX",
        "LOW_L2500_FHOST_LOG_L_MAX",
        "LOW_L2500_FHOST_PSF_MAX",
    )
    expected = {
        "COMPLETENESS_MAG_2500_MIN": 17.0,
        "COMPLETENESS_MAG_2500_MAX": 24.0,
        "JAXSEDFIT_JOINT_REDUCED_CHI2_MAX": 1.2,
        "SED_REDUCED_CHI2_MAX": 1.5,
        "SPECTROSCOPY_REDUCED_CHI2_MAX": 1.1,
        "LOO_CHI2_EFF_MAX": 1.0,
        "SPECTRAL_RHAT_MAX": 1.1,
        "LIGHT_CURVE_RHAT_MAX": 1.05,
        "NUM_DIVERGENCES_MAX": 0.0,
        "LOG_TAU_UV_RF_MIN": 1.3,
        "T_RF_LENGTH_MIN": None,
        "LIGHT_CURVE_N_POINTS_MIN": None,
        "SN_MEDIAN_ALL_MIN": 3.0,
        "ETA_SIGMA_KL_MIN": None,
        "LOG_TAU_UV_RF_MAX": None,
        "T_RF_OVER_TAU_UV_RF_MIN": None,
        "APPARENT_MAG_2500_ERR_MAX": None,
        "F_BC_3000_MAX": None,
        "F_FE_UV_3000_MAX": None,
        "F_HOST_2500_PSF_MAX": None,
        "A_2500_TOTAL_MAX": None,
        "EBV_GAL_PLUS_EBV_AGN_MAX": None,
        "LOW_L2500_FHOST_LOG_L_MAX": None,
        "LOW_L2500_FHOST_PSF_MAX": None,
    }
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("QVC_CUT_")
    }
    env["PYTHONPATH"] = str(SRC)
    code = (
        "from qvc.hubble import cuts; "
        f"names = {names!r}; "
        "print(repr({name: getattr(cuts, name) for name in names}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=SRC,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert literal_eval(result.stdout.strip()) == expected


def test_normalize_cut_tier_accepts_exact_four_modes():
    assert [normalize_cut_tier(value) for value in ("none", 0, 1, 2)] == [
        "none", "0", "1", "2"
    ]
    with np.testing.assert_raises_regex(ValueError, "Unknown cut tier"):
        normalize_cut_tier("3")


def test_tails_tier0_uses_extreme_guard_in_selected_magnitude_coordinate():
    assert tuple(
        build_tier0_cuts(completeness_magnitude_support_mode="tails")
    ) == AGN_TIER0_EXTREME_MAGNITUDE_CUTS
    assert build_tier0_cuts(
        completeness_magnitude="attenuated",
        completeness_magnitude_support_mode="tails",
    ) == [
        ("z", COMPLETENESS_Z_MIN, COMPLETENESS_Z_MAX),
        (
            "m_2500_attenuated_model",
            COMPLETENESS_TAIL_MAG_2500_MIN,
            COMPLETENESS_TAIL_MAG_2500_MAX,
        )
    ]
    assert (COMPLETENESS_TAIL_MAG_2500_MIN, COMPLETENESS_TAIL_MAG_2500_MAX) == (
        14.0,
        32.0,
    )


def test_previous_scalar_and_component_defaults_are_disabled():
    active_columns = {column for column, _, _ in build_agn_cuts()}
    assert active_columns.isdisjoint(
        {
            "wrms",
            "t_rf_length",
            "f_host_2500",
            "alpha_lambda",
            "variability_chi_sq_red_g",
            "log_sigma_uv",
        }
    )
    assert build_dlog_amp_blr_cuts() == []
    assert len(EXCLUDED_SDSS_NAMES) == 20
    assert "014349.15+002128.3" in EXCLUDED_SDSS_NAMES
    assert REL_APPARENT_MAG_2500_ERR_MAX is None


def test_fiducial_cut_boundaries_are_inclusive_and_nonfinite_values_fail():
    cases = (
        ("log_tau_uv_rf", 1.3, None),
        ("fracAGN_5100_fit", FRAC_AGN_5100_MIN, None),
        ("apparent_mag_2500_err", None, APPARENT_MAG_2500_ERR_MAX),
        ("a_2500_total", None, A_2500_TOTAL_MAX),
        (
            "m_2500_dereddened",
            COMPLETENESS_MAG_2500_MIN,
            COMPLETENESS_MAG_2500_MAX,
        ),
    )
    for column, lower, upper in cases:
        if lower is None and upper is None:
            mask = _scalar_parameter_cut_mask(
                pd.DataFrame({column: [0.5, np.nan, np.inf, -np.inf]}),
                column,
                lower,
                upper,
            )
            np.testing.assert_array_equal(mask, [True, False, False, False])
            continue
        accepted = lower if lower is not None else upper
        outside = (
            np.nextafter(lower, -np.inf)
            if lower is not None
            else np.nextafter(upper, np.inf)
        )
        values = [accepted, outside, np.nan, np.inf, -np.inf]
        if lower is not None and upper is not None:
            values.insert(1, upper)
            expected = [True, True, False, False, False, False]
        else:
            expected = [True, False, False, False, False]
        mask = _scalar_parameter_cut_mask(
            pd.DataFrame({column: values}), column, lower, upper
        )
        np.testing.assert_array_equal(mask, expected)
        assert _scalar_cut_has_inclusive_upper(column)


def test_completeness_magnitude_cut_follows_selected_definition():
    dereddened_columns = {column for column, _, _ in build_agn_cuts()}
    attenuated_columns = {
        column
        for column, _, _ in build_agn_cuts(completeness_magnitude="attenuated")
    }

    assert "m_2500_dereddened" in dereddened_columns
    assert "m_2500_attenuated_model" not in dereddened_columns
    assert "m_2500_attenuated_model" in attenuated_columns
    assert "m_2500_dereddened" not in attenuated_columns


def test_jaxsedfit_joint_reduced_chi2_cut_requires_finite_values():
    column = "joint_reduced_chi2"
    upper = JAXSEDFIT_JOINT_REDUCED_CHI2_MAX
    values = [upper, np.nextafter(upper, np.inf), np.nan, np.inf, -np.inf]
    mask = _scalar_parameter_cut_mask(
        pd.DataFrame({column: values}), column, None, upper
    )
    np.testing.assert_array_equal(mask, [True, False, False, False, False])


def test_total_fitted_reddening_cut_has_strict_upper_boundary():
    upper = 0.05
    values = [np.nextafter(upper, -np.inf), upper, np.nan, np.inf, -np.inf]
    mask = _scalar_parameter_cut_mask(
        pd.DataFrame({EBV_GAL_PLUS_EBV_AGN_COLUMN: values}),
        EBV_GAL_PLUS_EBV_AGN_COLUMN,
        None,
        upper,
    )
    np.testing.assert_array_equal(mask, [True, False, False, False, False])
    assert not _scalar_cut_has_inclusive_upper(EBV_GAL_PLUS_EBV_AGN_COLUMN)


def test_fit_quality_cuts_reject_bad_or_missing_values():
    cases = (
        ("sed_reduced_chi2", SED_REDUCED_CHI2_MAX),
        ("spectroscopy_reduced_chi2", SPECTROSCOPY_REDUCED_CHI2_MAX),
        ("joint_reduced_chi2", JAXSEDFIT_JOINT_REDUCED_CHI2_MAX),
        ("loo_chi2_eff", LOO_CHI2_EFF_MAX),
    )
    for column, upper in cases:
        values = [upper, np.nextafter(upper, np.inf), np.nan, np.inf, -np.inf]
        mask = _scalar_parameter_cut_mask(
            pd.DataFrame({column: values}), column, None, upper
        )
        np.testing.assert_array_equal(mask, [True, False, False, False, False])


def test_explicit_zero_num_divergences_cut_requires_exactly_zero():
    values = [0, 1, -1, np.nan, np.inf, -np.inf]
    mask = _scalar_parameter_cut_mask(
        pd.DataFrame({"num_divergences": values}),
        "num_divergences",
        0.0,
        0.0,
    )
    np.testing.assert_array_equal(mask, [True, False, False, False, False, False])


def _divergence_cut_from_environment(value):
    env = os.environ.copy()
    env.pop("QVC_CUT_NUM_DIVERGENCES_MAX", None)
    if value is not None:
        env["QVC_CUT_NUM_DIVERGENCES_MAX"] = value
    script = (
        "from qvc.hubble.cuts import NUM_DIVERGENCES_MAX, AGN_TIER1_FIT_QUALITY_CUTS; "
        "print(repr((NUM_DIVERGENCES_MAX, [cut for cut in "
        "AGN_TIER1_FIT_QUALITY_CUTS if cut[0] == 'num_divergences'])))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=SRC,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return literal_eval(completed.stdout.strip())


def test_num_divergences_cut_defaults_to_zero_and_can_be_disabled_explicitly():
    assert _divergence_cut_from_environment(None) == (
        0.0,
        [("num_divergences", 0.0, 0.0)],
    )
    assert _divergence_cut_from_environment("none") == (None, [])
    assert _divergence_cut_from_environment("0") == (
        0.0,
        [("num_divergences", 0.0, 0.0)],
    )


def test_rhat_cuts_reject_missing_and_bad_finite_values():
    cases = (
        ("m_2500_dereddened_rhat", None, SPECTRAL_RHAT_MAX),
        ("m_2500_attenuated_model_rhat", None, SPECTRAL_RHAT_MAX),
        ("log_tau_uv_rf_rhat", None, LIGHT_CURVE_RHAT_MAX),
        ("log_sigma_uv_rhat", None, LIGHT_CURVE_RHAT_MAX),
    )
    assert ALLOW_MISSING_SCALAR_CUT_COLUMNS == set()

    for column, lower, upper in cases:
        boundary = lower if lower is not None else upper
        rejected = (
            np.nextafter(lower, -np.inf)
            if lower is not None
            else np.nextafter(upper, np.inf)
        )
        values = [boundary, rejected, np.nan, np.inf, -np.inf]
        mask = _scalar_parameter_cut_mask(
            pd.DataFrame({column: values}), column, lower, upper
        )
        np.testing.assert_array_equal(mask, [True, False, False, False, False])


def test_current_spectra_schema_accepts_missing_fracagn_5100_fit(tmp_path):
    csv_path = tmp_path / "spectra.csv"
    pd.DataFrame(
        {
            "object_id": ["obj"],
            "fit_ok": [True],
            "fit_backend": ["jaxsedfit_joint"],
            "m_2500_dereddened": [20.0],
            "m_2500_dereddened_err": [0.1],
            "m_2500_attenuated_model": [20.1],
            "m_2500_attenuated_model_err": [0.1],
            "pl_slope": [-1.5],
            "pl_slope_err": [0.1],
        }
    ).to_csv(csv_path, index=False)

    out = populate_spectra_fit(pd.DataFrame({"object_id": ["obj"]}), [csv_path])
    assert out["object_id"].tolist() == ["obj"]
    assert "fracAGN_5100_fit" not in out.columns
    assert "fracAGN_5100_fit_err" not in out.columns


def test_current_spectra_schema_accepts_only_joint_sedfit_backend(tmp_path):
    csv_path = tmp_path / "spectra.csv"
    row = {
        "object_id": "obj",
        "fit_ok": True,
        "fit_backend": "jaxsedfit_joint",
        "fracAGN_5100_fit": 0.8,
        "fracAGN_5100_fit_err": 0.05,
        "m_2500_dereddened": 20.0,
        "m_2500_dereddened_err": 0.1,
        "m_2500_attenuated_model": 20.2,
        "m_2500_attenuated_model_err": 0.12,
        "pl_slope": -1.5,
        "pl_slope_err": 0.1,
    }
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    out = populate_spectra_fit(
        pd.DataFrame({"object_id": ["obj", "not-matched"]}),
        [csv_path],
    )

    assert out["object_id"].tolist() == ["obj"]
    assert out.loc[0, "fit_backend"] == "jaxsedfit_joint"
    assert out.loc[0, "alpha_lambda"] == row["pl_slope"]
    assert "PL_slope" not in out.columns
    assert "f_host_2500" not in out.columns

    row["fit_backend"] = "jaxqsofit"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    with np.testing.assert_raises_regex(ValueError, "unsupported fit_backend"):
        populate_spectra_fit(pd.DataFrame({"object_id": ["obj"]}), [csv_path])


def test_populate_spectra_fit_preserves_nonconflicting_columns_and_spectra_hdf5_wins(
    tmp_path,
):
    csv_path = tmp_path / "spectra.csv"
    row = {
        "object_id": "obj",
        "fit_ok": True,
        "fit_backend": "jaxsedfit_joint",
        "z": 1.25,
        "pl_slope": -1.5,
        "pl_slope_err": 0.1,
        "fracAGN_5100_fit": 0.8,
        "fracAGN_5100_fit_err": 0.05,
        "m_2500_dereddened": 20.0,
        "m_2500_dereddened_err": 0.1,
        "m_2500_attenuated_model": 20.2,
        "m_2500_attenuated_model_err": 0.12,
        "new_sed_parameter": 42.5,
        "new_sed_label": "well_constrained",
    }
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    source = pd.DataFrame(
        {
            "object_id": ["obj"],
            "z": [1.5],
            "pl_slope": [-0.8],
            "alpha_lambda": [-0.75],
            "alpha_lambda_err": [0.03],
            "alpha_nu": [-1.25],
            "alpha_nu_err": [0.03],
        }
    )

    out = populate_spectra_fit(source, [csv_path])

    assert out.loc[0, "z"] == row["z"]
    assert out.loc[0, "pl_slope"] == row["pl_slope"]
    assert out.loc[0, "alpha_lambda"] == -0.75
    assert out.loc[0, "alpha_lambda_err"] == 0.03
    assert out.loc[0, "alpha_nu"] == -1.25
    assert out.loc[0, "alpha_nu_err"] == 0.03
    assert out.loc[0, "new_sed_parameter"] == 42.5
    assert out.loc[0, "new_sed_label"] == "well_constrained"
    assert not any(column.endswith(("_x", "_y", "_sedfit")) for column in out.columns)
    assert "new_sed_parameter" in out.attrs["spectra_fit_columns"]
    assert "new_sed_label" in out.attrs["spectra_fit_columns"]
    assert "z" in out.attrs["spectra_fit_columns"]
    assert "pl_slope" in out.attrs["spectra_fit_columns"]
    assert out.attrs["spectra_fit_discarded_columns"] == ()
    assert out.attrs["light_curve_discarded_columns"] == ("pl_slope", "z")


def test_populate_spectra_fit_derives_missing_slope_aliases_without_overwriting(
    tmp_path,
):
    csv_path = tmp_path / "spectra.csv"
    pd.DataFrame(
        [
            {
                "object_id": "obj",
                "fit_ok": True,
                "fit_backend": "jaxsedfit_joint",
                "fracAGN_5100_fit": 0.8,
                "fracAGN_5100_fit_err": 0.05,
                "m_2500_dereddened": 20.0,
                "m_2500_dereddened_err": 0.1,
                "m_2500_attenuated_model": 20.2,
                "m_2500_attenuated_model_err": 0.12,
                "pl_slope": -1.5,
                "pl_slope_err": 0.1,
            }
        ]
    ).to_csv(csv_path, index=False)

    out = populate_spectra_fit(pd.DataFrame({"object_id": ["obj"]}), [csv_path])

    assert out.loc[0, "alpha_lambda"] == -1.5
    assert out.loc[0, "alpha_lambda_err"] == 0.1
    assert out.loc[0, "alpha_nu"] == -0.5
    assert out.loc[0, "alpha_nu_err"] == 0.1


def test_light_curve_point_count_series_prefers_cleaned_per_band_counts():
    df = pd.DataFrame(
        {
            "variability_n_points_u": [1000, 1000, 1000],
            "variability_n_points_g": [300, 100, np.nan],
            "number_points_g": [999, 999, 999],
            "number_points_r": [250, 450, 10],
            "variability_n_points_i": [0, 20, 30],
        }
    )

    counts, count_cols = light_curve_point_count_series(df)

    assert "variability_n_points_u" in count_cols
    np.testing.assert_allclose(counts, [1550, 1570, 1040])


def test_light_curve_point_count_cut_excludes_u_band():
    df = pd.DataFrame(
        {
            "variability_n_points_u": [1000, 1000, 1000],
            "variability_n_points_g": [300, 100, np.nan],
            "number_points_g": [999, 999, 999],
            "number_points_r": [250, 450, 10],
            "variability_n_points_i": [0, 20, 30],
        }
    )

    counts, count_cols = light_curve_point_count_series(
        df,
        exclude_bands=LIGHT_CURVE_N_POINTS_EXCLUDED_BANDS,
    )

    assert "variability_n_points_u" not in count_cols
    assert "variability_n_points_g" in count_cols
    assert "number_points_g" not in count_cols
    np.testing.assert_allclose(counts, [550, 570, 40])


def test_add_light_curve_point_count_column_handles_legacy_number_points():
    df = pd.DataFrame(
        {
            "number_points": [
                "{'u': 1000, 'g': 250, 'r': 251}",
                [1000, 100, 200, 250, 50],
                499,
            ],
        }
    )

    out, count_cols = add_light_curve_point_count_column(df)

    assert count_cols == ["number_points"]
    np.testing.assert_allclose(out[LIGHT_CURVE_N_POINTS_COLUMN], [501, 600, 499])


def test_count_redshift_bin_removals_uses_requested_bins():
    df = pd.DataFrame(
        {
            "z": [0.1, 0.439, 0.44, 0.8, 1.0, 1.5, 2.0, 3.16, 3.17, np.nan],
        }
    )

    counts = _count_redshift_bin_removals(df)

    assert counts == {
        "removed_z_lt_0p44": 2,
        "removed_z_0p44_to_1": 2,
        "removed_z_1_to_2": 2,
        "removed_z_2_to_3p16": 2,
        "removed_z_gt_3p16": 1,
        "removed_z_lt_1p5": 5,
        "removed_z_ge_1p5": 4,
    }


def test_append_cut_report_row_includes_zero_filled_redshift_bins_without_removed_frame():
    rows = []

    _append_cut_report_row(
        rows,
        step="agn_scalar:dummy",
        criterion="dummy skipped",
        before=5,
        kept=5,
        status="skipped",
    )

    assert rows == [
        {
            "tier": "assembly",
            "step": "agn_scalar:dummy",
            "criterion": "dummy skipped",
            "before": 5,
            "removed": 0,
            "kept": 5,
            "status": "skipped",
            "removed_z_lt_0p44": 0,
            "removed_z_0p44_to_1": 0,
            "removed_z_1_to_2": 0,
            "removed_z_2_to_3p16": 0,
            "removed_z_gt_3p16": 0,
            "removed_z_lt_1p5": 0,
            "removed_z_ge_1p5": 0,
        }
    ]


def test_render_cut_summary_table_shows_low_and_high_redshift_removals_after_total():
    rows = []
    _append_cut_report_row(
        rows,
        step="agn_scalar:dummy",
        criterion="dummy criterion",
        before=5,
        kept=1,
        status="applied",
        removed_frame=pd.DataFrame({"z": [0.2, 1.49, 1.5, 2.0]}),
    )

    table = _render_cut_summary_table(rows)
    lines = table.splitlines()
    headers = [cell.strip() for cell in lines[1].strip("|").split("|")]
    values = [cell.strip() for cell in lines[3].strip("|").split("|")]

    assert headers == [
        "tier",
        "step",
        "criterion",
        "before",
        "removed",
        "removed z < 1.5",
        "removed z >= 1.5",
        "kept",
        "status",
    ]
    assert values == [
        "assembly",
        "agn_scalar:dummy",
        "dummy criterion",
        "5",
        "4",
        "2",
        "2",
        "1",
        "applied",
    ]


def test_padded_support_and_psf_host_boundaries():
    from qvc.hubble import cuts
    assert (cuts.COMPLETENESS_MAP_MAG_EDGE_MIN, cuts.COMPLETENESS_MAP_MAG_EDGE_MAX) == (16.5, 24.5)
    assert cuts.COMPLETENESS_N_MAG_BINS == 80
    assert cuts.COMPLETENESS_MAG_BIN_WIDTH == 0.1
    for column, lower, upper in [('m_2500_attenuated_model', 17., 24.), ('f_host_2500_psf', 0., .9)]:
        values = [lower, upper, np.nextafter(lower, -np.inf), np.nextafter(upper, np.inf), np.nan, np.inf, -np.inf]
        mask = _scalar_parameter_cut_mask(pd.DataFrame({column: values}), column, lower, upper)
        np.testing.assert_array_equal(mask, [True, True, False, False, False, False, False])


def test_psf_host_cut_environment_disable_and_override():
    for value, expected in [('none', None), ('0.8', ('f_host_2500_psf', 0., .8))]:
        env = dict(os.environ, QVC_CUT_F_HOST_2500_PSF_MAX=value, PYTHONPATH=str(SRC))
        result = subprocess.run([sys.executable, '-c', "from qvc.hubble.hubble_cut_config import build_tier2_cuts; print(next((c for c in build_tier2_cuts() if c[0]=='f_host_2500_psf'), None))"], env=env, capture_output=True, text=True, check=True)
        assert literal_eval(result.stdout.strip()) == expected


def test_new_tier2_quality_cut_boundaries_and_tier_scope():
    thresholds = {'SN_MEDIAN_ALL': 3.}
    early_columns = {c[0] for c in build_tier0_cuts() + build_tier1_cuts()}
    for column, lower in thresholds.items():
        assert column not in early_columns
        assert (column, lower, None) in build_tier2_cuts()
        values = [lower, np.nextafter(lower, np.inf), np.nextafter(lower, -np.inf), -1., np.nan, np.inf, -np.inf]
        mask = _scalar_parameter_cut_mask(pd.DataFrame({column: values}), column, lower, None)
        np.testing.assert_array_equal(mask, [True, True, False, False, False, False, False])


def test_new_tier2_quality_cut_environment_controls():
    names = ['QVC_CUT_LIGHT_CURVE_N_POINTS_MIN', 'QVC_CUT_SN_MEDIAN_ALL_MIN', 'QVC_CUT_ETA_SIGMA_KL_MIN']
    columns = ['light_curve_n_points', 'SN_MEDIAN_ALL', 'eta_sigma_kl']
    code = f"from qvc.hubble.hubble_cut_config import build_tier2_cuts; print([c for c in build_tier2_cuts() if c[0] in {columns!r}])"
    for values, expected in [(['none'] * 3, []), (['500', '5', '.1'], [(columns[0], 500., None), (columns[1], 5., None), (columns[2], .1, None)])]:
        env = dict(os.environ, PYTHONPATH=str(SRC), **dict(zip(names, values)))
        result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
        assert literal_eval(result.stdout.strip()) == expected
    for name in names:
        for value in ['nan', 'inf', '-1']:
            env = dict(os.environ, PYTHONPATH=str(SRC), **{name: value})
            result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
            assert result.returncode != 0
            assert f'{name} must be finite and nonnegative or none' in result.stderr


def test_tier2_spectral_fraction_cut_environment_controls():
    names = ["QVC_CUT_F_BC_3000_MAX", "QVC_CUT_F_FE_UV_3000_MAX"]
    code = (
        "from qvc.hubble.cuts import F_BC_3000_MAX, F_FE_UV_3000_MAX; "
        "print((F_BC_3000_MAX, F_FE_UV_3000_MAX))"
    )
    for values, expected in [
        (["none", "none"], (None, None)),
        (["0.04", "0.08"], (0.04, 0.08)),
    ]:
        env = dict(os.environ, PYTHONPATH=str(SRC), **dict(zip(names, values)))
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert literal_eval(result.stdout.strip()) == expected
    for name in names:
        for value in ["nan", "0", "1.01", "-0.1"]:
            env = dict(os.environ, PYTHONPATH=str(SRC), **{name: value})
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
            )
            assert result.returncode != 0
            assert f"{name} must be within (0, 1] or none" in result.stderr


def test_launcher_faint_limit_override_sets_hard_selection_support():
    code = """
import numpy as np
import pandas as pd
from qvc.hubble import cuts
from qvc.hubble.hubble_cut_config import build_tier0_cuts
from qvc.hubble.hubble_utils import _scalar_parameter_cut_mask
from qvc.hubble.hubble_likelihood import _magnitude_integration_grid
cut = next(c for c in build_tier0_cuts(completeness_magnitude='attenuated') if c[0] == 'm_2500_attenuated_model')
assert cut == ('m_2500_attenuated_model', 17., 22.5)
frame = pd.DataFrame({cut[0]: [17., 22.5, np.nextafter(22.5, np.inf), np.nan]})
assert _scalar_parameter_cut_mask(frame, *cut).tolist() == [True, True, False, False]
assert (cuts.COMPLETENESS_MAP_MAG_EDGE_MIN, cuts.COMPLETENESS_MAP_MAG_EDGE_MAX, cuts.COMPLETENESS_N_MAG_BINS) == (16.5, 24.5, 80)
edges = np.linspace(16.5, 24.5, 81)
grid = _magnitude_integration_grid((edges[:-1] + edges[1:]) / 2, cut[1:])
assert grid[0] == 17. and grid[-1] == 22.5
"""
    env = dict(os.environ, QVC_CUT_COMPLETENESS_MAG_2500_MAX='22.5', PYTHONPATH=str(SRC))
    subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
    launcher = (ROOT / 'run_hubble.xonsh').read_text()
    assert '"QVC_CUT_COMPLETENESS_MAG_2500_MAX"' in launcher
