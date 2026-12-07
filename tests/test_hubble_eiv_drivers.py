import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import pytest

from qvc.hubble.hubble_eiv_drivers import (
    CANDIDATES,
    _boss_flag,
    _ew_rest,
    JOINT_REGRESSION_FILENAME,
    RELATION_PANELS_FILENAME,
    write_eiv_residual_driver_figures,
)

SPECTRAL_COLUMNS = (["f_fe_uv_3000", "f_bc_3000", "spectral_feii_fwhm", "spectrum_snr_median", "plate"]
                    + [f"f_{c}_psf_{b}" for c in ("mgii", "civ", "cont") for b in "ugriz"])


def _synthetic(n=4000, seed=1, driver="spectral_feii_fwhm", amp=0.3):
    """Table with every candidate column, independent of each other; only ``driver`` (in log10) moves r_rel."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.5, 2.0, n)  # Mg II and rest 3000 A inside the spectrum for all objects
    df = pd.DataFrame({
        "z": z,
        "a_2500_total": rng.gamma(2.0, 0.15, n),
        "alpha_nu_attenuated_1450_2500": rng.normal(-0.5, 0.4, n),
        "alpha_nu_intrinsic_1450_2500": rng.normal(-0.3, 0.3, n),
        "f_fe_uv_3000": 10 ** rng.normal(-1.0, 0.2, n),
        "f_bc_3000": 10 ** rng.normal(-0.8, 0.3, n),
        "spectral_feii_fwhm": 10 ** rng.normal(3.4, 0.15, n),
        "f_host_2500_psf": 10 ** rng.normal(-1.5, 0.4, n),
        "spectrum_snr_median": 10 ** rng.normal(1.0, 0.25, n),
        "log_sigma_total_rms_band_g": rng.normal(-0.9, 0.1, n),
        "log_sigma_total_rms_band_i": rng.normal(-1.0, 0.1, n),
        "plate": rng.choice([1200.0, 4500.0], n),
    })
    for b in "ugriz":
        df[f"f_cont_psf_{b}"] = rng.uniform(0.7, 0.9, n)
        df[f"f_mgii_psf_{b}"] = rng.uniform(0.0, 0.05, n)
        df[f"f_civ_psf_{b}"] = rng.uniform(0.0, 0.05, n)
    L = rng.normal(-26.0, 1.0, n) + 0.3 * (z - 1.2)
    x = np.log10(df[driver].to_numpy())
    r = amp * (x - x.mean()) / x.std() + rng.normal(0.0, 0.3, n)
    products = dict(z=z, L_hat_median=L, M_relation=L + r)
    fit_mask = np.ones(n, dtype=bool)
    fit_mask[:10] = False
    return products, df, fit_mask


def test_both_figures_written_and_driver_has_largest_unique_share(tmp_path):
    products, df, fit_mask = _synthetic()
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path), title="synthetic")
    assert (tmp_path / RELATION_PANELS_FILENAME).stat().st_size > 0
    assert (tmp_path / JOINT_REGRESSION_FILENAME).stat().st_size > 0
    assert (tmp_path / "relation_M_fixed_zL_vs_params.csv").exists()
    assert (tmp_path / "joint_regression.csv").exists()
    assert not out["skipped"]
    assert len(out["panels"]) == 11
    joint = out["joint"]
    assert joint.attrs["n"] == fit_mask.sum()
    assert len(joint) == 9 and "alpha_nu_att" not in set(joint.param)
    top = joint.sort_values("unique_R2", ascending=False).iloc[0]
    assert top.param == "feii_fwhm"
    others = joint[joint.param != "feii_fwhm"]
    assert top.unique_R2 > 10 * others.unique_R2.abs().max()
    # the driver's panel shows the positive trend, the others are flat
    panels = out["panels"].set_index("param")
    assert panels.loc["feii_fwhm", "spearman"] > 0.4
    assert panels.drop(index="feii_fwhm").spearman.abs().max() < 0.1


def test_driver_found_among_correlated_candidates(tmp_path):
    """A candidate that only correlates with the driver explains variance alone but has no unique share."""
    products, df, fit_mask = _synthetic(driver="f_bc_3000", seed=3)
    rng = np.random.default_rng(5)
    df["f_fe_uv_3000"] = 10 ** (np.log10(df["f_bc_3000"]) + rng.normal(0, 0.2, len(df)))
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    joint = out["joint"].set_index("param")
    assert joint.unique_R2.idxmax() == "bc_3000"
    assert joint.loc["fe_uv_3000", "alone_R2"] > 5 * joint.loc["fe_uv_3000", "unique_R2"]


def test_missing_spectral_columns_are_skipped(tmp_path):
    products, df, fit_mask = _synthetic(driver="a_2500_total")
    df = df.drop(columns=SPECTRAL_COLUMNS)
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    assert (tmp_path / RELATION_PANELS_FILENAME).exists()
    assert set(out["panels"].param) == {"a_2500", "alpha_nu_att", "alpha_nu_int", "host_2500", "var_color_gi"}
    for key in ("ew_mgii", "ew_civ", "fe_uv_3000", "bc_3000", "feii_fwhm", "snr", "boss"):
        assert key in out["skipped"]
    assert out["joint"].unique_R2.idxmax() == 0 and out["joint"].param.iloc[0] == "a_2500"


def test_no_candidate_columns_writes_nothing(tmp_path):
    products, df, fit_mask = _synthetic()
    out = write_eiv_residual_driver_figures(products, df[["z"]], fit_mask, str(tmp_path))
    assert out["files"] == [] and out["joint"] is None and out["panels"].empty
    assert set(out["skipped"]) == set(CANDIDATES)
    assert not (tmp_path / RELATION_PANELS_FILENAME).exists()


def test_nan_products_and_constant_candidate(tmp_path):
    products, df, fit_mask = _synthetic(driver="spectral_feii_fwhm")
    products["L_hat_median"] = products["L_hat_median"].copy()
    products["L_hat_median"][10:60] = np.nan
    df["plate"] = 1200.0  # all SDSS spectra: the BOSS flag is constant
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    assert "joint:boss" in out["skipped"]
    assert out["joint"].attrs["n"] == fit_mask.sum() - 50
    assert out["joint"].param.iloc[0] == "feii_fwhm"


@pytest.mark.parametrize("n", [30])
def test_too_few_objects_skips_without_failing(tmp_path, n):
    products, df, fit_mask = _synthetic(n=n)
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    assert out["files"] == []
    assert "joint" in out["skipped"]


def test_dust_driver_with_derived_attenuated_slope(tmp_path):
    products, df, fit_mask = _synthetic(driver="a_2500_total", seed=7)
    # attenuated slope derived from the intrinsic slope and A_2500, as in the spectral fit
    df["alpha_nu_attenuated_1450_2500"] = df["alpha_nu_intrinsic_1450_2500"] - 0.4 * df["a_2500_total"] * 0.6
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    joint = out["joint"].set_index("param")
    assert joint.unique_R2.idxmax() == "a_2500"
    assert joint.loc["a_2500", "unique_R2"] > 0.05


def test_low_coverage_candidate_is_dropped_from_joint(tmp_path):
    products, df, fit_mask = _synthetic()
    df["f_host_2500_psf"] = np.where(np.arange(len(df)) % 2 == 0, 0.0, df["f_host_2500_psf"])  # half zero -> NaN in log
    df["spectrum_snr_median"] = np.nan
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    assert "joint:host_2500" in out["skipped"] and "joint:snr" in out["skipped"]
    assert out["joint"].attrs["n"] == fit_mask.sum()
    assert out["joint"].param.iloc[0] == "feii_fwhm"


def test_ew_nan_when_line_flux_has_no_valid_continuum():
    df = pd.DataFrame({f"f_mgii_psf_{b}": [0.1, 0.0, np.nan, 0.1] for b in "ugriz"}
                      | {f"f_cont_psf_{b}": [0.8, np.nan, 0.8, 0.8] for b in "ugriz"})
    df.loc[3, "f_cont_psf_g"] = -1.0
    ew = _ew_rest(df, "mgii", np.ones(4))
    assert np.isfinite(ew[0]) and ew[0] > 0
    assert ew[1] == 0.0  # no line flux: the missing continuum does not matter
    assert np.isnan(ew[2]) and np.isnan(ew[3])


def test_boss_flag_prefers_run2d():
    df = pd.DataFrame({"plate": [1200.0, 4000.0, 3509.0, 3510.0], "SDSS_RUN2D": ["v5_13_2", "26", "", ""]})
    np.testing.assert_array_equal(_boss_flag(df), [1.0, 0.0, 0.0, 1.0])


def test_joint_shares_match_independent_least_squares(tmp_path):
    products, df, fit_mask = _synthetic(seed=11)
    out = write_eiv_residual_driver_figures(products, df, fit_mask, str(tmp_path))
    joint = out["joint"].set_index("param")
    m = fit_mask
    z, L = products["z"][m], products["L_hat_median"][m]
    y = (products["M_relation"] - products["L_hat_median"])[m]
    d = df.loc[m].reset_index(drop=True)
    cand = {k: CANDIDATES[k][3](d, z) for k in joint.index}
    base = [np.ones(len(z)), z, z ** 2, z ** 3, L]

    def r2(cols):
        A = np.column_stack(base + cols)
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        A0 = np.column_stack(base)
        res0 = y - A0 @ np.linalg.lstsq(A0, y, rcond=None)[0]
        return 1 - res.var() / res0.var()

    full = r2([cand[k] for k in joint.index])
    for k in joint.index:
        np.testing.assert_allclose(joint.loc[k, "alone_R2"], r2([cand[k]]), atol=1e-10)
        np.testing.assert_allclose(joint.loc[k, "unique_R2"], full - r2([cand[j] for j in joint.index if j != k]), atol=1e-10)
