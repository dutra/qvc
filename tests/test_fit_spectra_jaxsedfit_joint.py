import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint
from qvc.spectra.catalog_hdf5 import (
    SPECTRA_CATALOG_FORMAT,
    read_spectra_catalog_hdf5,
)
from qvc.spectra.fit_spectra_jaxsedfit_joint import (
    ab_mag_to_mjy,
    add_qvc_psf_photometry,
    empty_psf_agn_fraction_summary,
    estimate_m2500_dereddened,
    extract_compact_host_2500_psf_draws,
    extract_compact_psf_agn_fraction_draws,
    load_saved_sed_photometry,
    predict_catalog_posterior,
    save_spectrum_figure,
    summarize_catalog_posterior,
    summarize_joint_chi2,
    summarize_psf_agn_fractions,
    verify_new_posterior_bundle,
    write_joint_fit_results_hdf5,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _record_with_ugriz():
    record = {"object_id": "1452887"}
    for band in "ugriz":
        record[f"psf_mag_{band}"] = 20.0
        record[f"psf_mag_err_{band}"] = 0.1
    return record


def _spectrum_hdul_with_metadata(**metadata):
    dtype = [(name, "U32") for name in metadata]
    row = tuple(str(value) for value in metadata.values())
    data = np.array([row], dtype=dtype)
    return [SimpleNamespace(header={}), SimpleNamespace(data=data)]


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"SURVEY": "sdss"}, 3.0),
        ({"SURVEY": "segue2"}, 3.0),
        ({"SURVEY": "boss"}, 2.0),
        ({"SURVEY": "eboss"}, 2.0),
        ({"RUN2D": "26"}, 3.0),
        ({"RUN2D": "104"}, 3.0),
        ({"RUN2D": "v5_13_2"}, 2.0),
    ],
)
def test_sdss_spectrum_aperture_uses_survey_metadata(metadata, expected):
    hdul = _spectrum_hdul_with_metadata(**metadata)

    assert joint.sdss_spectrum_aperture_diameter_arcsec(hdul) == expected


def test_sdss_spectrum_aperture_rejects_unknown_metadata():
    hdul = _spectrum_hdul_with_metadata(RUN2D="unknown")

    with pytest.raises(ValueError, match="Cannot determine"):
        joint.sdss_spectrum_aperture_diameter_arcsec(hdul)


def test_saved_sed_loader_normalizes_object_id_and_upper_limits(tmp_path):
    path = tmp_path / "sed.csv"
    pd.DataFrame(
        {
            "object_id": [1452887],
            "filter_name": ["W3"],
            "flux_mjy": [0.5],
            "flux_err_mjy": [0.1],
            "is_upper_limit": ["true"],
        }
    ).to_csv(path, index=False)

    result = load_saved_sed_photometry(path)

    assert result["source_id"].tolist() == ["1452887"]
    assert result["is_upper_limit"].tolist() == [True]


def test_saved_sed_loader_preserves_numeric_aperture_diameter(tmp_path):
    path = tmp_path / "sed.csv"
    pd.DataFrame(
        {
            "object_id": [1452887],
            "filter_name": ["J_ukidss"],
            "flux_mjy": [0.5],
            "flux_err_mjy": [0.1],
            "psf_fwhm_arcsec": [""],
            "aperture_diameter_arcsec": ["2.0"],
            "photometry_method": ["aperture"],
        }
    ).to_csv(path, index=False)

    result = load_saved_sed_photometry(path)

    assert result["aperture_diameter_arcsec"].tolist() == [2.0]
    assert np.isnan(result["psf_fwhm_arcsec"].item())


def test_host_capture_spatial_metadata_rejects_partial_flux_without_scale():
    phot = pd.DataFrame(
        {
            "catalog": ["ukidss_las_dr9", "allwise"],
            "filter_name": ["J_ukidss", "W1"],
            "photometry_method": ["aperture", "profile"],
            "psf_fwhm_arcsec": [np.nan, np.nan],
            "aperture_diameter_arcsec": [np.nan, np.nan],
        }
    )

    with pytest.raises(ValueError, match="J_ukidss.*Regenerate"):
        joint.validate_host_capture_spatial_metadata(phot)

    phot.loc[0, "aperture_diameter_arcsec"] = 2.0
    joint.validate_host_capture_spatial_metadata(phot)


def _sdss_override_frame(object_id="1452887"):
    return pd.DataFrame(
        {
            "object_id": [object_id] * 5,
            "filter_name": [f"{band}_sdss" for band in "ugriz"],
            "flux_mjy": [0.021, 0.032, 0.042, 0.051, 0.072],
            "flux_err_mjy": [0.0012, 0.0008, 0.0009, 0.0017, 0.0042],
        }
    )


def test_sdss_override_loader_preserves_fluxes_and_adds_static_metadata(tmp_path):
    path = tmp_path / "sdss.csv"
    source = _sdss_override_frame()
    source.to_csv(path, index=False)

    result = joint.load_sdss_psf_photometry_overrides(path)

    np.testing.assert_allclose(result["flux_mjy"], source["flux_mjy"])
    np.testing.assert_allclose(result["flux_err_mjy"], source["flux_err_mjy"])
    assert result["photometry_method"].eq("psf").all()
    assert result["psf_fwhm_arcsec"].tolist() == [
        joint.SDSS_STATIC_PSF_FWHM_ARCSEC[band] for band in "ugriz"
    ]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: frame.iloc[:-1], "missing filters"),
        (lambda frame: pd.concat([frame, frame.iloc[[0]]]), "duplicate"),
        (
            lambda frame: frame.assign(
                flux_mjy=[0.021, 0.032, 0.0, 0.051, 0.072]
            ),
            "invalid photometry",
        ),
    ],
)
def test_sdss_override_loader_rejects_incomplete_duplicate_or_invalid_rows(
    tmp_path, mutation, message
):
    path = tmp_path / "bad_sdss.csv"
    mutation(_sdss_override_frame()).to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        joint.load_sdss_psf_photometry_overrides(path)


def test_qvc_psf_photometry_replaces_saved_sdss_and_includes_z():
    saved = pd.DataFrame(
        {
            "filter_name": ["g_sdss", "W2"],
            "flux_mjy": [99.0, 0.2],
            "flux_err_mjy": [1.0, 0.02],
            "is_upper_limit": [False, False],
        }
    )

    result = add_qvc_psf_photometry(_record_with_ugriz(), saved)

    assert set(result["filter_name"]) == {
        "u_sdss", "g_sdss", "r_sdss", "i_sdss", "z_sdss", "W2"
    }
    g_flux = result.loc[result["filter_name"] == "g_sdss", "flux_mjy"].item()
    assert np.isclose(g_flux, ab_mag_to_mjy(20.0))
    qvc_rows = result["filter_name"].isin(
        [f"{band}_sdss" for band in "ugriz"]
    )
    assert "host_capture_group" not in result
    assert result.loc[qvc_rows, "photometry_method"].eq("psf").all()
    actual_fwhm = dict(
        zip(
            result.loc[qvc_rows, "band"],
            result.loc[qvc_rows, "psf_fwhm_arcsec"],
            strict=True,
        )
    )
    assert actual_fwhm == joint.SDSS_STATIC_PSF_FWHM_ARCSEC


def test_sdss_override_replaces_qvc_means_without_changing_values():
    override = joint.load_sdss_psf_photometry_overrides(
        REPO_ROOT / "experiments/j013453_sdss_dr16_psf_photometry.ecsv"
    )
    record = _record_with_ugriz()
    record["object_id"] = "1414639"
    record["_joint_sdss_psf_photometry"] = override.to_dict(orient="records")

    result = add_qvc_psf_photometry(record, pd.DataFrame())

    np.testing.assert_allclose(
        result["flux_mjy"],
        [
            0.021198359299526164,
            0.03168182924375816,
            0.042236726255460745,
            0.0511717475777403,
            0.07153823960134105,
        ],
    )
    np.testing.assert_allclose(
        result["flux_err_mjy"],
        [
            0.001214184622648176,
            0.0008103245443177369,
            0.0009022591254456196,
            0.0016541449886567983,
            0.004220261567172738,
        ],
    )
    assert result["catalog"].eq("sdss_dr16_notebook").all()


def test_qvc_psf_photometry_requires_z_even_if_variability_fit_dropped_it():
    record = _record_with_ugriz()
    record["psf_mag_z"] = np.nan

    with pytest.raises(ValueError, match=r"missing/invalid: \['z'\]"):
        add_qvc_psf_photometry(record, pd.DataFrame())


def test_build_joint_config_uses_current_jaxsedfit_spectral_api(tmp_path):
    pytest.importorskip("jaxsedfit")
    record = {
        **_record_with_ugriz(),
        "sdss_name": "000000.00+000000.0",
        "z": 2.0,
        "ra": 0.0,
        "dec": 0.0,
        "mjd": 55000.0,
    }
    args = SimpleNamespace(
        no_deredden=False,
        wave_min=1250.0,
        wave_max=8000.0,
        dsps_ssp_fn="unused-in-config-construction.h5",
        sed_n_wave=512,
        fit_lines=True,
        fit_fe=False,
        fit_bc=True,
        fit_bal=True,
        line_flux_scale_mjy=0.2,
        photometry_systematics=0.08,
        spectrum_student_t_df=7.0,
        spectrum_scale_prior_sigma_dex=0.12,
        fit_method="optax",
        optax_steps=10,
        optax_lr=5.0e-3,
        plot_init=True,
        seed=3,
        nuts_warmup=10,
        nuts_samples=10,
        nuts_chains=1,
        nuts_target_accept=0.9,
        dense_mass="blocks",
        output_dir=tmp_path / "results",
        fig_dir=tmp_path / "figures",
        save_fig=False,
        save_jaxsedfit_samples=False,
    )

    config, used_phot = joint.build_joint_config(
        record,
        pd.DataFrame(),
        lam=np.array([9000.0, 10500.0, 12000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=args,
        aperture_diameter_arcsec=2.0,
    )

    assert len(used_phot) == 5
    assert config.spectroscopy.resolving_power == pytest.approx(2000.0)
    assert config.spectroscopy.aperture_diameter_arcsec == pytest.approx(2.0)
    assert config.spectroscopy.psf_fwhm_arcsec is None
    if joint.reference_chi2_supported():
        assert config.likelihood.reference_spectrum_floor == pytest.approx(0.08)
    else:
        assert joint._ALLOW_MISSING_REFERENCE_CHI2
        assert not hasattr(config.likelihood, "reference_spectrum_floor")
    assert config.agn.fit_lines is True
    assert config.agn.tied_lines is True
    assert config.agn.fit_feii is False
    assert config.agn.fit_balmer_continuum is True
    assert [component.name for component in config.agn.custom_components] == [
        "bal_nv",
        "bal_siiv",
        "bal_civ",
    ]
    assert all(
        component.metadata["component_type"] == "bal_absorption"
        for component in config.agn.custom_components
    )
    assert config.agn.line_flux_scale_mjy == pytest.approx(0.2)
    assert config.inference.plot_init is True
    # jaxsedfit fits the spectral jitter, so qvc sets no fixed spectrum floor.
    assert not hasattr(config.likelihood, "spectrum_systematics_width")
    assert config.likelihood.spectrum_student_t_df == pytest.approx(7.0)
    # jaxsedfit weights every spectral pixel equally. The mode option was removed.
    assert not hasattr(config.likelihood, "spectrum_weight_mode")
    assert config.likelihood.fit_spectrum_scale is True
    assert config.likelihood.spectrum_scale_prior_sigma_dex == pytest.approx(0.12)
    assert config.likelihood.use_host_capture_model is True
    assert config.galaxy.host_sfh_model == "delayed_burst"
    assert config.galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv == pytest.approx(0.30)
    assert config.galaxy.stellar_to_nuclear_disk_uv_ratio_scale == pytest.approx(0.25)
    dist = pytest.importorskip("numpyro.distributions")
    stellar_mass = config.prior_config.stellar_mass
    assert isinstance(stellar_mass, dist.Normal)
    assert float(stellar_mass.loc) == pytest.approx(10.8)
    assert float(stellar_mass.scale) == pytest.approx(0.5)
    assert float(stellar_mass.log_prob(11.3) - stellar_mass.log_prob(10.8)) == pytest.approx(-0.5)
    assert config.agn.balmer_continuum_ratio_limit is None
    slope = config.prior_config.agn.pl_slope
    assert float(slope.base_dist.loc) == pytest.approx(-2.33)
    assert float(slope.base_dist.scale) == pytest.approx(.30)
    assert float(slope.low) == pytest.approx(-2.7)
    assert float(slope.high) == pytest.approx(-1.)
    assert not config.galaxy.differential_attenuation
    burst_age_prior = config.prior_config.host.log_sfh_burst_age_gyr
    burst_tau_prior = config.prior_config.host.log_sfh_burst_tau_gyr
    assert float(burst_age_prior.low) == pytest.approx(np.log(0.01))
    assert float(burst_age_prior.high) == pytest.approx(np.log(0.5))
    assert float(burst_tau_prior.low) == pytest.approx(np.log(0.01))
    assert float(burst_tau_prior.high) == pytest.approx(np.log(0.2))
    assert not hasattr(config.photometry, "host_capture_group")
    assert config.photometry.psf_fwhm_arcsec == [
        joint.SDSS_STATIC_PSF_FWHM_ARCSEC[band] for band in "ugriz"
    ]
    assert config.photometry.aperture_diameter_arcsec == [None] * 5

    config_with_seeing, _ = joint.build_joint_config(
        {**record, "_joint_spectrum_seeing_arcsec": 1.5},
        pd.DataFrame(),
        lam=np.array([9000.0, 10500.0, 12000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=args,
        aperture_diameter_arcsec=2.0,
    )
    assert config_with_seeing.spectroscopy.psf_fwhm_arcsec == pytest.approx(1.5)

    nir_phot = pd.DataFrame(
        {
            "source_id": [record["object_id"]],
            "catalog": ["ukidss_las_dr9"],
            "filter_name": ["J_ukidss"],
            "flux_mjy": [0.2],
            "flux_err_mjy": [0.02],
            "is_upper_limit": [False],
            "psf_fwhm_arcsec": [np.nan],
            "aperture_diameter_arcsec": [2.0],
            "photometry_method": ["aperture"],
        }
    )
    config_with_aperture, _ = joint.build_joint_config(
        record,
        nir_phot,
        lam=np.array([3000.0, 4000.0, 5000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=args,
        aperture_diameter_arcsec=2.0,
    )
    aperture_by_filter = dict(
        zip(
            config_with_aperture.photometry.filter_names,
            config_with_aperture.photometry.aperture_diameter_arcsec,
            strict=True,
        )
    )
    assert aperture_by_filter["J_ukidss"] == pytest.approx(2.0)

    record["z"] = joint.BAL_MIN_REDSHIFT_EXCLUSIVE
    config_at_threshold, _ = joint.build_joint_config(
        record,
        pd.DataFrame(),
        lam=np.array([4000.0, 5000.0, 6000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=args,
        aperture_diameter_arcsec=2.0,
    )
    assert config_at_threshold.agn.custom_components == ()

    record["z"] = 2.0
    args.fit_bal = False
    config_without_bal, _ = joint.build_joint_config(
        record,
        pd.DataFrame(),
        lam=np.array([3000.0, 4000.0, 5000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=args,
        aperture_diameter_arcsec=2.0,
    )
    assert config_without_bal.agn.custom_components == ()

    config_with_invalid_blue_edge, _ = joint.build_joint_config(
        record,
        pd.DataFrame(),
        lam=np.array([9000.0, 9600.0, 12000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([np.nan, 0.1, 0.1]),
        resolving_power=2000.0,
        args=args,
        aperture_diameter_arcsec=2.0,
    )
    assert config_with_invalid_blue_edge.agn.fit_balmer_continuum is False


def test_balmer_continuum_coverage_gate_uses_inclusive_valid_boundaries():
    args = SimpleNamespace(fit_bc=True)

    assert joint.balmer_continuum_enabled_for_coverage(
        args,
        np.array([3000.0, 3500.0, 4000.0]),
    )
    assert not joint.balmer_continuum_enabled_for_coverage(
        args,
        np.array([3000.01, 3500.0, 4000.0]),
    )
    assert not joint.balmer_continuum_enabled_for_coverage(
        args,
        np.array([3000.0, 3500.0, 3999.99]),
    )


def test_balmer_continuum_coverage_ignores_invalid_and_masked_pixels():
    args = SimpleNamespace(fit_bc=True)
    wavelength = np.array([2990.0, 3200.0, 3900.0, 4100.0, np.nan])

    assert not joint.balmer_continuum_enabled_for_coverage(
        args,
        wavelength,
        valid_mask=np.array([False, True, True, False, True]),
    )
    args.fit_bc = False
    assert not joint.balmer_continuum_enabled_for_coverage(
        args,
        np.array([3000.0, 4000.0]),
    )


def test_dereddened_m2500_uses_intrinsic_disk_and_both_attenuation_terms():
    samples = {
        "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
        "pl_slope": np.array([-1.8, -1.8]),
        "pl_bend_loc": np.array([1000.0, 1000.0]),
        "pl_bend_width": np.array([10.0, 10.0]),
        "ebv_gal": np.array([0.02, 0.02]),
        "ebv_agn": np.array([0.03, 0.03]),
    }

    result = estimate_m2500_dereddened(samples, redshift=1.0)

    intrinsic = result["m_2500_dereddened_draws"]
    attenuated = result["m_2500_attenuated_model_draws"]
    a_gal = result["a_2500_galaxy_draws"]
    a_internal = result["a_2500_internal_draws"]
    assert np.all(np.isfinite(intrinsic))
    assert np.allclose(attenuated - intrinsic, a_gal + a_internal)
    assert np.all(a_gal > 0)
    assert np.all(a_internal > 0)


def test_m2500_attenuation_matches_jaxsedfit_normalized_curve():
    ebv_gal = np.array([0.02, 0.04])
    ebv_agn = np.array([0.03, 0.05])
    samples = {
        "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
        "pl_slope": np.array([-1.8, -1.8]),
        "pl_bend_loc": np.array([1000.0, 1000.0]),
        "pl_bend_width": np.array([10.0, 10.0]),
        "ebv_gal": ebv_gal,
        "ebv_agn": ebv_agn,
    }

    result = estimate_m2500_dereddened(samples, redshift=1.0)

    # JAXSEDFit's GRAHSP optical attenuation branch is
    # 1.2 * (wave / 11000 Angstrom)^-1.2.
    curve_2500 = 1.2 * (2500.0 / 11_000.0) ** -1.2
    assert curve_2500 == pytest.approx(7.101080857438753)
    np.testing.assert_allclose(
        result["a_2500_galaxy_draws"], ebv_gal * curve_2500
    )
    np.testing.assert_allclose(
        result["a_2500_internal_draws"], ebv_agn * curve_2500
    )
    np.testing.assert_allclose(
        result["m_2500_attenuated_model_draws"]
        - result["m_2500_dereddened_draws"],
        (ebv_gal + ebv_agn) * curve_2500,
    )


def test_alpha_nu_1450_2500_is_exact_bent_disk_secant_with_paired_dust():
    pytest.importorskip("jaxsedfit")
    try:
        from jaxsedfit.model import _powerlaw_jax
    except ImportError:  # jaxsedfit package layout (upstream #182)
        from jaxsedfit.model.agn import _powerlaw_jax

    samples = {
        "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
        "pl_slope": np.array([-1.8, -1.6]),
        "pl_bend_loc": np.array([1000.0, 1300.0]),
        "pl_bend_width": np.array([10.0, 7.0]),
        "uv_slope": np.array([0.0, -0.2]),
        "pl_cutoff": np.array([100_000.0, 80_000.0]),
        "ebv_gal": np.array([0.02, 0.03]),
        "ebv_agn": np.array([0.03, 0.04]),
    }

    draws = joint.estimate_joint_hubble_posterior_draws(samples, redshift=1.0)
    disk_args = (
        np.exp(samples["log_agn_amp"]) / 5100.0,
        samples["uv_slope"],
        samples["pl_slope"],
        5100.0,
        samples["pl_bend_loc"],
        samples["pl_bend_width"],
        samples["pl_cutoff"],
    )
    # Evaluate JAXSedFit's authoritative continuum directly so this is an
    # independent gold test, not a comparison of the QVC helper with itself.
    l1450_nu = np.asarray(_powerlaw_jax(1450.0, *disk_args)) * 1450.0**2
    l2500_nu = np.asarray(_powerlaw_jax(2500.0, *disk_args)) * 2500.0**2
    denominator = np.log10(2500.0 / 1450.0)
    expected_intrinsic = np.log10(l1450_nu / l2500_nu) / denominator
    np.testing.assert_allclose(
        expected_intrinsic,
        np.array([-1.04214077, -1.06190063]),
        rtol=2.0e-8,
        atol=2.0e-8,
    )
    attenuation_ratio = (1450.0 / 2500.0) ** -1.2
    expected_attenuated = (
        expected_intrinsic
        - 0.4
        * draws["a_2500_total_draws"]
        * (attenuation_ratio - 1.0)
        / denominator
    )

    np.testing.assert_allclose(
        draws["alpha_nu_intrinsic_1450_2500_draws"], expected_intrinsic
    )
    np.testing.assert_allclose(
        draws["alpha_nu_attenuated_1450_2500_draws"], expected_attenuated
    )
    assert np.all(expected_attenuated < expected_intrinsic)


def test_compact_joint_posterior_uses_one_original_index_axis_for_every_field():
    source_count = 100
    base = np.arange(source_count, dtype=float)
    derived = {
        "alpha_nu_intrinsic_1450_2500_draws": -0.5 + base / 1000.0,
        "alpha_nu_attenuated_1450_2500_draws": -1.0 + base / 1000.0,
        "m_2500_dereddened_draws": 20.0 + base / 1000.0,
        "m_2500_attenuated_model_draws": 20.5 + base / 1000.0,
        "a_2500_galaxy_draws": np.full(source_count, 0.2),
        "a_2500_internal_draws": np.full(source_count, 0.3),
        "a_2500_total_draws": np.full(source_count, 0.5),
    }
    prediction = {"component_host_fraction": (base / 200.0)[:, None]}

    compact, count, indices, original_count = (
        joint.extract_compact_joint_posterior_draws(
            prediction,
            derived,
            object_id="1452887",
            seed=3,
        )
    )

    assert count == 64
    assert original_count == source_count
    assert np.all(np.diff(indices[:count]) > 0)
    assert np.all(indices[count:] == -1)
    np.testing.assert_allclose(
        compact["f_host_2500_psf"][:count],
        prediction["component_host_fraction"][indices[:count], 0],
    )
    np.testing.assert_allclose(
        compact["m_2500_dereddened"][:count],
        derived["m_2500_dereddened_draws"][indices[:count]],
    )
    np.testing.assert_allclose(
        compact["alpha_nu_intrinsic_1450_2500"][:count],
        derived["alpha_nu_intrinsic_1450_2500_draws"][indices[:count]],
    )


def test_m2500_resume_regenerates_dust_and_overrides_stale_values():
    latent = {
        "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
        "pl_slope": np.array([-1.8, -1.8]),
        "pl_bend_loc": np.full(2, 1000.0),
        "pl_bend_width": np.full(2, 10.0),
        "uv_slope": np.zeros(2),
        "pl_cutoff": np.full(2, 100_000.0),
    }
    regenerated = {
        "ebv_gal": np.array([0.02, 0.03]),
        "ebv_agn": np.array([0.04, 0.05]),
    }
    stale = {
        **latent,
        "ebv_gal": np.zeros(2),
        "ebv_agn": np.zeros(2),
    }

    resumed = joint.posterior_samples_for_m2500(stale, regenerated)
    fresh = {**latent, **regenerated}

    np.testing.assert_array_equal(resumed["ebv_gal"], regenerated["ebv_gal"])
    np.testing.assert_array_equal(resumed["ebv_agn"], regenerated["ebv_agn"])
    resumed_draws = estimate_m2500_dereddened(resumed, redshift=1.0)
    fresh_draws = estimate_m2500_dereddened(fresh, redshift=1.0)
    assert set(resumed_draws) == set(fresh_draws)
    for name in resumed_draws:
        np.testing.assert_allclose(resumed_draws[name], fresh_draws[name])


def test_m2500_resume_rejects_missing_regenerated_dust_site():
    latent = {
        "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
        "pl_slope": np.array([-1.8, -1.8]),
        "pl_bend_loc": np.full(2, 1000.0),
        "pl_bend_width": np.full(2, 10.0),
        "uv_slope": np.zeros(2),
        "pl_cutoff": np.full(2, 100_000.0),
    }

    with pytest.raises(joint.M2500ReconstructionError, match="ebv_agn"):
        joint.posterior_samples_for_m2500(
            latent,
            {"ebv_gal": np.array([0.02, 0.03])},
        )


def test_m2500_rejects_all_zero_attenuation_draws():
    samples = {
        "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
        "pl_slope": np.array([-1.8, -1.8]),
        "ebv_gal": np.zeros(2),
        "ebv_agn": np.zeros(2),
    }

    with pytest.raises(
        joint.M2500ReconstructionError,
        match="zero attenuation for every draw",
    ):
        estimate_m2500_dereddened(samples, redshift=1.0)


def test_total_a2500_summary_is_computed_from_joint_posterior_draws():
    samples = {
        "log_agn_amp": np.log(np.full(3, 1.0e38)),
        "pl_slope": np.full(3, -1.8),
        "pl_bend_loc": np.full(3, 1000.0),
        "pl_bend_width": np.full(3, 10.0),
        # Anticorrelated components make the median of the draw-wise sum
        # differ from the sum of the component medians.
        "ebv_gal": np.array([0.01, 1.00, 1.01]),
        "ebv_agn": np.array([1.00, 0.01, 1.00]),
    }

    draws = estimate_m2500_dereddened(samples, redshift=1.0)
    summary = joint.summarize_m2500_dereddened(samples, redshift=1.0)
    expected_draws = (
        draws["a_2500_galaxy_draws"]
        + draws["a_2500_internal_draws"]
    )
    expected = joint.legacy.sym_percentile(expected_draws)

    np.testing.assert_allclose(draws["a_2500_total_draws"], expected_draws)
    assert summary["a_2500_total"] == pytest.approx(expected[0])
    assert summary["a_2500_total_err"] == pytest.approx(expected[1])
    assert summary["a_2500_total_err_lower"] == pytest.approx(expected[2])
    assert summary["a_2500_total_err_upper"] == pytest.approx(expected[3])


def test_m2500_convergence_uses_one_summary_for_print_and_fields(monkeypatch, capsys):
    grouped = {
        "log_agn_amp": np.log(np.full((2, 4), 1.0e38)),
        "pl_slope": np.full((2, 4), -1.8),
        "pl_bend_loc": np.full((2, 4), 1000.0),
        "pl_bend_width": np.full((2, 4), 10.0),
        "ebv_gal": np.full((2, 4), 0.02),
        "ebv_agn": np.full((2, 4), 0.03),
    }
    calls = []

    def fake_summary(samples, *, group_by_chain, prob):
        calls.append(samples)
        assert group_by_chain is True
        assert prob == pytest.approx(0.90)
        assert all(value.shape == (2, 4) for value in samples.values())
        return {
            name: {
                "mean": np.array(20.0),
                "std": np.array(0.1),
                "median": np.array(20.0),
                "5.0%": np.array(19.8),
                "95.0%": np.array(20.2),
                "n_eff": np.array(80.0 + index),
                "r_hat": np.array(1.01 + 0.01 * index),
            }
            for index, name in enumerate(joint.HUBBLE_MAGNITUDE_SITES)
        }

    monkeypatch.setattr(joint, "compute_numpyro_summary", fake_summary)

    result = joint.summarize_m2500_convergence(
        grouped,
        redshift=1.0,
        heading="m2500 posterior",
    )

    assert len(calls) == 1
    assert result == {
        "m_2500_dereddened_rhat": pytest.approx(1.01),
        "m_2500_attenuated_model_rhat": pytest.approx(1.02),
    }
    assert "m2500 posterior" in capsys.readouterr().out


def test_spectral_convergence_saves_all_scalar_sites_and_skips_arrays(monkeypatch):
    grouped = {
        "log_agn_amp": np.arange(8.0).reshape(2, 4),
        "pl_slope": np.arange(8.0).reshape(2, 4),
        "log_ebv_gal": np.arange(8.0).reshape(2, 4),
        "ebv_gal": np.arange(8.0).reshape(2, 4),
        "log_ebv_agn": np.arange(8.0).reshape(2, 4),
        "ebv_agn": np.arange(8.0).reshape(2, 4),
        "singleton_site": np.arange(8.0).reshape(2, 4, 1),
        "vector_site": np.ones((2, 4, 3)),
    }
    captured = {}

    def fake_summary(samples, *, group_by_chain, prob):
        captured.update(samples)
        assert group_by_chain is True
        assert prob == pytest.approx(0.90)
        return {
            name: {
                "n_eff": np.array(50.0 + index),
                "r_hat": np.array(1.0 + 0.01 * index),
            }
            for index, name in enumerate(samples)
        }

    monkeypatch.setattr(joint, "compute_numpyro_summary", fake_summary)
    monkeypatch.setattr(
        joint, "print_numpyro_summary_dict", lambda *args, **kwargs: None
    )

    result = joint.summarize_spectral_convergence(grouped, redshift=1.0)

    expected_scalar_sites = {
        "log_agn_amp",
        "pl_slope",
        "log_ebv_gal",
        "ebv_gal",
        "log_ebv_agn",
        "ebv_agn",
        "singleton_site",
        *joint.HUBBLE_MAGNITUDE_SITES,
        "a_2500_total",
        *joint.ALPHA_NU_CATALOG_SITES,
    }
    assert set(captured) == expected_scalar_sites
    assert "vector_site" not in captured
    for name in expected_scalar_sites:
        assert np.isfinite(result[f"{name}_rhat"])
        assert f"{name}_ess" not in result

    monkeypatch.setattr(
        joint,
        "print_numpyro_summary_dict",
        lambda *args, **kwargs: pytest.fail("summary output should be suppressed"),
    )
    joint.summarize_spectral_convergence(
        grouped,
        redshift=1.0,
        print_summary=False,
    )


def test_flat_samples_reconstruct_chain_major_order():
    samples = {
        "a": np.arange(12.0),
        "b": np.arange(24.0).reshape(12, 2),
    }

    grouped = joint._reshape_flat_samples_by_chain(samples, 3)

    assert grouped["a"].shape == (3, 4)
    assert grouped["b"].shape == (3, 4, 2)
    np.testing.assert_array_equal(grouped["a"].reshape(-1), samples["a"])
    np.testing.assert_array_equal(grouped["b"].reshape(12, 2), samples["b"])


def test_fresh_fit_preserves_grouped_scientific_nuts_samples():
    class DummyMCMC:
        def get_samples(self, *, group_by_chain):
            assert group_by_chain is True
            return {
                "physical": np.arange(8.0).reshape(2, 4),
                "internal_aux": np.ones((2, 4)),
            }

    fit_result = SimpleNamespace(
        samples={
            "physical": np.arange(8.0),
            "deterministic": np.arange(8.0) + 10.0,
        },
        fitter=SimpleNamespace(nuts_result={"mcmc": DummyMCMC()}),
    )

    grouped = joint._fresh_grouped_nuts_samples(fit_result)

    assert set(grouped) == {"physical", "deterministic"}
    assert grouped["physical"].shape == (2, 4)
    np.testing.assert_array_equal(
        grouped["deterministic"],
        fit_result.samples["deterministic"].reshape(2, 4),
    )


def test_flat_samples_reject_unreconstructable_chain_shape():
    with pytest.raises(ValueError, match="Cannot reconstruct"):
        joint._reshape_flat_samples_by_chain({"a": np.arange(10.0)}, 3)


def test_base_result_has_stable_nan_hubble_convergence_schema(tmp_path):
    result = joint._base_result(
        _run_record(),
        _hybrid_args(tmp_path),
        execution_mode="fresh",
    )

    expected = joint.empty_hubble_convergence_summary()
    assert set(expected) <= set(result)
    assert all(np.isnan(result[name]) for name in expected)
    assert np.isnan(result["f_host_2500_psf"])
    assert np.isnan(result["f_host_2500_psf_err"])
    for name in joint.DERIVED_HUBBLE_CATALOG_SITES:
        assert np.isnan(result[name])
        assert np.isnan(result[f"{name}_err_lower"])
        assert np.isnan(result[f"{name}_err_upper"])
    assert set(result["_joint_posterior_draws"]) == set(
        joint.JOINT_POSTERIOR_DRAW_FIELDS
    )
    assert result["_joint_posterior_valid_count"] == 0
    assert np.all(result["_joint_posterior_index"] == -1)


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ({"SDSSS_RUN2D": "26"}, "26"),
        ({"SDSS_RUN2D": "v5_13_2", "SDSSS_RUN2D": "26"}, "v5_13_2"),
        ({}, None),
    ],
)
def test_base_result_canonicalizes_input_run2d_field(tmp_path, record, expected):
    rec = _run_record()
    rec.update(record)

    result = joint._base_result(
        rec,
        _hybrid_args(tmp_path),
        execution_mode="fresh",
    )

    assert result["SDSS_RUN2D"] == expected


def test_save_spectrum_figure_uses_separate_spectrum_filename(tmp_path):
    class FakeFitter:
        def __init__(self):
            self.show_plot = None
            self.plot_residual = None

        def plot_spectrum(self, *, show_plot, plot_residual):
            self.show_plot = show_plot
            self.plot_residual = plot_residual
            return plt.figure()

    fitter = FakeFitter()
    path = save_spectrum_figure(
        fitter,
        {"z": 0.300041, "sdss_name": "205105.02-003302.7"},
        tmp_path,
    )

    assert fitter.show_plot is False
    assert fitter.plot_residual is True
    assert path == tmp_path / "z0.300_205105.02-003302.7_spectrum.pdf"
    assert path.is_file()


def test_release_jaxsedfit_memory_discards_fit_state_and_clears_jax_cache(
    monkeypatch,
):
    figure = plt.figure()
    figure_number = figure.number
    state = SimpleNamespace(
        map_result={"optimizer": np.ones(2)},
        nuts_result={"mcmc": object()},
        ns_result={"sampler": object()},
        samples={"x": np.ones(2)},
        predictive={"model": np.ones((2, 3))},
        predictive_cache={"plot": {"model": np.ones((2, 3))}},
        summary={"x": 1.0},
        figure=figure,
        plot_cache={"sed": object()},
    )
    fitter = SimpleNamespace(
        _fit_state=state,
        context=object(),
        config=object(),
    )
    fitter._reset_fit_state = lambda: setattr(
        fitter, "_fit_state", SimpleNamespace()
    )
    fit_result = SimpleNamespace(
        fitter=fitter,
        samples=state.samples,
        median={"x": 1.0},
        summary=state.summary,
        figure=figure,
        _state=state,
        _spectrum=object(),
    )
    clear_calls = []
    monkeypatch.setitem(
        sys.modules,
        "jax",
        SimpleNamespace(clear_caches=lambda: clear_calls.append(True)),
    )

    joint.release_jaxsedfit_memory(fitter, fit_result)

    assert clear_calls == [True]
    assert not plt.fignum_exists(figure_number)
    for name in (
        "map_result",
        "nuts_result",
        "ns_result",
        "samples",
        "predictive",
        "predictive_cache",
        "summary",
        "figure",
        "plot_cache",
    ):
        assert getattr(state, name) is None
    assert fitter.context is None
    assert fitter.config is None
    assert fit_result.fitter is None
    assert fit_result.samples is None
    assert fit_result._state is None


def test_plot_init_saves_each_stage_without_showing(tmp_path, monkeypatch):
    calls = []
    spectrum_calls = []
    monkeypatch.setattr(
        plt,
        "show",
        lambda: pytest.fail("MAP initialization plotting called plt.show()"),
    )

    class FakeFitter:
        def plot_sed(self, *, output_path=None, show=False, title=None, plot_residual=True, rest_frame=False):
            assert rest_frame is True
            assert plot_residual is True
            calls.append(
                {"output_path": output_path, "show": show, "title": title}
            )
            if show:
                plt.show()
            figure = plt.figure()
            if output_path is not None:
                figure.savefig(output_path)
            return figure

        def plot_spectrum(self, *, show_plot, plot_residual):
            spectrum_calls.append(
                {
                    "show_plot": show_plot,
                    "plot_residual": plot_residual,
                }
            )
            if show_plot:
                plt.show()
            return plt.figure()

        def fit(self, *, progress_bar):
            assert progress_bar is True
            self.plot_sed(
                show=True,
                title="Stage 1 continuum/host MAP initialization",
            )
            self.plot_sed(
                show=True,
                title="Stage 2 full MAP initialization",
            )
            self.plot_sed(show=True, title="Future MAP diagnostic")
            return "fit-result"

    fitter = FakeFitter()
    rec = {"z": 0.304, "sdss_name": "013453.20-001842.3"}
    args = SimpleNamespace(plot_init=True, progress=True, fig_dir=tmp_path)

    result = joint.fit_with_saved_initialization_plots(fitter, rec, args)

    assert result == "fit-result"
    assert [call["show"] for call in calls] == [False, False, False]
    assert [
        Path(call["output_path"]).name if call["output_path"] is not None else None
        for call in calls
    ] == [
        "z0.304_013453.20-001842.3_joint_init_stage1.pdf",
        "z0.304_013453.20-001842.3_joint_init_stage2.pdf",
        None,
    ]
    assert all(Path(call["output_path"]).is_file() for call in calls[:2])
    assert spectrum_calls == [
        {"show_plot": False, "plot_residual": True},
        {"show_plot": False, "plot_residual": True},
    ]
    assert (
        tmp_path
        / "z0.304_013453.20-001842.3_joint_init_stage1_spectrum.pdf"
    ).is_file()
    assert (
        tmp_path
        / "z0.304_013453.20-001842.3_joint_init_stage2_spectrum.pdf"
    ).is_file()
    assert fitter.plot_sed.__func__ is FakeFitter.plot_sed


def test_run_fit_sed_spectra_enables_saved_map_plots():
    source = (REPO_ROOT / "run_fit_sed_spectra.xsh").read_text(encoding="utf-8")

    assert "--plot-init" in source


def _run_record():
    return {
        "object_id": "1452887",
        "sdss_name": "J0000+0000",
        "plate": 1,
        "fiber": 2,
        "mjd": 3,
        "z": 1.0,
        "ra": 10.0,
        "dec": 20.0,
        "loglbol": 46.0,
        "_joint_photometry": [],
    }


def _spectral_fraction_prediction():
    # Correlated continuum amplitude and component fractions: taking a ratio
    # of posterior medians would give a different result.
    total = np.array([10.0, 20.0, 40.0, 80.0])[:, None] * np.ones((1, 3))
    bc = np.array([0.1, 0.2, 0.3, 0.4])[:, None] * total
    fe = 0.1 * total
    return {
        "spec_wave_obs": np.array([4000.0, 6000.0, 8000.0]),
        "spectral_continuum_model": total - bc - fe,
        "spectral_balmer_model": bc,
        "spectral_feii_model": fe,
        "spectral_line_model_broad": 2.0 * total,
        "spectral_line_model_narrow": 0.8 * total,
        "spectral_line_model_narrow_aperture": 0.2 * total,
    }


def _assert_spectral_fraction_summary(result):
    expected = {
        "f_bc_3000": 0.25, "f_bc_3000_err": 0.102,
        "f_fe_uv_3000": 0.1, "f_fe_uv_3000_err": 0.0,
        "f_br": 2.0, "f_br_err": 0.0,
        "f_na": 0.2, "f_na_err": 0.0,
    }
    for key, value in expected.items():
        assert result[key] == pytest.approx(value)


def test_spectral_fractions_preserve_draw_ratios_and_aperture():
    prediction = _spectral_fraction_prediction()
    _assert_spectral_fraction_summary(
        joint.summarize_spectral_component_fractions(prediction, 1.0)
    )
    del prediction["spectral_line_model_narrow_aperture"]
    assert joint.summarize_spectral_component_fractions(prediction, 1.0)["f_na"] == pytest.approx(0.8)


@pytest.mark.parametrize("redshift,index", [(1.1, 1), (0.0, 0), (3.0, 2)])
def test_spectral_fractions_use_nearest_rest_pixel_even_outside_coverage(redshift, index):
    prediction = _spectral_fraction_prediction()
    prediction["spectral_balmer_model"] = np.tile([1.0, 2.0, 3.0], (4, 1))
    prediction["spectral_feii_model"] = np.tile([3.0, 2.0, 1.0], (4, 1))
    prediction["spectral_continuum_model"] = np.full((4, 3), 6.0)
    prediction["spec_wave_obs"] = np.tile(prediction["spec_wave_obs"], (4, 1))
    result = joint.summarize_spectral_component_fractions(prediction, redshift)
    assert result["f_bc_3000"] == pytest.approx([0.1, 0.2, 0.3][index])
    assert result["f_fe_uv_3000"] == pytest.approx([0.3, 0.2, 0.1][index])


def test_spectral_line_fractions_integrate_flambda_with_positive_clipping():
    prediction = {
        "spec_wave_obs": np.array([2000.0, 4000.0]),
        "spectral_continuum_model": np.array([[1.0, 1.0]]),
        "spectral_feii_model": np.zeros((1, 2)),
        "spectral_balmer_model": np.zeros((1, 2)),
        "spectral_line_model_broad": np.array([[0.0, 4.0]]),
        "spectral_line_model_narrow": np.array([[-5.0, 4.0]]),
    }
    result = joint.summarize_spectral_component_fractions(prediction, 0.0)
    # Endpoint weights are 1 and 1/4: integrated ratio is 1/1.25, not 2.
    assert result["f_br"] == pytest.approx(0.8)
    assert result["f_na"] == pytest.approx(0.8)
    assert result["f_bc_3000"] == result["f_bc_3000_err"] == 0.0


def test_spectral_fractions_exclude_invalid_draws_and_missing_components():
    prediction = _spectral_fraction_prediction()
    for key in ("spectral_continuum_model", "spectral_feii_model", "spectral_balmer_model"):
        prediction[key][0] = 0.0
        prediction[key][1] = np.nan
    del prediction["spectral_line_model_broad"]
    result = joint.summarize_spectral_component_fractions(prediction, 1.0)
    assert result["f_bc_3000"] == pytest.approx(0.35)
    assert result["f_bc_3000_err"] == pytest.approx(0.034)
    assert np.isnan(result["f_br"])
    assert np.isnan(result["f_br_err"])
    prediction["spectral_balmer_model"][:] = np.nan
    assert all(np.isnan(value) for value in joint.summarize_spectral_component_fractions(prediction, 1.0).values())
    del prediction["spectral_balmer_model"]
    assert all(np.isnan(value) for value in joint.summarize_spectral_component_fractions(prediction, 1.0).values())


def test_spectral_fraction_failure_schema_and_cleanup():
    result = joint._base_result(_run_record(), SimpleNamespace(), execution_mode="fresh")
    fields = joint.empty_spectral_component_fraction_summary()
    assert len(fields) == 8
    assert all(np.isnan(result[key]) for key in fields)
    result.update(joint.summarize_spectral_component_fractions(_spectral_fraction_prediction(), 1.0))
    joint._clear_compact_posterior_payloads(result)
    assert all(np.isnan(result[key]) for key in fields)


def _component_prediction(filter_names):
    total = np.tile(np.arange(1.0, len(filter_names) + 1.0), (4, 1))
    desired_host_fraction = np.array([0.2, 0.3, 0.4, 0.5])
    effective_radius = (
        np.sqrt(2.0) * joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC / 2.354820045
    )
    capture = effective_radius**2 / (effective_radius**2 + 1.0)
    agn_2500 = capture * (1.0 - desired_host_fraction) / desired_host_fraction
    rest_wave = np.broadcast_to(np.array([2000.0, 3000.0]), (4, 2))
    prediction = {
        "pred_fluxes": total,
        "variable_agn_fluxes": 0.7 * total,
        "constant_agn_fluxes": 0.05 * total,
        "spectral_line_photometry": 0.10 * total,
        "spectral_extrapolated_broad_photometry": 0.02 * total,
        "spectral_extrapolated_narrow_photometry": 0.01 * total,
        "spectral_broad_group_photometry": total[:, :, None] * np.array([0.01, 0.02, 0.03, 0.02]),
        "spectral_feii_photometry": 0.04 * total,
        "spectral_extrapolated_feii_photometry": 0.01 * total,
        "spectral_balmer_photometry": 0.03 * total,
        "fracAGN_5100_fit": np.array([0.6, 0.8]),
        "formed_stellar_mass": np.array([1.0e10, 1.2e10]),
        "component_host_fraction": desired_host_fraction[:, None],
        "rest_wave": rest_wave,
        "host_total_rest_sed": np.ones((4, 2)),
        "dust_rest_sed": np.zeros((4, 2)),
        "agn_rest_sed": np.repeat(agn_2500[:, None], 2, axis=1),
        "log_host_capture_scale_arcsec_fit": np.zeros(4),
        "pl_bend_loc": np.full(4, 1000.0),
        "pl_bend_width": np.full(4, 10.0),
        "uv_slope": np.zeros(4),
        "pl_cutoff": np.full(4, 100_000.0),
    }
    prediction.update(
        {
            name: np.array([float(index), float(index + 2)])
            for index, name in enumerate(
                joint.JOINT_CHI2_SITES + joint.REFERENCE_CHI2_SITES
            )
        }
    )
    prediction.update(_spectral_fraction_prediction())
    return prediction


def test_compact_psf_fraction_draws_preserve_joint_rows_and_pad_to_64():
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    total = np.ones((4, 5), dtype=float)
    fractions = np.arange(20, dtype=float).reshape(4, 5) / 100.0 + 0.5
    prediction = {
        "pred_fluxes": total,
        "variable_agn_fluxes": fractions,
    }

    compact, valid_count = extract_compact_psf_agn_fraction_draws(
        prediction,
        filter_names,
        object_id="1452887",
        seed=3,
    )

    assert compact.shape == (64, 5)
    assert compact.dtype == np.float32
    assert valid_count == 4
    np.testing.assert_allclose(compact[:4], fractions.astype(np.float32))
    assert np.all(np.isnan(compact[4:]))


def test_total_psf_photometry_uses_authoritative_joint_indices_and_band_order():
    filter_names = ["W2", "i_sdss", "g_sdss", "z_sdss", "u_sdss", "r_sdss"]
    total = np.arange(1.0, 37.0, dtype=float).reshape(6, 6)
    posterior_index = np.full(64, -1, dtype=np.int32)
    posterior_index[:2] = [1, 4]

    compact = joint.extract_aligned_joint_psf_photometry_draws(
        {"pred_fluxes": total},
        filter_names,
        posterior_index,
        2,
    )

    expected_filter_indices = [4, 2, 5, 1, 3]
    np.testing.assert_allclose(
        compact[:2],
        total[np.ix_([1, 4], expected_filter_indices)],
    )
    assert compact.shape == (64, 5)
    assert compact.dtype == np.float32
    assert np.all(np.isnan(compact[2:]))


def test_total_psf_photometry_rejects_nonpositive_selected_flux():
    total = np.ones((2, 5), dtype=float)
    total[1, 1] = 0.0
    posterior_index = np.full(64, -1, dtype=np.int32)
    posterior_index[:2] = [0, 1]

    with pytest.raises(ValueError, match="finite and positive"):
        joint.extract_aligned_joint_psf_photometry_draws(
            {"pred_fluxes": total},
            [f"{band}_sdss" for band in "ugriz"],
            posterior_index,
            2,
        )


def test_compact_host_2500_psf_draws_preserve_values_and_pad_to_64():
    fractions = np.array([[0.15], [0.25], [0.35], [0.45]], dtype=float)

    compact, valid_count = extract_compact_host_2500_psf_draws(
        {"component_host_fraction": fractions},
        object_id="1452887",
        seed=3,
    )

    assert compact.shape == (64,)
    assert compact.dtype == np.float32
    assert valid_count == 4
    np.testing.assert_allclose(compact[:4], fractions[:, 0].astype(np.float32))
    assert np.all(np.isnan(compact[4:]))


def test_joint_fit_result_writer_moves_private_draw_payload_out_of_catalog(tmp_path):
    path = tmp_path / "chunk.h5"
    draws = np.full((64, 5), np.nan, dtype=np.float32)
    draws[:2] = 0.75
    derived = joint.estimate_joint_hubble_posterior_draws(
        {
            "log_agn_amp": np.log(np.array([1.0e38, 1.1e38])),
            "pl_slope": np.array([-1.8, -1.7]),
            "ebv_gal": np.array([0.02, 0.03]),
            "ebv_agn": np.array([0.03, 0.04]),
        },
        redshift=1.0,
    )
    joint_draws, joint_count, posterior_index, source_count = (
        joint.extract_compact_joint_posterior_draws(
            {"component_host_fraction": np.array([[0.25], [0.20]])},
            derived,
            object_id="1452887",
            seed=3,
        )
    )
    scalar_summary = joint.summarize_joint_hubble_posterior_draws(derived)
    scalar_summary.update(joint.summarize_spectral_component_fractions(_spectral_fraction_prediction(), 1.0))
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    scalar_summary.update(joint.summarize_band_component_fractions(
        _component_prediction(filter_names), filter_names
    ))
    scalar_summary.update(
        joint.summarize_host_2500_psf(
            {"component_host_fraction": np.array([[0.25], [0.20]])}
        )
    )
    rows = [
        {
            "object_id": "1452887",
            "fit_ok": True,
            "fit_backend": "jaxsedfit_joint",
            "fracAGN_5100_fit": 0.65,
            "fracAGN_5100_fit_err": 0.04,
            "formed_stellar_mass": 1.1e10,
            "f_AGN_psf_g": 0.75,
            "mw_deredden_applied": True,
            "joint_posterior_draw_source": "synthetic_test",
            **scalar_summary,
            "_psf_agn_fraction_draws": draws,
            "_psf_agn_fraction_valid_count": 2,
            "_joint_posterior_draws": joint_draws,
            "_joint_posterior_valid_count": joint_count,
            "_joint_posterior_index": posterior_index,
            "_joint_posterior_source_draw_count": source_count,
            "_joint_posterior_selection_seed": 3,
            "_joint_psf_photometry_draws": np.vstack(
                [
                    np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0]] * 2),
                    np.full((62, 5), np.nan),
                ]
            ).astype(np.float32),
            "_joint_psf_photometry_provenance": {
                "prediction_source": "synthetic_test",
                "jaxsedfit_git_commit": "a" * 40,
            },
        }
    ]

    write_joint_fit_results_hdf5(path, rows)

    with h5py.File(path, "r") as handle:
        assert "_psf_agn_fraction_draws" not in handle["catalog"]
        assert handle["catalog/fracAGN_5100_fit"][0] == pytest.approx(0.65)
        assert handle["catalog/fracAGN_5100_fit_err"][0] == pytest.approx(0.04)
        assert handle["catalog/formed_stellar_mass"][0] == pytest.approx(1.1e10)
        assert handle["psf_agn_fraction_draws/values"].shape == (1, 64, 5)
        assert handle["psf_agn_fraction_draws/valid_count"][0] == 2
        assert handle.attrs["f_host_2500_psf_capture_model"] == (
            "sdss_typical_fwhm_with_fitted_host_scale"
        )
        assert handle.attrs["f_host_2500_psf_fwhm_arcsec"] == pytest.approx(1.4)
        np.testing.assert_allclose(
            handle["joint_posterior_draws/f_host_2500_psf"][0, :2],
            [0.25, 0.20],
        )
        assert handle["joint_posterior_draws/valid_count"][0] == 2
        np.testing.assert_array_equal(
            handle["joint_posterior_draws/posterior_index"][0, :2], [0, 1]
        )
        assert "_joint_psf_photometry_draws" not in handle["catalog"]
        np.testing.assert_allclose(
            handle["joint_psf_photometry_draws/values_mjy"][0, :2, 1],
            [2.0, 2.0],
        )

    catalog = read_spectra_catalog_hdf5(path)
    _assert_spectral_fraction_summary(catalog.frame.iloc[0])
    for band in "ugriz":
        for name in joint.BROAD_GROUP_FRACTION_NAMES:
            key = f"f_{name}_psf_{band}"
            assert catalog.frame[key].iloc[0] == pytest.approx(scalar_summary[key])
            assert catalog.frame[f"{key}_err"].iloc[0] == pytest.approx(scalar_summary[f"{key}_err"])
    assert catalog.joint_psf_photometry_bands == tuple(
        f"{band}_sdss" for band in "ugriz"
    )


def test_joint_fit_result_writer_preserves_v3_schema_for_empty_shard(tmp_path):
    path = tmp_path / "empty.h5"

    write_joint_fit_results_hdf5(path, [])
    catalog = read_spectra_catalog_hdf5(path)

    assert catalog.catalog_format == SPECTRA_CATALOG_FORMAT
    assert catalog.frame.empty
    assert set(joint.empty_band_component_fraction_summary()) <= set(catalog.frame.columns)
    assert set(joint.JOINT_POSTERIOR_SCALAR_SUMMARY_FIELDS) <= set(
        catalog.frame.columns
    )
    assert catalog.joint_posterior_draws[
        "alpha_nu_intrinsic_1450_2500"
    ].shape == (0, 64)


def test_m2500_catalog_validation_rejects_zeroed_resumed_attenuation():
    row = {
        "object_id": "1452887",
        "fit_ok": True,
        "execution_mode": "resumed",
        "ebv_gal": 0.02,
        "ebv_agn": 0.03,
        "m_2500_dereddened": 20.0,
        "m_2500_attenuated_model": 20.0,
        "a_2500_galaxy": 0.0,
        "a_2500_internal": 0.0,
        "a_2500_total": 0.0,
        "alpha_nu_intrinsic_1450_2500": -0.5,
        "alpha_nu_attenuated_1450_2500": -1.0,
    }

    with pytest.raises(
        joint.M2500ReconstructionError,
        match="positive EBV posteriors but zero reconstructed A_2500",
    ):
        joint.validate_m2500_catalog_rows([row])


@pytest.mark.parametrize(
    ("a_2500_total", "m_2500_attenuated_model"),
    [(0.0, 20.25), (0.25, 20.0)],
)
def test_m2500_catalog_validation_rejects_partially_zeroed_resume_fields(
    a_2500_total,
    m_2500_attenuated_model,
):
    row = {
        "object_id": "1452887",
        "fit_ok": True,
        "execution_mode": "resumed",
        "ebv_gal": 0.02,
        "ebv_agn": 0.03,
        "m_2500_dereddened": 20.0,
        "m_2500_attenuated_model": m_2500_attenuated_model,
        "a_2500_galaxy": 0.10,
        "a_2500_internal": 0.15,
        "a_2500_total": a_2500_total,
        "alpha_nu_intrinsic_1450_2500": -0.5,
        "alpha_nu_attenuated_1450_2500": -1.0,
    }

    with pytest.raises(joint.M2500ReconstructionError, match="object_ids"):
        joint.validate_m2500_catalog_rows([row])


def test_m2500_catalog_validation_uses_latent_log_ebv_as_dust_evidence():
    row = {
        "object_id": "1452887",
        "fit_ok": True,
        "execution_mode": "resumed",
        "ebv_gal": 0.0,
        "ebv_agn": 0.0,
        "log_ebv_gal": np.log(0.02),
        "log_ebv_agn": np.log(0.03),
        "m_2500_dereddened": 20.0,
        "m_2500_attenuated_model": 20.0,
        "a_2500_galaxy": 0.0,
        "a_2500_internal": 0.0,
        "a_2500_total": 0.0,
        "alpha_nu_intrinsic_1450_2500": -0.5,
        "alpha_nu_attenuated_1450_2500": -1.0,
    }

    with pytest.raises(joint.M2500ReconstructionError, match="object_ids"):
        joint.validate_m2500_catalog_rows([row])


def test_m2500_catalog_validation_accepts_physical_rows_and_ignores_failures():
    valid = {
        "object_id": "1452887",
        "fit_ok": True,
        "execution_mode": "resumed",
        "ebv_gal": 0.02,
        "ebv_agn": 0.03,
        "m_2500_dereddened": 20.0,
        "m_2500_attenuated_model": 20.25,
        "a_2500_galaxy": 0.10,
        "a_2500_internal": 0.15,
        "a_2500_total": 0.25,
        "alpha_nu_intrinsic_1450_2500": -0.5,
        "alpha_nu_attenuated_1450_2500": -1.0,
    }
    failed = {
        "object_id": "failed",
        "fit_ok": False,
        "execution_mode": "resumed",
    }

    joint.validate_m2500_catalog_rows([valid, failed])


def test_m2500_catalog_validation_requires_same_success_schema():
    incomplete = {
        "object_id": "1452887",
        "fit_ok": True,
        "execution_mode": "fresh",
    }

    with pytest.raises(
        joint.M2500ReconstructionError,
        match="lacks required m2500 catalog fields",
    ):
        joint.validate_m2500_catalog_rows([incomplete])


def _hybrid_args(tmp_path):
    return SimpleNamespace(
        resume=str(tmp_path / "old"),
        resume_run_name="old_run",
        resume_only=False,
        output_dir=str(tmp_path / "new"),
        fig_dir=str(tmp_path / "figs"),
        save_fig=True,
        save_jaxsedfit_samples=True,
        seed=3,
        verbose=False,
    )


def test_joint_summaries_have_stable_native_schema():
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)

    fractions = summarize_psf_agn_fractions(prediction, filter_names)
    host_2500 = joint.summarize_host_2500_psf(prediction)
    chi2 = summarize_joint_chi2(prediction)

    assert set(empty_psf_agn_fraction_summary()) <= set(fractions)
    for band in "ugriz":
        assert fractions[f"f_AGN_psf_{band}"] == pytest.approx(0.7)
        assert fractions[f"f_AGN_psf_{band}_err"] == pytest.approx(0.0)
    for name in joint.JOINT_CHI2_SITES + joint.REFERENCE_CHI2_SITES:
        assert name in chi2
        assert f"{name}_err" in chi2
    assert host_2500["f_host_2500_psf"] == pytest.approx(0.35)
    assert host_2500["f_host_2500_psf_err"] == pytest.approx(0.102)


def test_band_component_fractions_decompose_each_sdss_band():
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)

    fractions = joint.summarize_band_component_fractions(prediction, filter_names)

    assert set(joint.empty_band_component_fraction_summary()) == set(fractions)
    expected = {"cont": 0.54, "line": 0.13, "feii": 0.05, "bc": 0.03, "host": 0.25}
    for band in "ugriz":
        for name, value in expected.items():
            assert fractions[f"f_{name}_psf_{band}"] == pytest.approx(value)
            assert fractions[f"f_{name}_psf_{band}_err"] == pytest.approx(0.0)
        assert sum(
            fractions[f"f_{name}_psf_{band}"] for name in expected
        ) == pytest.approx(1.0)
        # f_line includes both species. f_narrow already includes the
        # extrapolated 0.01, which must only be removed once.
        assert fractions[f"f_narrow_psf_{band}"] == pytest.approx(0.05)
        assert fractions[f"f_broad_psf_{band}"] == pytest.approx(0.08)
        assert fractions[f"f_broad_psf_{band}_err"] == pytest.approx(0.0)
        for name, expected_group in zip(joint.BROAD_GROUP_FRACTION_NAMES, (0.01, 0.02, 0.03, 0.02)):
            assert fractions[f"f_{name}_psf_{band}"] == pytest.approx(expected_group)
            assert fractions[f"f_{name}_psf_{band}_err"] == pytest.approx(0.)


def test_broad_fraction_is_split_within_draw_before_summarizing():
    filters = ["g_sdss"]
    prediction = _component_prediction(filters)
    total = np.arange(1., 5.)[:, None]
    line = np.array([0.08, 0.23, 0.25, 0.30])[:, None]
    narrow = np.array([0.01, 0.18, 0.04, 0.19])[:, None]
    broad = line - narrow
    group_shares = np.array([
        [0.9, 0.1, 0.0, 0.0],
        [0.1, 0.2, 0.3, 0.4],
        [0.0, 0.1, 0.4, 0.5],
        [0.3, 0.3, 0.2, 0.2],
    ])[:, None, :]
    group_fractions = broad[:, :, None] * group_shares
    prediction.update(
        pred_fluxes=total,
        spectral_broad_group_photometry=group_fractions * total[:, :, None],
        spectral_line_photometry=(line - 0.03) * total,
        spectral_extrapolated_broad_photometry=0.02 * total,
        spectral_extrapolated_narrow_photometry=0.01 * total,
        constant_agn_fluxes=narrow * total,
        variable_agn_fluxes=(0.75 - narrow) * total,
    )
    f = joint.summarize_band_component_fractions(prediction, filters, bands=("g",))
    assert f["f_broad_psf_g"] == pytest.approx(np.median(line - narrow))
    assert f["f_broad_psf_g"] != pytest.approx(f["f_line_psf_g"] - f["f_narrow_psf_g"])
    assert f["f_broad_psf_g_err"] == pytest.approx(joint.legacy.sym_percentile((line - narrow).ravel())[1])
    assert f["f_host_psf_g"] == pytest.approx(0.25)
    expected_centres = np.median(broad) * group_fractions.mean(axis=0).ravel() / broad.mean()
    for column, name in enumerate(joint.BROAD_GROUP_FRACTION_NAMES):
        assert f[f"f_{name}_psf_g"] == pytest.approx(expected_centres[column])
        assert f[f"f_{name}_psf_g_err"] == pytest.approx(
            joint.legacy.sym_percentile(group_fractions[:, 0, column])[1]
        )
    assert sum(f[f"f_{name}_psf_g"] for name in joint.BROAD_GROUP_FRACTION_NAMES) == pytest.approx(f["f_broad_psf_g"])


def test_band_component_fractions_use_each_filter_column():
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    line = np.array(prediction["spectral_line_photometry"], dtype=float)
    line[:, 1] += 0.2 * np.asarray(prediction["pred_fluxes"])[:, 1]
    prediction["spectral_line_photometry"] = line
    prediction[joint.BROAD_GROUP_PHOTOMETRY_SITE][:, 1, 0] += 0.2 * prediction["pred_fluxes"][:, 1]

    fractions = joint.summarize_band_component_fractions(prediction, filter_names)

    assert fractions["f_line_psf_g"] == pytest.approx(0.33)
    assert fractions["f_cont_psf_g"] == pytest.approx(0.34)
    assert fractions["f_line_psf_r"] == pytest.approx(0.13)


def test_band_component_fractions_require_component_sites():
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    del prediction["spectral_balmer_photometry"]

    with pytest.raises(ValueError, match="spectral_balmer_photometry"):
        joint.summarize_band_component_fractions(prediction, filter_names)


@pytest.mark.parametrize("problem, match", [
    ("missing", "spectral_broad_group_photometry"),
    ("shape", "shape"),
    ("negative", "Negative posterior broad-line flux"),
    ("nonfinite", "Nonfinite posterior broad-line flux"),
    ("sum", "do not sum to broad flux"),
])
def test_broad_group_flux_validation(problem, match):
    prediction = _component_prediction(["g_sdss"])
    key = joint.BROAD_GROUP_PHOTOMETRY_SITE
    if problem == "missing":
        del prediction[key]
    elif problem == "shape":
        prediction[key] = prediction[key][..., :3]
    elif problem == "negative":
        prediction[key][0, 0, 0] = -0.01
    elif problem == "nonfinite":
        prediction[key][0, 0, 0] = np.nan
    elif problem == "sum":
        prediction[key][0, 0, 0] += 0.01
    with pytest.raises(ValueError, match=match):
        joint.summarize_band_component_fractions(prediction, ["g_sdss"], bands=("g",))


def test_broad_group_zero_flux_and_unobserved_band():
    prediction = _component_prediction(["g_sdss"])
    # Native steady line and the subtraction differ by one ulp. There is
    # genuinely zero broad-line flux in every draw.
    prediction["spectral_line_photometry"] = np.nextafter(
        prediction["constant_agn_fluxes"], 0.0
    )
    prediction["spectral_extrapolated_broad_photometry"][:] = 0.
    prediction["spectral_extrapolated_narrow_photometry"][:] = 0.
    prediction[joint.BROAD_GROUP_PHOTOMETRY_SITE][:] = 0.
    # Tiny negative group roundoff must not create a negative measurement.
    prediction[joint.BROAD_GROUP_PHOTOMETRY_SITE][0, 0, 0] = -np.finfo(float).eps * 0.01
    result = joint.summarize_band_component_fractions(prediction, ["g_sdss"], bands=("g",))
    assert result["f_broad_psf_g"] == 0.
    assert result["f_broad_psf_g_err"] == 0.
    for name in joint.BROAD_GROUP_FRACTION_NAMES:
        assert result[f"f_{name}_psf_g"] == 0.
        assert result[f"f_{name}_psf_g_err"] == 0.
    with pytest.raises(ValueError, match="Expected exactly one 'u_sdss' prediction"):
        joint.summarize_band_component_fractions(prediction, ["g_sdss"], bands=("u",))


def test_broad_group_uses_paired_valid_draws_and_zero_median_budget():
    prediction = _component_prediction(["g_sdss"])
    # The first draw is unobserved (zero PSF flux), and must not contribute
    # to either the aggregate broad median or the group shares.
    for name in (
        "pred_fluxes", "variable_agn_fluxes", "constant_agn_fluxes",
        *joint.BAND_LINE_PHOTOMETRY_SITES,
        *joint.BAND_FEII_PHOTOMETRY_SITES,
        *joint.BAND_BALMER_PHOTOMETRY_SITES,
        joint.BROAD_GROUP_PHOTOMETRY_SITE,
    ):
        prediction[name][0] = 0.
    # The other two low-broad draws produce zero broad median. The fourth
    # draw is genuinely positive, and contributes a nonzero group error.
    for index in (1, 2):
        prediction["spectral_line_photometry"][index] = prediction["constant_agn_fluxes"][index]
        prediction["spectral_extrapolated_broad_photometry"][index] = 0.
        prediction["spectral_extrapolated_narrow_photometry"][index] = 0.
        prediction[joint.BROAD_GROUP_PHOTOMETRY_SITE][index] = 0.
    result = joint.summarize_band_component_fractions(prediction, ["g_sdss"], bands=("g",))
    assert result["f_broad_psf_g"] == 0.
    assert result["f_broad_psf_g_err"] == pytest.approx(joint.legacy.sym_percentile([0., 0., 0.08])[1])
    for name in joint.BROAD_GROUP_FRACTION_NAMES:
        assert result[f"f_{name}_psf_g"] == 0.
        assert result[f"f_{name}_psf_g_err"] > 0.


def test_broad_group_float32_budget_roundoff_and_correlated_draws():
    prediction = _component_prediction(["g_sdss"])
    # Broad flux is deliberately tiny relative to narrow flux in one draw,
    # so separately rounding the native sites to float32 can produce a
    # cancellation larger than a float64-only tolerance.
    broad = np.array([1e-9, 0.08, 0.03, 0.11])[:, None]
    narrow = np.array([0.05, 0.20, 0.10, 0.03])[:, None]
    total = prediction["pred_fluxes"]
    shares = np.array([[.1, .2, .3, .4], [.8, .1, .1, 0.], [.2, .3, .1, .4], [0., .2, .5, .3]])
    prediction["constant_agn_fluxes"] = narrow * total
    prediction["spectral_line_photometry"] = (broad+narrow) * total
    prediction["spectral_extrapolated_broad_photometry"][:] = 0.
    prediction["spectral_extrapolated_narrow_photometry"][:] = 0.
    prediction[joint.BROAD_GROUP_PHOTOMETRY_SITE] = broad[:, :, None] * total[:, :, None] * shares[:, None, :]
    full = joint.summarize_band_component_fractions(prediction, ["g_sdss"], bands=("g",))
    floated = dict(prediction)
    for site in (
        "pred_fluxes", "variable_agn_fluxes", "constant_agn_fluxes",
        *joint.BAND_LINE_PHOTOMETRY_SITES,
        *joint.BAND_FEII_PHOTOMETRY_SITES,
        *joint.BAND_BALMER_PHOTOMETRY_SITES,
        joint.BROAD_GROUP_PHOTOMETRY_SITE,
    ):
        floated[site] = floated[site].astype(np.float32)
    result = joint.summarize_band_component_fractions(floated, ["g_sdss"], bands=("g",))
    for key, expected in full.items():
        assert result[key] == pytest.approx(expected, abs=2e-8)
    floated[joint.BROAD_GROUP_PHOTOMETRY_SITE][1, 0, 1] += 1e-3
    with pytest.raises(ValueError, match="do not sum to broad flux"):
        joint.summarize_band_component_fractions(floated, ["g_sdss"], bands=("g",))


def test_catalog_summary_combines_latent_and_deterministic_scalar_sites():
    samples = {
        "pl_slope": np.array([-1.9, -1.7]),
        "latent_vector": np.ones((2, 3)),
    }
    prediction = {
        "fracAGN_5100_fit": np.array([0.6, 0.8]),
        "formed_stellar_mass": np.array([1.0e10, 1.2e10]),
        "pred_fluxes": np.ones((2, 5)),
    }

    result = summarize_catalog_posterior(samples, prediction)

    assert result["pl_slope"] == pytest.approx(-1.8)
    assert result["fracAGN_5100_fit"] == pytest.approx(0.7)
    assert result["formed_stellar_mass"] == pytest.approx(1.1e10)
    assert "pl_slope_err" in result
    assert "fracAGN_5100_fit_err" in result
    assert "formed_stellar_mass_err" in result
    assert "latent_vector" not in result
    assert "pred_fluxes" not in result


def test_catalog_prediction_requests_legacy_csv_scalar_sites_via_public_api():
    class DummyFitter:
        def predict(self, *, kind, **kwargs):
            assert kind == "photometry"
            self.prediction_kwargs = kwargs
            return {"fracAGN_5100_fit": np.array([0.6, 0.8])}

    fitter = DummyFitter()

    prediction = predict_catalog_posterior(fitter, kind="photometry")

    assert "fracAGN_5100_fit" in prediction
    assert set(joint.LEGACY_CSV_SCALAR_PREDICTION_SITES) <= set(
        fitter.prediction_kwargs["extra_return_sites"]
    )
    assert set(joint.M2500_POSTERIOR_SITES) <= set(
        fitter.prediction_kwargs["required_return_sites"]
    )
    assert joint.BROAD_GROUP_PHOTOMETRY_SITE in fitter.prediction_kwargs["required_return_sites"]


def test_sdss_psf_host_fraction_uses_prediction_only_typical_fwhm():
    prediction = {
        "rest_wave": np.array([2000.0, 3000.0]),
        "host_total_rest_sed": np.array([[1.0, 3.0], [2.0, 4.0]]),
        "dust_rest_sed": np.array([[0.2, 0.4], [0.1, 0.3]]),
        "agn_rest_sed": np.array([[4.0, 6.0], [5.0, 7.0]]),
        "log_host_capture_scale_arcsec_fit": np.log(np.array([1.0, 2.0])),
    }

    result = joint.add_sdss_psf_host_fraction_prediction(prediction)

    effective_radius = (
        np.sqrt(2.0) * joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC / 2.354820045
    )
    capture = effective_radius**2 / (
        effective_radius**2 + np.array([1.0, 2.0]) ** 2
    )
    host = np.array([2.3, 3.2])
    agn = np.array([5.0, 6.0])
    expected = capture * host / (agn + capture * host)
    np.testing.assert_allclose(
        result["component_host_capture_fraction"][:, 0], capture
    )
    np.testing.assert_allclose(result["component_host_fraction"][:, 0], expected)
    assert "component_host_fraction" not in prediction


def _host_fraction_prediction(host_scale_arcsec):
    host_scale_arcsec = np.asarray(host_scale_arcsec, dtype=float)
    n_draws = host_scale_arcsec.size
    return {
        "rest_wave": np.array([2000.0, 3000.0]),
        "host_total_rest_sed": np.tile([1.0, 3.0], (n_draws, 1)),
        "dust_rest_sed": np.tile([0.2, 0.4], (n_draws, 1)),
        "agn_rest_sed": np.tile([4.0, 6.0], (n_draws, 1)),
        "log_host_capture_scale_arcsec_fit": np.log(host_scale_arcsec),
    }


def test_psf_host_fraction_circular_law_is_bit_identical_to_old_formula():
    host_scale = np.array([0.3, 1.0, 2.0, 5.0])
    prediction = _host_fraction_prediction(host_scale)
    effective_radius = (
        np.sqrt(2.0) * joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC / 2.354820045
    )
    old_capture = effective_radius**2 / (
        effective_radius**2 + np.exp(np.log(host_scale)) ** 2
    )
    host, agn = 2.3, 5.0
    old_fraction = old_capture * host / (agn + old_capture * host)

    class OldConfig:
        class galaxy:
            pass

    for law in (joint.psf_host_response_of(OldConfig()), "circular"):
        assert law == "circular"
        result = joint.add_sdss_psf_host_fraction_prediction(
            prediction, psf_host_response=law
        )
        np.testing.assert_array_equal(
            result["component_host_capture_fraction"][:, 0], old_capture
        )
        np.testing.assert_array_equal(
            result["component_host_fraction"][:, 0], old_fraction
        )


def test_psf_host_fraction_gaussian_fit_law_uses_gaussian_response():
    from jaxsedfit.model import aperture
    from scipy.special import exp1

    if not hasattr(aperture, "_gaussian_psf_fit_capture_fraction"):
        pytest.skip("JAXSEDFit lacks the gaussian_fit PSF host response.")
    host_scale = np.array([0.3, 1.0, 2.0, 5.0])
    result = joint.add_sdss_psf_host_fraction_prediction(
        _host_fraction_prediction(host_scale), psf_host_response="gaussian_fit"
    )
    sigma = joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC / 2.354820045
    a = host_scale**2 / (4.0 * sigma**2)
    # Gaussian PSF-fit response P(a) = 1 - a exp(a) E1(a), evaluated with scipy.
    capture = 1.0 - a * np.exp(a) * exp1(a)
    host, agn = 2.3, 5.0
    expected = capture * host / (agn + capture * host)
    np.testing.assert_allclose(
        result["component_host_capture_fraction"][:, 0], capture, rtol=1e-10
    )
    np.testing.assert_allclose(
        result["component_host_fraction"][:, 0], expected, rtol=1e-10
    )


def test_psf_host_fraction_gaussian_fit_vs_circular_extended_and_compact():
    from jaxsedfit.model import aperture

    if not hasattr(aperture, "_gaussian_psf_fit_capture_fraction"):
        pytest.skip("JAXSEDFit lacks the gaussian_fit PSF host response.")
    fwhm = joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC
    # Extended host R/FWHM = 1.1, compact host R/FWHM = 0.25.
    prediction = _host_fraction_prediction(np.array([1.1 * fwhm, 0.25 * fwhm]))
    circular = joint.add_sdss_psf_host_fraction_prediction(
        prediction, psf_host_response="circular"
    )["component_host_fraction"][:, 0]
    gaussian = joint.add_sdss_psf_host_fraction_prediction(
        prediction, psf_host_response="gaussian_fit"
    )["component_host_fraction"][:, 0]
    assert gaussian[0] > circular[0]
    assert gaussian[1] < circular[1]
    assert circular[1] - gaussian[1] < 0.05 * circular[1]


def test_psf_host_response_of_reads_config_and_rejects_unknown_law():
    class Galaxy:
        psf_host_response = " Gaussian_Fit "

    class Config:
        galaxy = Galaxy()

    assert joint.psf_host_response_of(Config()) == "gaussian_fit"
    assert joint.psf_host_response_of(object()) == "circular"
    with pytest.raises(ValueError, match="Unknown psf_host_response"):
        joint.psf_host_capture_fraction(1.0, 1.0, "annulus")


def test_verify_new_posterior_bundle_requires_v2_schema(tmp_path):
    current = tmp_path / "current.h5"
    with h5py.File(current, "w") as handle:
        handle.attrs["posterior_bundle_format"] = joint.POSTERIOR_BUNDLE_FORMAT
    assert verify_new_posterior_bundle(current) == current

    old = tmp_path / "old.h5"
    with h5py.File(old, "w") as handle:
        handle.attrs["posterior_bundle_format"] = "jaxsedfit_samples_meta_v1"
    with pytest.raises(ValueError, match="expected 'jaxsedfit_samples_meta_v2'"):
        verify_new_posterior_bundle(old)


def test_resume_preflight_rejects_old_and_accepts_main_bundle(tmp_path):
    args = _hybrid_args(tmp_path)
    rec = _run_record()
    path = joint.posterior_bundle_path(args.resume, rec)
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("samples/log_agn_amp", data=np.ones(2))

    with pytest.raises(
        joint.IncompatibleHostCaptureResumeError,
        match="static SDSS ugriz PSF FWHMs",
    ):
        joint.preflight_resume_host_capture_bundles([rec], args)

    with h5py.File(path, "a") as handle:
        handle.attrs[joint.HOST_CAPTURE_BUNDLE_ATTR] = (
            joint.HOST_CAPTURE_BUNDLE_MARKER
        )
        handle.attrs[joint.HOST_CAPTURE_PSF_FWHM_ATTR] = (
            joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC
        )
        handle.attrs[joint.HOST_CAPTURE_QVC_FWHM_ATTR] = np.asarray(
            [joint.SDSS_STATIC_PSF_FWHM_ARCSEC[band] for band in "ugriz"]
        )
        handle.create_dataset("samples/log_host_capture_scale_arcsec", data=np.ones(2))
    joint.preflight_resume_host_capture_bundles([rec], args)


def test_resume_validation_rejects_missing_spatial_scale_capture_fractions(
    tmp_path,
):
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    fitter = SimpleNamespace(
        config=SimpleNamespace(
            likelihood=SimpleNamespace(
                use_host_capture_model=True,
                reference_spectrum_floor=0.08,
                reference_photometry_floor=0.10,
                reference_agn_floor=0.15,
            ),
            photometry=SimpleNamespace(
                filter_names=filter_names,
                photometry_method=["psf"] * 5,
                psf_fwhm_arcsec=[
                    joint.SDSS_STATIC_PSF_FWHM_ARCSEC[band] for band in "ugriz"
                ],
            ),
        ),
        samples={
            "log_host_capture_scale_arcsec": np.zeros(4),
            "missing_psf_host_capture_fraction": np.full((4, 1), 0.5),
        },
    )

    with pytest.raises(
        joint.IncompatibleHostCaptureResumeError,
        match="without spatial metadata",
    ):
        joint.validate_resume_host_capture_fitter(fitter, tmp_path / "samples.h5")


def test_resume_bal_validation_requires_saved_bal_components(tmp_path):
    path = tmp_path / "bal_samples.h5"
    fitter = SimpleNamespace(
        config=SimpleNamespace(
            agn=SimpleNamespace(custom_components=())
        )
    )

    with pytest.raises(
        joint.IncompatibleBALResumeError,
        match="lacks BAL components",
    ):
        joint.validate_resume_bal_fitter(fitter, path)

    fitter.config.agn.custom_components = tuple(
        SimpleNamespace(
            name=name,
            metadata={"component_type": "bal_absorption"},
        )
        for name in ("bal_nv", "bal_siiv", "bal_civ")
    )
    joint.validate_resume_bal_fitter(fitter, path)

    with pytest.raises(
        joint.IncompatibleBALResumeError,
        match="BAL fitting is disabled",
    ):
        joint.validate_resume_bal_fitter(
            fitter,
            path,
            expected_enabled=False,
        )

    fitter.config.agn.custom_components = ()
    joint.validate_resume_bal_fitter(
        fitter,
        path,
        expected_enabled=False,
    )


@pytest.mark.parametrize(
    ("wave_obs", "saved_enabled"),
    [
        ([6000.0, 7000.0, 8000.0], True),
        ([6200.0, 7000.0, 8000.0], False),
        ([6000.0, 7000.0, 7800.0], False),
    ],
)
def test_resume_balmer_continuum_validation_accepts_matching_policy(
    tmp_path,
    wave_obs,
    saved_enabled,
):
    fitter = SimpleNamespace(
        config=SimpleNamespace(
            agn=SimpleNamespace(fit_balmer_continuum=saved_enabled),
            spectroscopy=SimpleNamespace(
                wave_obs=wave_obs,
                mask=[True] * len(wave_obs),
            ),
        )
    )

    joint.validate_resume_balmer_continuum_fitter(
        fitter,
        tmp_path / "samples.h5",
        SimpleNamespace(fit_bc=True),
        redshift=1.0,
    )


@pytest.mark.parametrize("saved_enabled", [False, True])
def test_resume_balmer_continuum_validation_rejects_mismatch(
    tmp_path,
    saved_enabled,
):
    wave_obs = (
        [6000.0, 7000.0, 8000.0]
        if not saved_enabled
        else [6200.0, 7000.0, 7800.0]
    )
    fitter = SimpleNamespace(
        config=SimpleNamespace(
            agn=SimpleNamespace(fit_balmer_continuum=saved_enabled),
            spectroscopy=SimpleNamespace(wave_obs=wave_obs, mask=[True] * 3),
        )
    )

    with pytest.raises(
        joint.IncompatibleBalmerContinuumResumeError,
        match="current coverage policy requires",
    ):
        joint.validate_resume_balmer_continuum_fitter(
            fitter,
            tmp_path / "samples.h5",
            SimpleNamespace(fit_bc=True),
            redshift=1.0,
        )


def test_resume_balmer_continuum_no_fit_option_always_wins(tmp_path):
    fitter = SimpleNamespace(
        config=SimpleNamespace(
            agn=SimpleNamespace(fit_balmer_continuum=True),
            spectroscopy=SimpleNamespace(
                wave_obs=[6000.0, 8000.0],
                mask=[True, True],
            ),
        )
    )

    with pytest.raises(joint.IncompatibleBalmerContinuumResumeError):
        joint.validate_resume_balmer_continuum_fitter(
            fitter,
            tmp_path / "samples.h5",
            SimpleNamespace(fit_bc=False),
            redshift=1.0,
        )


def test_resume_preflight_rejects_shared_group_bundle(tmp_path):
    args = _hybrid_args(tmp_path)
    rec = _run_record()
    path = joint.posterior_bundle_path(args.resume, rec)
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as handle:
        handle.attrs[joint.HOST_CAPTURE_BUNDLE_ATTR] = "qvc_sdss_psf"
        handle.attrs[joint.HOST_CAPTURE_PSF_FWHM_ATTR] = 1.4
        handle.create_dataset("samples/host_capture_group_fraction", data=np.ones((2, 1)))
    with pytest.raises(joint.IncompatibleHostCaptureResumeError):
        joint.preflight_resume_host_capture_bundles([rec], args)


def test_resume_preflight_allows_only_explicitly_unannotated_main_bundle(
    tmp_path,
):
    args = _hybrid_args(tmp_path)
    args.allow_unannotated_resume_bundle = True
    rec = _run_record()
    path = joint.posterior_bundle_path(args.resume, rec)
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("samples/log_host_capture_scale_arcsec", data=np.ones(2))

    with pytest.warns(RuntimeWarning, match="Explicitly accepting"):
        joint.preflight_resume_host_capture_bundles([rec], args)

    with h5py.File(path, "a") as handle:
        handle.attrs[joint.HOST_CAPTURE_BUNDLE_ATTR] = "some_other_group"
    with pytest.raises(
        joint.IncompatibleHostCaptureResumeError,
        match="static SDSS ugriz PSF FWHMs",
    ):
        joint.preflight_resume_host_capture_bundles([rec], args)


def test_prepared_resume_records_filter_in_requested_order(tmp_path):
    path = tmp_path / "prepared.csv"
    pd.DataFrame(
        {
            "object_id": ["2", "1"],
            "sdss_name": ["second", "first"],
            "plate": [2, 1],
            "fiber": [20, 10],
            "mjd": [52_002, 52_001],
            "z": [2.0, 1.0],
            "ra": [20.0, 10.0],
            "dec": [0.2, 0.1],
        }
    ).to_csv(path, index=False)

    records = joint.load_prepared_resume_records(path, ["1", "2"])

    assert [record["object_id"] for record in records] == ["1", "2"]
    assert [record["sdss_name"] for record in records] == ["first", "second"]


def test_prepared_resume_records_reject_missing_requested_id(tmp_path):
    path = tmp_path / "prepared.csv"
    pd.DataFrame(
        {
            "object_id": ["1"],
            "sdss_name": ["first"],
            "plate": [1],
            "fiber": [10],
            "mjd": [52_001],
            "z": [1.0],
            "ra": [10.0],
            "dec": [0.1],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="lack 1 requested"):
        joint.load_prepared_resume_records(path, ["2"])


def test_resume_build_records_uses_prepared_manifest_without_sed_reload(tmp_path):
    path = tmp_path / "prepared.csv"
    pd.DataFrame(
        {
            "object_id": ["1"],
            "sdss_name": ["first"],
            "plate": [1],
            "fiber": [10],
            "mjd": [52_001],
            "z": [1.0],
            "ra": [10.0],
            "dec": [0.1],
        }
    ).to_csv(path, index=False)
    args = SimpleNamespace(
        resume="old_run",
        resume_only=True,
        resume_records_path=str(path),
        filter_object_id=["1"],
        sed_photometry_path=str(tmp_path / "deliberately_missing.csv"),
    )

    records = joint.build_records(args)

    assert [record["object_id"] for record in records] == ["1"]
    assert "_joint_photometry" not in records[0]


def test_hybrid_resume_build_records_retains_fresh_fallback_photometry(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        joint.legacy,
        "build_records",
        lambda args: [{"object_id": "1"}],
    )
    monkeypatch.setattr(
        joint,
        "load_saved_sed_photometry",
        lambda path: pd.DataFrame(
            {
                "source_id": ["1"],
                "filter_name": ["W1"],
                "flux_mjy": [1.0],
                "flux_err_mjy": [0.1],
            }
        ),
    )
    args = SimpleNamespace(
        resume="old_run",
        resume_only=False,
        resume_records_path=None,
        sed_photometry_path=str(tmp_path / "photometry.csv"),
    )

    records = joint.build_records(args)

    assert records[0]["_joint_photometry"][0]["filter_name"] == "W1"


def test_build_records_requires_override_for_every_selected_object(
    monkeypatch, tmp_path
):
    base_path = tmp_path / "base.csv"
    pd.DataFrame(
        {
            "object_id": ["1", "2"],
            "filter_name": ["W1", "W1"],
            "flux_mjy": [1.0, 1.0],
            "flux_err_mjy": [0.1, 0.1],
        }
    ).to_csv(base_path, index=False)
    override_path = tmp_path / "sdss.csv"
    _sdss_override_frame(object_id="1").to_csv(override_path, index=False)
    selected_records = [{"object_id": "1"}]
    monkeypatch.setattr(
        joint.legacy,
        "build_records",
        lambda args: [dict(record) for record in selected_records],
    )
    args = SimpleNamespace(
        resume=None,
        resume_only=False,
        resume_records_path=None,
        filter_object_id=["1"],
        sed_photometry_path=str(base_path),
        sdss_psf_photometry_path=str(override_path),
    )

    records = joint.build_records(args)

    assert len(records[0]["_joint_sdss_psf_photometry"]) == 5
    assert {
        row["filter_name"] for row in records[0]["_joint_sdss_psf_photometry"]
    } == {f"{band}_sdss" for band in "ugriz"}

    selected_records.append({"object_id": "2"})
    args.filter_object_id = ["1", "2"]

    with pytest.raises(ValueError, match=r"lacks selected object ID.*2"):
        joint.build_records(args)


def test_parse_args_rejects_no_deredden_for_mandatory_v3_colors(tmp_path):
    with pytest.raises(SystemExit):
        joint.parse_args(
            [
                "--mode", "fit",
                str(tmp_path / "out.h5"),
                "--sed-photometry-path", str(tmp_path / "phot.csv"),
                "--filter_object_id", "1",
                "--no-deredden",
            ]
        )


def test_parse_args_bal_is_default_and_no_bal_is_opt_out(tmp_path):
    common = [
        "--mode", "fit",
        str(tmp_path / "out.h5"),
        "--sed-photometry-path", str(tmp_path / "phot.csv"),
        "--filter_object_id", "1",
    ]

    assert joint.parse_args(common).fit_bal is True
    assert joint.parse_args([*common, "--no-bal"]).fit_bal is False
    # Retain the old opt-in spelling as a hidden compatibility alias.
    assert joint.parse_args([*common, "--fit-bal"]).fit_bal is True


def test_parse_args_accepts_fit_bal_with_resume(tmp_path):
    resume_dir = tmp_path / "old" / "all"
    resume_dir.mkdir(parents=True)

    args = joint.parse_args(
        [
            "--mode", "fit",
            str(tmp_path / "out.h5"),
            "--sed-photometry-path", str(tmp_path / "phot.csv"),
            "--filter_object_id", "1",
            "--fit-bal",
            "--resume", str(resume_dir),
        ]
    )

    assert args.fit_bal is True
    assert args.resume == str(resume_dir)


def test_parse_args_rejects_removed_no_host_capture_baseline_flag(tmp_path):
    common = [
        "--mode", "fit",
        str(tmp_path / "out.h5"),
        "--sed-photometry-path", str(tmp_path / "phot.csv"),
        "--filter_object_id", "1",
    ]

    with pytest.raises(SystemExit):
        joint.parse_args([*common, "--no-host-capture-model"])


def test_parse_args_resume_keeps_current_inputs_and_separate_destinations(tmp_path):
    resume_dir = tmp_path / "old_run" / "all"
    resume_dir.mkdir(parents=True)

    args = joint.parse_args(
        [
            "--mode",
            "fit",
            str(tmp_path / "new" / "chunk.h5"),
            "--sed-photometry-path",
            str(tmp_path / "current_photometry.csv"),
            "--filter_object_id",
            "1452887",
            "--resume",
            str(resume_dir),
            "--output-dir",
            str(tmp_path / "new" / "all"),
            "--fig-dir",
            str(tmp_path / "new_plots"),
        ]
    )

    assert args.filter_object_id == ["1452887"]
    assert args.sed_photometry_path.endswith("current_photometry.csv")
    assert args.resume == str(resume_dir)
    assert args.resume_run_name == "old_run"
    assert args.output_dir != args.resume


def test_parse_args_accepts_experiment_sdss_psf_photometry_path(tmp_path):
    override = tmp_path / "sdss.csv"
    args = joint.parse_args(
        [
            "--mode",
            "fit",
            str(tmp_path / "out.h5"),
            "--sed-photometry-path",
            str(tmp_path / "phot.csv"),
            "--sdss-psf-photometry-path",
            str(override),
            "--filter_object_id",
            "1414639",
        ]
    )

    assert args.sdss_psf_photometry_path == str(override)


def test_load_sdss_spectrum_selection_overrides(tmp_path):
    path = tmp_path / "spectrum.csv"
    pd.DataFrame(
        {
            "object_id": ["1414639"],
            "plate": [698],
            "mjd": [52203],
            "fiber": [279],
            "z": [0.3036496],
        }
    ).to_csv(path, index=False)

    selection = joint.load_sdss_spectrum_selection_overrides(path).iloc[0]

    assert selection["object_id"] == "1414639"
    assert selection["plate"] == 698
    assert selection["mjd"] == 52203
    assert selection["fiber"] == 279
    assert selection["z"] == pytest.approx(0.3036496)


@pytest.mark.parametrize(
    "rows,match",
    [
        (
            [
                {"object_id": "1", "plate": 1, "mjd": 2, "fiber": 3, "z": 0.3},
                {"object_id": "1", "plate": 4, "mjd": 5, "fiber": 6, "z": 0.4},
            ],
            "duplicate",
        ),
        (
            [{"object_id": "1", "plate": 1, "mjd": 2, "fiber": 0, "z": 0.3}],
            "positive integer",
        ),
        (
            [{"object_id": "1", "plate": 1, "mjd": 2, "fiber": 3, "z": float("nan")}],
            "non-finite",
        ),
    ],
)
def test_load_sdss_spectrum_selection_overrides_rejects_invalid(
    tmp_path, rows, match
):
    path = tmp_path / "spectrum.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match=match):
        joint.load_sdss_spectrum_selection_overrides(path)


def test_build_records_applies_exact_sdss_spectrum_selection(monkeypatch, tmp_path):
    selection_path = tmp_path / "spectrum.csv"
    pd.DataFrame(
        {
            "object_id": ["1414639"],
            "plate": [698],
            "mjd": [52203],
            "fiber": [279],
            "z": [0.3036496],
        }
    ).to_csv(selection_path, index=False)
    phot_path = tmp_path / "phot.csv"
    pd.DataFrame(
        columns=["source_id", "filter_name", "flux_mjy", "flux_err_mjy"]
    ).to_csv(phot_path, index=False)
    monkeypatch.setattr(
        joint.legacy,
        "build_records",
        lambda args: [
            {
                "object_id": "1414639",
                "plate": 4230,
                "mjd": 55483,
                "fiber": 232,
                "z": 0.3042515647,
            }
        ],
    )
    args = SimpleNamespace(
        resume=None,
        resume_only=False,
        resume_records_path=None,
        filter_object_id=["1414639"],
        sed_photometry_path=str(phot_path),
        sdss_psf_photometry_path=None,
        sdss_spectrum_selection_path=str(selection_path),
    )

    record = joint.build_records(args)[0]

    assert (record["plate"], record["mjd"], record["fiber"]) == (698, 52203, 279)
    assert record["z"] == pytest.approx(0.3036496)


def test_parse_args_accepts_experiment_sdss_spectrum_selection_path(tmp_path):
    selection = tmp_path / "spectrum.ecsv"
    args = joint.parse_args(
        [
            "--mode",
            "fit",
            str(tmp_path / "out.h5"),
            "--sed-photometry-path",
            str(tmp_path / "phot.csv"),
            "--sdss-spectrum-selection-path",
            str(selection),
            "--filter_object_id",
            "1414639",
        ]
    )

    assert args.sdss_spectrum_selection_path == str(selection)


def test_parse_args_rejects_resume_output_directory_alias(tmp_path):
    resume_dir = tmp_path / "same" / "all"
    resume_dir.mkdir(parents=True)

    with pytest.raises(SystemExit):
        joint.parse_args(
            [
                "--mode",
                "fit",
                str(tmp_path / "chunk.csv"),
                "--sed-photometry-path",
                str(tmp_path / "photometry.csv"),
                "--filter_object_id",
                "1452887",
                "--resume",
                str(resume_dir),
                "--output-dir",
                str(resume_dir),
            ]
        )


@pytest.mark.parametrize(
    "flag",
    ["--resume-only", "--allow-unannotated-resume-bundle"],
)
def test_parse_args_requires_resume_for_resume_safety_flags(tmp_path, flag):
    with pytest.raises(SystemExit):
        joint.parse_args(
            [
                "--mode",
                "fit",
                str(tmp_path / "chunk.h5"),
                "--sed-photometry-path",
                str(tmp_path / "photometry.csv"),
                "--filter_object_id",
                "1452887",
                flag,
            ]
        )


def test_parse_args_requires_resume_for_prepared_records(tmp_path):
    records = tmp_path / "records.csv"
    records.write_text("object_id\n1452887\n")
    with pytest.raises(SystemExit):
        joint.parse_args(
            [
                "--mode",
                "fit",
                str(tmp_path / "chunk.h5"),
                "--sed-photometry-path",
                str(tmp_path / "photometry.csv"),
                "--filter_object_id",
                "1452887",
                "--resume-records-path",
                str(records),
            ]
        )


def test_parse_args_requires_resume_only_for_prepared_records(tmp_path):
    resume_dir = tmp_path / "old" / "all"
    resume_dir.mkdir(parents=True)
    records = tmp_path / "records.csv"
    records.write_text("object_id\n1452887\n")
    with pytest.raises(SystemExit):
        joint.parse_args(
            [
                "--mode",
                "fit",
                str(tmp_path / "chunk.h5"),
                "--sed-photometry-path",
                str(tmp_path / "photometry.csv"),
                "--filter_object_id",
                "1452887",
                "--resume",
                str(resume_dir),
                "--resume-records-path",
                str(records),
            ]
        )


def test_hybrid_missing_bundle_reports_missing_file(monkeypatch, tmp_path):
    args = _hybrid_args(tmp_path)
    with pytest.raises(
        FileNotFoundError,
        match="Missing saved posterior",
    ):
        joint.run_hybrid_fit(_run_record(), args)


def test_hybrid_bad_bundle_cleans_new_artifacts_and_falls_back(monkeypatch, tmp_path):
    args = _hybrid_args(tmp_path)
    source = joint.posterior_bundle_path(args.resume, _run_record())
    source.parent.mkdir(parents=True)
    source.write_bytes(b"old posterior")

    def failing_resume(rec, received_args, source_path):
        new_bundle = joint.posterior_bundle_path(received_args.output_dir, rec)
        new_bundle.parent.mkdir(parents=True)
        new_bundle.write_bytes(b"partial")
        sed_path = joint.sed_figure_path(received_args.fig_dir, rec)
        sed_path.parent.mkdir(parents=True)
        sed_path.write_bytes(b"partial")
        raise ValueError("incompatible posterior")

    fresh_calls = []

    def fake_fresh(rec, received_args, **kwargs):
        fresh_calls.append(kwargs)
        return {"fit_ok": True, **kwargs}

    monkeypatch.setattr(joint, "_run_resumed_fit", failing_resume)
    monkeypatch.setattr(joint, "run_one_fit", fake_fresh)

    result = joint.run_hybrid_fit(_run_record(), args)

    assert result["execution_mode"] == "fresh_resume_failed"
    assert "incompatible posterior" in result["resume_error_message"]
    assert not joint.posterior_bundle_path(args.output_dir, _run_record()).exists()
    assert not joint.sed_figure_path(args.fig_dir, _run_record()).exists()
    assert source.read_bytes() == b"old posterior"
    assert len(fresh_calls) == 1


def test_hybrid_resume_only_cleans_artifacts_without_fresh_fit(
    monkeypatch, tmp_path
):
    args = _hybrid_args(tmp_path)
    args.resume_only = True
    rec = _run_record()
    source = joint.posterior_bundle_path(args.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"posterior")

    def failing_resume(rec, received_args, source_path):
        new_bundle = joint.posterior_bundle_path(received_args.output_dir, rec)
        new_bundle.parent.mkdir(parents=True)
        new_bundle.write_bytes(b"partial")
        raise ValueError("prediction failed")

    monkeypatch.setattr(joint, "_run_resumed_fit", failing_resume)
    monkeypatch.setattr(
        joint,
        "run_one_fit",
        lambda *args, **kwargs: pytest.fail("must not launch a fresh refit"),
    )

    with pytest.raises(RuntimeError, match="fresh Optax/NUTS fit was not started"):
        joint.run_hybrid_fit(rec, args)

    assert not joint.posterior_bundle_path(args.output_dir, rec).exists()
    assert source.read_bytes() == b"posterior"


def test_hybrid_m2500_reconstruction_error_does_not_refit(monkeypatch, tmp_path):
    args = _hybrid_args(tmp_path)
    source = joint.posterior_bundle_path(args.resume, _run_record())
    source.parent.mkdir(parents=True)
    source.write_bytes(b"posterior")

    def fail_resume(*args, **kwargs):
        raise joint.M2500ReconstructionError("missing regenerated ebv_agn")

    monkeypatch.setattr(joint, "_run_resumed_fit", fail_resume)
    monkeypatch.setattr(
        joint,
        "run_one_fit",
        lambda *args, **kwargs: pytest.fail("must not launch a fresh refit"),
    )

    with pytest.raises(
        joint.M2500ReconstructionError,
        match="missing regenerated ebv_agn",
    ):
        joint.run_hybrid_fit(_run_record(), args)


def test_fresh_m2500_reconstruction_error_is_not_silenced(monkeypatch, tmp_path):
    args = _hybrid_args(tmp_path)
    args.cache_dir = str(tmp_path / "cache")

    def fail_load(*args, **kwargs):
        raise joint.M2500ReconstructionError("systemic m2500 failure")

    monkeypatch.setattr(joint.legacy, "load_spec_from_cache", fail_load)

    with pytest.raises(
        joint.M2500ReconstructionError,
        match="systemic m2500 failure",
    ):
        joint.run_one_fit(_run_record(), args)


def _dummy_resume_fitter_cls(rec, prediction, filter_names, agn=None):
    class DummyFitter:
        predictive = {"stale": np.array([1.0])}
        samples = {
            "log_agn_amp": np.log(np.array([1.0e38, 1.1e38, 1.2e38, 1.3e38])),
            "pl_slope": np.full(4, -1.8),
            "pl_bend_loc": np.full(4, 1000.0),
            "pl_bend_width": np.full(4, 10.0),
            "log_host_capture_scale_arcsec": np.zeros(4),
        }
        config = SimpleNamespace(
            observation=SimpleNamespace(
                object_id=joint.joint_saved_name(rec),
                redshift=rec["z"],
            ),
            photometry=SimpleNamespace(
                filter_names=filter_names,
                photometry_method=["psf"] * 5,
                psf_fwhm_arcsec=[
                    joint.SDSS_STATIC_PSF_FWHM_ARCSEC[band] for band in "ugriz"
                ],
            ),
            likelihood=SimpleNamespace(
                use_host_capture_model=True,
                reference_spectrum_floor=0.08,
                reference_photometry_floor=0.10,
                reference_agn_floor=0.15,
            ),
            agn=SimpleNamespace(**(agn or {})),
            galaxy=SimpleNamespace(cosmology_h0=70.0, cosmology_om0=0.3),
        )

        @staticmethod
        def _predictive_return_sites(kind, **kwargs):
            return ["pred_fluxes", "variable_agn_fluxes"]

        def predict(self, *, kind, **kwargs):
            assert kind == "plot"
            assert self.predictive is None
            assert set(joint.M2500_POSTERIOR_SITES) <= set(
                kwargs["required_return_sites"]
            )
            return prediction

        def save(self, output_dir):
            path = joint.posterior_bundle_path(output_dir, rec)
            path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(path, "w") as handle:
                handle.attrs["posterior_bundle_format"] = joint.POSTERIOR_BUNDLE_FORMAT
                handle.create_dataset(
                    "samples/log_agn_amp", data=self.samples["log_agn_amp"]
                )
                handle.create_dataset(
                    "samples/log_host_capture_scale_arcsec",
                    data=self.samples["log_host_capture_scale_arcsec"],
                )
            return path

        def plot_sed(self, *, output_path, show, plot_residual=True, rest_frame=False):
            assert rest_frame is True
            assert plot_residual is True
            assert show is False
            fig = plt.figure()
            fig.savefig(output_path)
            return fig

    return DummyFitter


def test_resumed_fit_recomputes_and_writes_new_schema(monkeypatch, tmp_path):
    rec = _run_record()
    args = _hybrid_args(tmp_path)
    source = joint.posterior_bundle_path(args.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"immutable old posterior")
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update(
        {
            "ebv_gal": np.full(4, 0.02),
            "ebv_agn": np.full(4, 0.03),
        }
    )

    DummyFitter = _dummy_resume_fitter_cls(rec, prediction, filter_names)

    monkeypatch.setitem(
        sys.modules,
        "jaxsedfit",
        SimpleNamespace(JAXSEDFit=SimpleNamespace(load=lambda path: DummyFitter())),
    )
    monkeypatch.setattr(
        joint,
        "save_spectrum_figure",
        lambda fitter, record, fig_dir: Path(fig_dir) / "spectrum.pdf",
    )

    result = joint.run_hybrid_fit(rec, args)

    _assert_spectral_fraction_summary(result)
    assert result["fit_ok"] is True
    assert result["execution_mode"] == "resumed"
    assert np.isnan(result["stellar_escaping_uv_specific_rate_scale_gyr_inv"])
    assert joint.read_hdf5_provenance(result["fit_result_path"])["stellar_escaping_uv_specific_rate_scale_gyr_inv"] is None
    assert np.isnan(result["stellar_to_nuclear_disk_uv_ratio_scale"])
    assert joint.read_hdf5_provenance(result["fit_result_path"])["stellar_to_nuclear_disk_uv_ratio_scale"] is None
    assert result["object_id"] == rec["object_id"]
    assert result["resumed_from_run"] == "old_run"
    assert result["joint_reduced_chi2"] == pytest.approx(9.0)
    assert result["f_AGN_psf_g"] == pytest.approx(0.7)
    assert result["f_broad_mgii_psf_g"] == pytest.approx(0.01)
    assert result["f_broad_ciii_psf_g"] == pytest.approx(0.03)
    assert result["f_host_2500_psf"] == pytest.approx(0.35)
    assert result["fracAGN_5100_fit"] == pytest.approx(0.7)
    assert result["fracAGN_5100_fit_err"] == pytest.approx(0.068)
    assert result["formed_stellar_mass"] == pytest.approx(1.1e10)
    assert result["a_2500_galaxy"] > 0.0
    assert result["a_2500_internal"] > 0.0
    assert result["a_2500_total"] == pytest.approx(
        result["a_2500_galaxy"] + result["a_2500_internal"]
    )
    assert (
        result["m_2500_attenuated_model"]
        > result["m_2500_dereddened"]
    )
    assert np.isfinite(result["alpha_nu_intrinsic_1450_2500"])
    assert (
        result["alpha_nu_attenuated_1450_2500"]
        < result["alpha_nu_intrinsic_1450_2500"]
    )
    assert result["mw_deredden_applied"] is True
    assert result["joint_posterior_draw_source"] == "resume_bundle_reprocess"
    # No prediction-option flag: no option columns.
    assert "line_extrapolation_anchor" not in result
    assert "line_extrapolation_anchor_sampled" not in result
    assert result["_joint_posterior_valid_count"] == 4
    np.testing.assert_array_equal(result["_joint_posterior_index"][:4], [0, 1, 2, 3])
    np.testing.assert_allclose(
        result["_joint_psf_photometry_draws"][:4],
        prediction["pred_fluxes"],
    )
    assert result["_joint_psf_photometry_provenance"][
        "prediction_source"
    ] == "saved_posterior_bundle_prediction"
    assert verify_new_posterior_bundle(result["fit_result_path"]).is_file()
    assert source.read_bytes() == b"immutable old posterior"

    args.save_jaxsedfit_samples = False
    args.save_fig = False
    catalog_only = joint.run_hybrid_fit(rec, args)
    assert catalog_only["fit_result_path"] == str(source)
    assert catalog_only["resumed_from_path"] == str(source)


@pytest.mark.parametrize("map_case", ["four_starts", "all_nonfinite"])
def test_fresh_fit_writes_same_diagnostic_schema_and_v2_bundle(monkeypatch, tmp_path, map_case):
    rec = _run_record()
    args = _hybrid_args(tmp_path)
    args.fit_method = "optax+nuts"
    args.cache_dir = str(tmp_path / "cache")
    args.progress = False
    args.save_fig = False
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update(
        {
            "ebv_gal": np.full(4, 0.02),
            "ebv_agn": np.full(4, 0.03),
        }
    )
    saved_path = joint.posterior_bundle_path(args.output_dir, rec)
    saved_path.parent.mkdir(parents=True)
    with h5py.File(saved_path, "w") as handle:
        handle.attrs["posterior_bundle_format"] = joint.POSTERIOR_BUNDLE_FORMAT
        handle.create_dataset("samples/log_host_capture_scale_arcsec", data=np.zeros(4))

    class DummyHDUL:
        def close(self):
            pass

    class DummyFitResult:
        samples = {
            "log_agn_amp": np.log(np.array([1.0e38, 1.1e38, 1.2e38, 1.3e38])),
            "pl_slope": np.full(4, -1.8),
        }
        path = saved_path

        def predict(self, *, kind):
            assert kind == "photometry"
            return prediction

    class DummyFitter:
        def __init__(self, config):
            self.config = config
            self.map_calls = []

        def fit_map(self, **kwargs):
            seed = self.config.inference.seed
            self.map_calls.append(seed)
            if map_case == "all_nonfinite":
                raise RuntimeError(joint.MAP_STARTS_ALL_NONFINITE_MESSAGE)
            self.map_result = {
                "median": {"start_seed": np.array(13.)},
                "best_start": 1,
                "starts": [{"seed": seed + 10*i, "loss": loss}
                           for i, loss in enumerate([5., 2., np.nan, 3.])],
            }

        @staticmethod
        def _predictive_return_sites(kind, **kwargs):
            return ["pred_fluxes", "variable_agn_fluxes"]

        def plot_sed(self, **kwargs):
            pytest.fail("Plotting requested with save_fig=False")

        def fit(self, *, progress_bar):
            assert progress_bar is False
            # As jaxsedfit's fit: the MAP, then the sampler started from self.map_result.
            self.fit_map(progress_bar=progress_bar)
            fitters.append(self)
            self.sampler_init_seed = float(self.map_result["median"]["start_seed"])
            return DummyFitResult()

        def predict(self, *, kind, **kwargs):
            assert kind == "plot"
            assert set(joint.M2500_POSTERIOR_SITES) <= set(
                kwargs["required_return_sites"]
            )
            return prediction

    config = SimpleNamespace(
        likelihood=SimpleNamespace(
            reference_spectrum_floor=0.08,
            reference_photometry_floor=0.10,
            reference_agn_floor=0.15,
        ),
        galaxy=SimpleNamespace(cosmology_h0=70.0, cosmology_om0=0.3,
                               stellar_escaping_uv_specific_rate_scale_gyr_inv=.30,
                               stellar_to_nuclear_disk_uv_ratio_scale=.25),
        inference=SimpleNamespace(seed=3, plot_init=False),
        output=SimpleNamespace(plot_init=False),
    )
    fitters = []
    used_phot = pd.DataFrame({"filter_name": filter_names})
    monkeypatch.setattr(
        joint.legacy, "load_spec_from_cache", lambda *args, **kwargs: DummyHDUL()
    )
    monkeypatch.setattr(
        joint.legacy,
        "get_spectrum_arrays",
        lambda hdul: (
            np.array([4000.0]),
            np.array([1.0]),
            np.array([0.1]),
            2000.0,
        ),
    )
    monkeypatch.setattr(
        joint, "sdss_spectrum_aperture_diameter_arcsec", lambda hdul: 2.0
    )
    monkeypatch.setattr(
        joint, "build_joint_config", lambda *args, **kwargs: (config, used_phot)
    )
    monkeypatch.setitem(sys.modules, "jaxsedfit", SimpleNamespace(JAXSEDFit=DummyFitter))

    result = joint.run_one_fit(
        rec,
        args,
        execution_mode="fresh_missing_bundle",
        resumed_from_path=tmp_path / "old" / "missing.h5",
    )

    if map_case == "all_nonfinite":
        assert not fitters
        assert result["fit_ok"] is False
        assert result["map_all_starts_nonfinite"] is True
        assert result["error_message"] == joint.MAP_STARTS_ALL_NONFINITE_MESSAGE
        return
    _assert_spectral_fraction_summary(result)
    (fitter,) = fitters
    assert fitter.map_calls == [3]
    assert fitter.sampler_init_seed == 13.
    assert result["map_best_start"] == 1 and result["map_best_seed"] == 13
    assert result["map_loss_start0"] == 5.0 and result["map_loss_start1"] == 2.0
    assert np.isnan(result["map_loss_start2"]) and result["map_loss_start3"] == 3.
    assert result["map_all_starts_nonfinite"] is False
    assert result["fit_ok"] is True
    assert result["execution_mode"] == "fresh_missing_bundle"
    assert result["stellar_escaping_uv_specific_rate_scale_gyr_inv"] == .30
    assert joint.read_hdf5_provenance(result["fit_result_path"])["stellar_escaping_uv_specific_rate_scale_gyr_inv"] == .30
    assert result["stellar_to_nuclear_disk_uv_ratio_scale"] == .25
    assert joint.read_hdf5_provenance(result["fit_result_path"])["stellar_to_nuclear_disk_uv_ratio_scale"] == .25
    assert result["joint_reduced_chi2"] == pytest.approx(9.0)
    assert result["f_AGN_psf_i"] == pytest.approx(0.7)
    assert result["f_broad_civ_psf_i"] == pytest.approx(0.02)
    assert result["f_broad_other_broad_psf_i"] == pytest.approx(0.02)
    assert result["f_host_2500_psf"] == pytest.approx(0.35)
    assert result["fracAGN_5100_fit"] == pytest.approx(0.7)
    assert result["fracAGN_5100_fit_err"] == pytest.approx(0.068)
    assert result["formed_stellar_mass"] == pytest.approx(1.1e10)
    assert result["a_2500_galaxy"] > 0.0
    assert result["a_2500_internal"] > 0.0
    assert result["a_2500_total"] == pytest.approx(
        result["a_2500_galaxy"] + result["a_2500_internal"]
    )
    assert (
        result["m_2500_attenuated_model"]
        > result["m_2500_dereddened"]
    )
    assert np.isfinite(result["alpha_nu_intrinsic_1450_2500"])
    assert (
        result["alpha_nu_attenuated_1450_2500"]
        < result["alpha_nu_intrinsic_1450_2500"]
    )
    assert result["mw_deredden_applied"] is True
    assert result["joint_posterior_draw_source"] == "fresh_fit"
    assert result["_joint_posterior_valid_count"] == 4
    np.testing.assert_array_equal(result["_joint_posterior_index"][:4], [0, 1, 2, 3])
    np.testing.assert_allclose(
        result["_joint_psf_photometry_draws"][:4],
        prediction["pred_fluxes"],
    )
    assert result["_joint_psf_photometry_provenance"][
        "prediction_source"
    ] == "fresh_fit_prediction"
    assert result["fit_result_path"] == str(saved_path)


def test_final_sed_draws_residuals_without_initialization_plots(tmp_path):
    class Fitter:
        def plot_sed(self, *, output_path, show, plot_residual=True, rest_frame=False):
            assert rest_frame is True
            assert show is False
            assert plot_residual is True
            return "final figure"

        def fit(self, *, progress_bar):
            return self.plot_sed(output_path=tmp_path / "sed.pdf", show=False)

    fitter = Fitter()
    args = SimpleNamespace(plot_init=False, progress=False)
    assert joint.fit_with_saved_initialization_plots(fitter, {}, args) == "final figure"
    assert fitter.plot_sed.__func__ is Fitter.plot_sed


def _valid_safe_worker_row(rec, args):
    row = joint._base_result(rec, args, execution_mode='resumed' if args.resume else 'fresh')
    derived = joint.estimate_joint_hubble_posterior_draws(
        {'log_agn_amp': np.log(np.array([1.e38, 1.1e38])),
         'pl_slope': np.array([-1.8, -1.7]),
         'ebv_gal': np.array([.02, .03]), 'ebv_agn': np.array([.03, .04])},
        redshift=1.0)
    prediction = {'component_host_fraction': np.array([[.25], [.20]])}
    row.update(joint.summarize_joint_hubble_posterior_draws(derived))
    row.update(joint.summarize_host_2500_psf(prediction))
    (row['_joint_posterior_draws'], row['_joint_posterior_valid_count'],
     row['_joint_posterior_index'], row['_joint_posterior_source_draw_count']) = (
        joint.extract_compact_joint_posterior_draws(prediction, derived,
                                                   object_id=rec['object_id'], seed=3))
    row['_joint_psf_photometry_draws'] = np.full((64, 5), np.nan, dtype=np.float32)
    row['_joint_psf_photometry_draws'][:2] = 1.0
    row['_joint_psf_photometry_provenance'] = {
        'prediction_source': 'synthetic_test', 'jaxsedfit_git_commit': 'a' * 40,
    }
    row['fit_ok'] = True
    return row


def _safe_worker_scenario(payload):
    """Spawn-compatible fixture exercising the real protected worker."""
    from unittest.mock import patch
    rec, args, failure = payload

    def process(record, received_args, *extra):
        if record['object_id'] == 'bad':
            if failure == 'interrupt':
                raise KeyboardInterrupt()
            if failure == 'model':
                raise joint.IncompatibleBalmerContinuumResumeError('saved BC mismatch')
            if failure in ('prediction', 'plot'):
                partial = joint.posterior_bundle_path(received_args.output_dir, record)
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.write_bytes(b'partial')
                raise RuntimeError(f'{failure} failed')
        row = _valid_safe_worker_row(record, received_args)
        row['f_bc_3000'] = .2
        row['f_fe_uv_3000'] = .3
        if record['object_id'] == 'bad' and failure == 'derived':
            row['m_2500_dereddened'] = np.nan
        return row

    with patch.object(joint, '_run_resumed_fit', process), patch.object(
        joint, 'run_one_fit', side_effect=AssertionError('Fresh inference called') if args.resume else process
    ) as fresh:
        row = joint.run_object_safely(rec, args)
        if args.resume:
            fresh.assert_not_called()
        return row


@pytest.mark.parametrize('nproc', [1, 2])
@pytest.mark.parametrize('failure', ['missing', 'model', 'prediction', 'plot', 'derived'])
def test_safe_resume_batch_continues(tmp_path, nproc, failure):
    args = _hybrid_args(tmp_path)
    args.resume_only = True
    records = [dict(_run_record(), object_id=key, sdss_name=key) for key in ('first', 'bad', 'last')]
    for rec in records:
        if rec['object_id'] == 'bad' and failure == 'missing':
            continue
        path = joint.posterior_bundle_path(args.resume, rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, 'w') as handle:
            handle.attrs[joint.HOST_CAPTURE_BUNDLE_ATTR] = joint.HOST_CAPTURE_BUNDLE_MARKER
            handle.attrs[joint.HOST_CAPTURE_PSF_FWHM_ATTR] = joint.SDSS_TYPICAL_PSF_FWHM_ARCSEC
            handle.attrs[joint.HOST_CAPTURE_QVC_FWHM_ATTR] = [joint.SDSS_STATIC_PSF_FWHM_ARCSEC[b] for b in 'ugriz']
            handle.create_dataset('samples/log_host_capture_scale_arcsec', data=np.ones(2))
    payloads = [(rec, args, failure) for rec in records]
    if nproc == 1:
        rows = list(map(_safe_worker_scenario, payloads))
    else:
        with joint.mp.get_context('spawn').Pool(nproc) as pool:
            rows = list(pool.imap(_safe_worker_scenario, payloads))
    assert [r['fit_ok'] for r in rows] == [True, False, True]
    assert rows[1]['object_id'] == 'bad'
    assert rows[1]['resumed_from_path'] == str(joint.posterior_bundle_path(args.resume, records[1]))
    assert rows[1]['error_message']
    assert np.isnan(rows[1]['f_bc_3000'])
    assert rows[1]['_joint_posterior_valid_count'] == 0
    assert rows[1]['fit_result_path'] == ''
    assert not joint.posterior_bundle_path(args.output_dir, records[1]).exists()
    assert rows[0]['f_bc_3000'] == .2
    assert rows[2]['f_fe_uv_3000'] == .3
    assert joint.posterior_bundle_path(args.resume, records[0]).is_file()
    out = tmp_path / 'batch.h5'
    joint.write_joint_fit_results_hdf5(out, rows)
    with h5py.File(out) as handle:
        assert handle['catalog/fit_ok'][:].tolist() == [True, False, True]


@pytest.mark.parametrize('nproc', [1, 2])
@pytest.mark.parametrize('failure', ['prediction', 'plot', 'derived'])
def test_safe_fresh_batch_continues(tmp_path, failure, nproc):
    args = _hybrid_args(tmp_path)
    args.resume = None
    payloads = [(dict(_run_record(), object_id=key, sdss_name=key), args, failure)
                for key in ('first', 'bad', 'last')]
    if nproc == 1:
        rows = list(map(_safe_worker_scenario, payloads))
    else:
        with joint.mp.get_context('spawn').Pool(nproc) as pool:
            rows = list(pool.imap(_safe_worker_scenario, payloads))
    assert [r['fit_ok'] for r in rows] == [True, False, True]


def test_safe_worker_does_not_swallow_interrupt(tmp_path):
    args = _hybrid_args(tmp_path)
    args.resume = None
    with pytest.raises(KeyboardInterrupt):
        _safe_worker_scenario((dict(_run_record(), object_id='bad'), args, 'interrupt'))


@pytest.mark.parametrize('success', [False, True])
def test_run_fit_writes_failures_and_reports_status(monkeypatch, tmp_path, success):
    args = _hybrid_args(tmp_path)
    args.resume_only = True
    args.nproc = 1
    args.catalog_progress = False
    args.fpath_out = str(tmp_path / 'batch.h5')
    args.fpath_in = args.sed_photometry_path = args.dr16q_fits = None
    records = [dict(_run_record(), object_id='bad')]
    if success:
        records.append(dict(_run_record(), object_id='good'))
    def worker(rec, args):
        row = joint._base_result(rec, args, execution_mode='resume_failed')
        if rec['object_id'] == 'good':
            row = _valid_safe_worker_row(rec, args)
        return row
    monkeypatch.setattr(joint, 'build_records', lambda args: records)
    monkeypatch.setattr(joint, 'run_object_safely', worker)
    monkeypatch.setattr(joint, 'build_run_record', lambda *a, **k: {})
    if success:
        joint.run_fit(args)
    else:
        with pytest.raises(SystemExit, match='failure catalog was written'):
            joint.run_fit(args)
    with h5py.File(args.fpath_out) as handle:
        assert len(handle['catalog/object_id']) == len(records)


def test_run_fit_output_write_errors_remain_fatal(monkeypatch, tmp_path):
    args = _hybrid_args(tmp_path)
    args.nproc = 1
    args.catalog_progress = False
    args.fpath_out = str(tmp_path / 'batch.h5')
    args.fpath_in = args.sed_photometry_path = args.dr16q_fits = None
    monkeypatch.setattr(joint, 'build_records', lambda args: [_run_record()])
    monkeypatch.setattr(joint, 'run_object_safely', _valid_safe_worker_row)
    monkeypatch.setattr(joint, 'build_run_record', lambda *a, **k: {})
    def fail_write(*a, **k):
        raise OSError('disk full')
    monkeypatch.setattr(joint, 'write_joint_fit_results_hdf5', fail_write)
    with pytest.raises(OSError, match='disk full'):
        joint.run_fit(args)


def _common_fit_argv(tmp_path):
    return [
        "--mode", "fit",
        str(tmp_path / "out.h5"),
        "--sed-photometry-path", str(tmp_path / "phot.csv"),
        "--filter_object_id", "1",
    ]


def test_parse_args_prediction_options_default_none_and_choices(tmp_path, capsys):
    common = _common_fit_argv(tmp_path)
    args = joint.parse_args(common)
    assert args.line_extrapolation_anchor is None
    assert args.line_extrapolation_ew_scope is None
    assert joint.requested_agn_options(args) == {}
    args = joint.parse_args(
        [*common, "--line-extrapolation-anchor", "continuum_ew", "--line-extrapolation-ew-scope", "all"]
    )
    assert joint.requested_agn_options(args) == {
        "line_extrapolation_anchor": "continuum_ew",
        "line_extrapolation_ew_scope": "all",
    }
    with pytest.raises(SystemExit):
        joint.parse_args([*common, "--line-extrapolation-anchor", "qsogen"])
    assert "invalid choice" in capsys.readouterr().err


def _anchor_config_args(tmp_path, **options):
    args = SimpleNamespace(
        no_deredden=False,
        wave_min=1250.0,
        wave_max=8000.0,
        dsps_ssp_fn="unused-in-config-construction.h5",
        sed_n_wave=512,
        fit_lines=True,
        fit_fe=True,
        fit_bc=True,
        fit_bal=False,
        line_flux_scale_mjy=0.1,
        photometry_systematics=0.08,
        spectrum_student_t_df=5.0,
        spectrum_scale_prior_sigma_dex=0.1,
        fit_method="optax",
        optax_steps=10,
        optax_lr=5.0e-3,
        seed=3,
        nuts_warmup=10,
        nuts_samples=10,
        nuts_chains=1,
        nuts_target_accept=0.9,
        dense_mass="blocks",
        output_dir=tmp_path / "results",
        fig_dir=tmp_path / "figures",
        save_fig=False,
        save_jaxsedfit_samples=False,
    )
    for key, value in options.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {"line_extrapolation_anchor": "fitted_lines", "line_extrapolation_ew_scope": "all"}),
        (
            {"line_extrapolation_anchor": "continuum_ew", "line_extrapolation_ew_scope": "all"},
            {"line_extrapolation_anchor": "continuum_ew", "line_extrapolation_ew_scope": "all"},
        ),
    ],
)
def test_build_joint_config_sets_prediction_options(tmp_path, options, expected):
    jaxsedfit = pytest.importorskip("jaxsedfit")
    if not hasattr(jaxsedfit.AGNConfig(), "line_extrapolation_ew_scope"):
        pytest.skip("installed jaxsedfit predates the prediction options")
    record = {
        **_record_with_ugriz(),
        "sdss_name": "000000.00+000000.0",
        "z": 2.0,
        "ra": 0.0,
        "dec": 0.0,
        "mjd": 55000.0,
    }
    config, _ = joint.build_joint_config(
        record,
        pd.DataFrame(),
        lam=np.array([4000.0, 6000.0, 9000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=_anchor_config_args(tmp_path, **options),
        aperture_diameter_arcsec=2.0,
    )
    expected = {
        **expected,
        "narrow_line_extrapolation": "template",
    }
    assert joint.config_agn_options(config) == expected
    restored = jaxsedfit.config.fit_config_from_mapping(config.to_dict())
    assert joint.config_agn_options(restored) == expected


def _stub_jaxsedfit_load(monkeypatch, stored_agn, *, supports_transform=True, factory=None):
    """Install a fake jaxsedfit whose load applies ``config_transform`` like the real one."""
    built = {}

    def make():
        if factory is not None:
            return factory()
        return SimpleNamespace(config=SimpleNamespace(agn=SimpleNamespace(**stored_agn)))

    if supports_transform:
        def load(path, *, config_transform=None):
            fitter = make()
            if config_transform is not None:
                fitter.config = config_transform(fitter.config)
            built["options"] = joint.config_agn_options(fitter.config)
            return fitter
    else:
        def load(path):
            return make()

    monkeypatch.setitem(sys.modules, "jaxsedfit", SimpleNamespace(JAXSEDFit=SimpleNamespace(load=load)))
    return built


@pytest.mark.parametrize(
    ("stored", "requested", "expected_anchor", "expected_sampled"),
    [
        ({}, None, "fitted_lines", "fitted_lines"),
        ({"line_extrapolation_anchor": "fitted_lines"}, "continuum_ew", "continuum_ew", "fitted_lines"),
        # An absent flag keeps the bundle's anchor instead of forcing the default.
        ({"line_extrapolation_anchor": "continuum_ew"}, None, "continuum_ew", "continuum_ew"),
        ({"line_extrapolation_anchor": "continuum_ew"}, "fitted_lines", "fitted_lines", "continuum_ew"),
    ],
)
def test_load_resume_fitter_applies_only_explicit_options(
    monkeypatch, tmp_path, stored, requested, expected_anchor, expected_sampled
):
    _stub_jaxsedfit_load(monkeypatch, stored)
    fitter, sampled = joint.load_resume_fitter(
        tmp_path / "missing.h5", SimpleNamespace(line_extrapolation_anchor=requested)
    )
    assert joint.config_agn_options(fitter.config)["line_extrapolation_anchor"] == expected_anchor
    assert sampled["line_extrapolation_anchor"] == expected_sampled


def test_load_resume_fitter_rejects_options_unsupported_by_installed_jaxsedfit(monkeypatch, tmp_path):
    args = SimpleNamespace(line_extrapolation_anchor="continuum_ew")
    _stub_jaxsedfit_load(monkeypatch, {})
    with pytest.raises(RuntimeError, match="does not support"):
        joint.load_resume_fitter(tmp_path / "bundle.h5", args)
    _stub_jaxsedfit_load(monkeypatch, {"line_extrapolation_anchor": "fitted_lines"}, supports_transform=False)
    with pytest.raises(RuntimeError, match="config_transform"):
        joint.load_resume_fitter(tmp_path / "bundle.h5", args)
    fitter, sampled = joint.load_resume_fitter(tmp_path / "bundle.h5", SimpleNamespace())
    assert sampled["line_extrapolation_anchor"] == "fitted_lines"


def test_complete_resumed_fit_rejects_fitter_with_other_anchor(tmp_path):
    args = _hybrid_args(tmp_path)
    args.line_extrapolation_anchor = "continuum_ew"
    fitter = SimpleNamespace(
        config=SimpleNamespace(agn=SimpleNamespace(line_extrapolation_anchor="fitted_lines"))
    )
    with pytest.raises(ValueError, match="line_extrapolation_anchor"):
        joint._complete_resumed_fit(_run_record(), args, tmp_path / "bundle.h5", fitter)


def test_resume_twice_keeps_the_sampled_with_anchor(monkeypatch, tmp_path):
    rec = _run_record()
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update({"ebv_gal": np.full(4, 0.02), "ebv_agn": np.full(4, 0.03)})
    DummyFitter = _dummy_resume_fitter_cls(
        rec, prediction, filter_names, agn={"line_extrapolation_anchor": "fitted_lines"}
    )
    _stub_jaxsedfit_load(monkeypatch, {}, factory=DummyFitter)
    monkeypatch.setattr(joint, "save_spectrum_figure", lambda fitter, record, fig_dir: Path(fig_dir) / "spectrum.pdf")

    first = _hybrid_args(tmp_path)
    first.line_extrapolation_anchor = "continuum_ew"
    first.save_fig = False
    source = joint.posterior_bundle_path(first.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original bundle sampled with fitted_lines")
    row = joint.run_hybrid_fit(rec, first)
    assert row["line_extrapolation_anchor"] == "continuum_ew"
    assert row["line_extrapolation_anchor_sampled"] == "fitted_lines"
    resaved = Path(row["fit_result_path"])
    with h5py.File(resaved, "r") as handle:
        recorded = json.loads(handle.attrs[joint.SAMPLED_AGN_OPTIONS_ATTR])
    assert recorded["line_extrapolation_anchor"] == "fitted_lines"

    # The re-saved bundle's config now says continuum_ew (the stub mimics it);
    # a second resume must still report the original sampled-with anchor.
    DummyFitter.config.agn.line_extrapolation_anchor = "continuum_ew"
    second = _hybrid_args(tmp_path)
    second.resume = str(resaved.parent)
    second.output_dir = str(tmp_path / "third")
    second.line_extrapolation_anchor = "continuum_ew"
    second.save_fig = False
    second.save_jaxsedfit_samples = False
    again = joint.run_hybrid_fit(rec, second)
    assert again["fit_ok"] is True
    assert again["line_extrapolation_anchor"] == "continuum_ew"
    assert again["line_extrapolation_anchor_sampled"] == "fitted_lines"

    # A no-flag resume of the re-predicted bundle still records provenance.
    third = _hybrid_args(tmp_path)
    third.resume = str(resaved.parent)
    third.output_dir = str(tmp_path / "fourth")
    third.save_fig = False
    third.save_jaxsedfit_samples = False
    plain = joint.run_hybrid_fit(rec, third)
    assert plain["fit_ok"] is True
    assert plain["line_extrapolation_anchor"] == "continuum_ew"
    assert plain["line_extrapolation_anchor_sampled"] == "fitted_lines"


def test_base_result_records_options_only_when_requested(tmp_path):
    args = _hybrid_args(tmp_path)
    args.line_extrapolation_anchor = "continuum_ew"
    row = joint._base_result(_run_record(), args, execution_mode="resumed")
    assert row["line_extrapolation_anchor"] == "continuum_ew"
    assert row["line_extrapolation_anchor_sampled"] == "continuum_ew"
    assert "line_extrapolation_ew_scope" not in row
    plain = joint._base_result(_run_record(), _hybrid_args(tmp_path), execution_mode="fresh")
    assert not any(key.startswith("line_extrapolation") for key in plain)

    row["line_extrapolation_anchor_sampled"] = "fitted_lines"
    path = tmp_path / "catalog.h5"
    write_joint_fit_results_hdf5(path, [row])
    frame = read_spectra_catalog_hdf5(path).frame
    assert list(frame["line_extrapolation_anchor"]) == ["continuum_ew"]
    assert list(frame["line_extrapolation_anchor_sampled"]) == ["fitted_lines"]


def test_narrow_line_extrapolation_option(monkeypatch, tmp_path):
    common = _common_fit_argv(tmp_path)
    assert joint.parse_args(common).narrow_line_extrapolation is None
    args = joint.parse_args([*common, "--narrow-line-extrapolation", "optical_only"])
    assert joint.requested_agn_options(args) == {"narrow_line_extrapolation": "optical_only"}
    _stub_jaxsedfit_load(monkeypatch, {"narrow_line_extrapolation": "template"})
    fitter, sampled = joint.load_resume_fitter(tmp_path / "bundle.h5", args)
    assert fitter.config.agn.narrow_line_extrapolation == "optical_only"
    assert sampled["narrow_line_extrapolation"] == "template"




def test_removed_jaxsedfit_switches_are_not_cli_options(tmp_path, capsys):
    common = _common_fit_argv(tmp_path)
    for flag in ("--consistent-line-coverage", "--subtract-captured-native-narrow-lines"):
        with pytest.raises(SystemExit):
            joint.parse_args([*common, flag])
    assert "consistent_line_coverage" not in joint.AGN_PREDICTION_OPTIONS


def test_recorded_options_with_removed_names_are_ignored(monkeypatch, tmp_path):
    path = tmp_path / "bundle.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs[joint.SAMPLED_AGN_OPTIONS_ATTR] = json.dumps(
            {"line_extrapolation_anchor": "fitted_lines", "consistent_line_coverage": False}
        )
    _stub_jaxsedfit_load(monkeypatch, {"line_extrapolation_anchor": "continuum_ew"})
    fitter, sampled = joint.load_resume_fitter(path, SimpleNamespace())
    assert sampled["line_extrapolation_anchor"] == "fitted_lines"
    assert "consistent_line_coverage" not in sampled
    assert "consistent_line_coverage" not in fitter._qvc_recorded_agn_options


def test_cli_prediction_options_build_a_real_jaxsedfit_config(tmp_path):
    """Every CLI prediction option must build a real AGNConfig of the installed jaxsedfit.

    An option is skipped only when the installed jaxsedfit predates the whole
    jaxsedfit change that introduced it (none of that change's fields exist);
    a partially present change, a renamed field or a removed one fails.
    """
    jaxsedfit = pytest.importorskip("jaxsedfit")
    import dataclasses

    args = joint.parse_args(
        [
            *_common_fit_argv(tmp_path),
            "--line-extrapolation-anchor", "continuum_ew",
            "--line-extrapolation-ew-scope", "blueward",
            "--narrow-line-extrapolation", "optical_only",
        ]
    )
    requested = joint.requested_agn_options(args)
    assert set(requested) == set(joint.AGN_PREDICTION_OPTIONS) == set(joint.AGN_PREDICTION_OPTION_SOURCES)
    fields = {field.name for field in dataclasses.fields(jaxsedfit.AGNConfig)}
    by_source = {}
    for name, source in joint.AGN_PREDICTION_OPTION_SOURCES.items():
        by_source.setdefault(source, []).append(name)
    supported = {}
    for source, names in by_source.items():
        present = [name for name in names if name in fields]
        assert not present or len(present) == len(names), f"{source}: only {present} of {names} exist"
        if present:
            supported.update({name: requested[name] for name in names})
    if not supported:
        pytest.skip("installed jaxsedfit predates every prediction option")
    agn = jaxsedfit.AGNConfig(**supported)
    for name, value in supported.items():
        assert getattr(agn, name) == value
    record = {
        **_record_with_ugriz(),
        "sdss_name": "000000.00+000000.0",
        "z": 2.0,
        "ra": 0.0,
        "dec": 0.0,
        "mjd": 55000.0,
    }
    config, _ = joint.build_joint_config(
        record,
        pd.DataFrame(),
        lam=np.array([4000.0, 6000.0, 9000.0]),
        flux=np.array([1.0, 1.1, 1.2]),
        err=np.array([0.1, 0.1, 0.1]),
        resolving_power=2000.0,
        args=_anchor_config_args(tmp_path, **supported),
        aperture_diameter_arcsec=2.0,
    )
    options = joint.config_agn_options(config)
    for name, value in supported.items():
        assert options[name] == value


def test_unsupported_option_fails_once_at_start_up(monkeypatch, tmp_path):
    from dataclasses import dataclass

    @dataclass
    class OldAGNConfig:
        fit_agn: bool = True

    monkeypatch.setitem(sys.modules, "jaxsedfit", SimpleNamespace(AGNConfig=OldAGNConfig))
    args = joint.parse_args([*_common_fit_argv(tmp_path), "--line-extrapolation-anchor", "continuum_ew"])
    monkeypatch.setattr(joint, "build_records", lambda args: pytest.fail("must fail before building records"))
    with pytest.raises(SystemExit, match="--line-extrapolation-anchor needs jaxsedfit PR #163"):
        joint.run_fit(args)
    # Without options nothing is required.
    joint.require_supported_agn_options(joint.parse_args(_common_fit_argv(tmp_path)))

def test_reference_chi2_schema_and_provenance():
    empty = joint.empty_joint_chi2_summary()
    for name in joint.JOINT_CHI2_SITES + joint.REFERENCE_CHI2_SITES:
        assert np.isnan(empty[name]) and np.isnan(empty[f"{name}_err"])
    for field in joint.REFERENCE_CHI2_FLOOR_FIELDS:
        assert np.isnan(empty[field])
    config = SimpleNamespace(
        likelihood=SimpleNamespace(
            reference_spectrum_floor=0.08,
            reference_photometry_floor=0.1,
            reference_agn_floor=0.15,
        )
    )
    assert joint.reference_chi2_provenance(config) == {
        "reference_spectrum_floor": 0.08,
        "reference_photometry_floor": 0.1,
        "reference_agn_floor": 0.15,
    }


def test_summarize_joint_chi2_requires_reference_sites(monkeypatch):
    # The guard of --no-allow-missing-reference-chi2.
    monkeypatch.setattr(joint, "_ALLOW_MISSING_REFERENCE_CHI2", False)
    prediction = {name: np.ones(3) for name in joint.JOINT_CHI2_SITES}
    with pytest.raises(ValueError, match="reference"):
        summarize_joint_chi2(prediction)
    prediction.update({name: np.array([1.0, 2.0, 3.0]) for name in joint.REFERENCE_CHI2_SITES})
    summary = summarize_joint_chi2(prediction)
    # Posterior-predictive median over draws, as for the fitted-noise sites.
    assert summary["spectroscopy_reduced_chi2_ref"] == pytest.approx(2.0)
    assert summary["spectroscopy_reduced_chi2"] == pytest.approx(1.0)


def test_require_reference_chi2_support_fails_early_on_old_jaxsedfit(monkeypatch):
    import dataclasses

    # The guard of --no-allow-missing-reference-chi2.
    monkeypatch.setattr(joint, "_ALLOW_MISSING_REFERENCE_CHI2", False)

    @dataclasses.dataclass
    class OldLikelihoodConfig:
        systematics_width: float = 0.1

    monkeypatch.setitem(sys.modules, "jaxsedfit", SimpleNamespace(LikelihoodConfig=OldLikelihoodConfig))
    with pytest.raises(SystemExit, match="reference chi-square"):
        joint.require_reference_chi2_support()

    @dataclasses.dataclass
    class NewLikelihoodConfig:
        reference_spectrum_floor: float = 0.08
        reference_photometry_floor: float = 0.1
        reference_agn_floor: float = 0.15

    monkeypatch.setitem(sys.modules, "jaxsedfit", SimpleNamespace(LikelihoodConfig=NewLikelihoodConfig))
    joint.require_reference_chi2_support()


def test_apply_reference_spectrum_floor_updates_shared_config():
    config = SimpleNamespace(likelihood=SimpleNamespace(reference_spectrum_floor=0.08))
    fitter = SimpleNamespace(config=config, context=SimpleNamespace(fit_config=config), predictive="cached")
    joint.apply_reference_spectrum_floor(fitter, 0.05)
    assert config.likelihood.reference_spectrum_floor == 0.05
    assert fitter.predictive is None
    joint.apply_reference_spectrum_floor(fitter, None)
    assert config.likelihood.reference_spectrum_floor == 0.05
    detached = SimpleNamespace(config=config, context=SimpleNamespace(fit_config=SimpleNamespace()), predictive=None)
    with pytest.raises(RuntimeError, match="does not share"):
        joint.apply_reference_spectrum_floor(detached, 0.05)


def test_reference_spectrum_floor_cli_default(tmp_path):
    common = ["--mode", "fit", str(tmp_path / "out.h5"),
              "--sed-photometry-path", str(tmp_path / "phot.csv"), "--filter_object_id", "1"]
    assert joint.parse_args(common).reference_spectrum_floor == pytest.approx(0.08)
    assert joint.parse_args(
        [*common, "--reference-spectrum-floor", "0.05"]
    ).reference_spectrum_floor == pytest.approx(0.05)


def test_spectrum_snr_median_uses_valid_unmasked_pixels():
    spectroscopy = SimpleNamespace(
        fluxes=[10.0, 20.0, 30.0, 40.0, np.nan],
        errors=[1.0, 2.0, 0.0, 4.0, 1.0],
        mask=[True, True, True, False, True],
    )
    # Valid: pixels 0 and 1 (pixel 2 zero error, 3 masked, 4 non-finite).
    assert joint.spectrum_snr_median(SimpleNamespace(spectroscopy=spectroscopy)) == pytest.approx(10.0)
    assert np.isnan(joint.spectrum_snr_median(SimpleNamespace()))
    assert "spectrum_snr_median" in joint.empty_joint_chi2_summary()


def test_compare_resumed_prediction_flags_changed_values(tmp_path):
    path = tmp_path / "old.csv"
    pd.DataFrame(
        {
            "object_id": [" 7 ", "8"],
            "spectroscopy_reduced_chi2": [1.05, 2.0],
            "m_2500_dereddened": [20.0, np.nan],
        }
    ).to_csv(path, index=False)
    joint._RESUME_COMPARE_CACHE.clear()
    rows = joint._resume_compare_rows(path)
    same = {"spectroscopy_reduced_chi2": 1.05 * (1 + 1e-6), "m_2500_dereddened": 20.0}
    assert joint.compare_resumed_prediction(same, rows, object_id="7") == []
    changed = {"spectroscopy_reduced_chi2": 1.10, "m_2500_dereddened": 20.0}
    problems = joint.compare_resumed_prediction(changed, rows, object_id="7")
    assert len(problems) == 1 and problems[0].startswith("spectroscopy_reduced_chi2")
    assert joint.compare_resumed_prediction({"spectroscopy_reduced_chi2": 2.0}, rows, object_id="8") == []
    assert "not in the comparison catalogue" in joint.compare_resumed_prediction({}, rows, object_id="9")[0]


def test_resumed_fit_fails_when_re_prediction_differs(monkeypatch, tmp_path):
    rec = _run_record()
    args = _hybrid_args(tmp_path)
    args.save_fig = False
    args.save_jaxsedfit_samples = False
    source = joint.posterior_bundle_path(args.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"old posterior")
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update({"ebv_gal": np.full(4, 0.02), "ebv_agn": np.full(4, 0.03)})
    DummyFitter = _dummy_resume_fitter_cls(rec, prediction, filter_names)

    baseline = joint._complete_resumed_fit(rec, args, source, DummyFitter())
    assert baseline["reference_chi2_source"] == "re-prediction"
    assert baseline["reference_chi2_jaxsedfit_commit"]
    catalog = tmp_path / "old_catalog.csv"
    row = {"object_id": rec["object_id"], **{c: baseline[c] for c in joint.RESUME_COMPARE_COLUMNS}}
    pd.DataFrame([row]).to_csv(catalog, index=False)
    joint._RESUME_COMPARE_CACHE.clear()
    args.resume_compare_catalog = str(catalog)
    matched = joint._complete_resumed_fit(rec, args, source, DummyFitter())
    assert matched["resume_prediction_mismatch"] == ""
    assert matched["resume_compare_catalog"] == str(catalog)

    row["spectroscopy_reduced_chi2"] = baseline["spectroscopy_reduced_chi2"] * 1.5
    pd.DataFrame([row]).to_csv(catalog, index=False)
    joint._RESUME_COMPARE_CACHE.clear()
    with pytest.raises(ValueError, match="differ from"):
        joint._complete_resumed_fit(rec, args, source, DummyFitter())
    joint._RESUME_COMPARE_CACHE.clear()
    args.allow_resume_prediction_mismatch = True
    recorded = joint._complete_resumed_fit(rec, args, source, DummyFitter())
    assert recorded["resume_prediction_mismatch"].startswith("spectroscopy_reduced_chi2")
    joint._RESUME_COMPARE_CACHE.clear()


def test_resume_compare_catalog_requires_resume(tmp_path):
    common = ["--mode", "fit", str(tmp_path / "out.h5"),
              "--sed-photometry-path", str(tmp_path / "phot.csv"), "--filter_object_id", "1"]
    with pytest.raises(SystemExit):
        joint.parse_args([*common, "--resume-compare-catalog", "x.h5"])


# ---------------------------------------------------------------------------
# --drop-sub-lyman-photometry: rest-frame exclusion of sub-Lyman-limit bands


def _sub_lyman_config_args(tmp_path, **overrides):
    args = SimpleNamespace(
        no_deredden=False,
        wave_min=1250.0,
        wave_max=8000.0,
        dsps_ssp_fn="unused-in-config-construction.h5",
        sed_n_wave=512,
        fit_lines=True,
        fit_fe=False,
        fit_bc=True,
        fit_bal=False,
        line_flux_scale_mjy=0.2,
        photometry_systematics=0.08,
        spectrum_student_t_df=7.0,
        spectrum_scale_prior_sigma_dex=0.12,
        fit_method="optax",
        optax_steps=10,
        optax_lr=5.0e-3,
        plot_init=False,
        seed=3,
        nuts_warmup=10,
        nuts_samples=10,
        nuts_chains=1,
        nuts_target_accept=0.9,
        dense_mass="blocks",
        output_dir=tmp_path / "results",
        fig_dir=tmp_path / "figures",
        save_fig=False,
        save_jaxsedfit_samples=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _sub_lyman_config(tmp_path, redshift, **overrides):
    record = {
        **_record_with_ugriz(),
        "sdss_name": "000000.00+000000.0",
        "z": redshift,
        "ra": 0.0,
        "dec": 0.0,
        "mjd": 55000.0,
    }
    galex = pd.DataFrame(
        [
            {
                "source_id": record["object_id"],
                "filter_name": name,
                "flux_mjy": 0.01,
                "flux_err_mjy": 0.002,
                "psf_fwhm_arcsec": 5.0,
                "photometry_method": "psf",
                "is_upper_limit": False,
            }
            for name in ("FUV_galex", "NUV_galex")
        ]
    )
    lam = np.linspace(3800.0, 9200.0, 50)
    config, used_phot = joint.build_joint_config(
        record,
        galex,
        lam=lam,
        flux=np.ones_like(lam),
        err=np.full_like(lam, 0.1),
        resolving_power=2000.0,
        args=_sub_lyman_config_args(tmp_path, **overrides),
        aperture_diameter_arcsec=2.0,
    )
    return config, used_phot


def test_sub_lyman_cli_is_off_by_default_and_validated():
    base = ["--mode", "fit", "out.h5", "--sed-photometry-path", "x.csv", "--filter_object_id", "1"]
    off = joint.parse_args(base)
    assert off.drop_sub_lyman_photometry is False
    assert joint.requested_photometry_exclusion(off) == {}
    on = joint.parse_args(base + ["--drop-sub-lyman-photometry"])
    assert joint.requested_photometry_exclusion(on) == {
        "exclude_photometry_below_rest_wavelength": 912.0,
        "exclude_photometry_max_fraction_below": 0.5,
    }
    custom = joint.parse_args(
        base + ["--drop-sub-lyman-photometry", "--sub-lyman-rest-wavelength", "1216",
                "--sub-lyman-max-fraction", "0.25"]
    )
    assert joint.requested_photometry_exclusion(custom) == {
        "exclude_photometry_below_rest_wavelength": 1216.0,
        "exclude_photometry_max_fraction_below": 0.25,
    }
    for bad in (
        ["--sub-lyman-max-fraction", "0.3"],
        ["--drop-sub-lyman-photometry", "--sub-lyman-max-fraction", "1.0"],
        ["--drop-sub-lyman-photometry", "--sub-lyman-rest-wavelength", "-912"],
    ):
        with pytest.raises(SystemExit):
            joint.parse_args(base + bad)


def test_sub_lyman_config_is_unchanged_when_off(tmp_path):
    pytest.importorskip("jaxsedfit")
    off, _ = _sub_lyman_config(tmp_path, 2.6)
    assert joint.config_photometry_exclusion(off) == {}
    if not hasattr(off.likelihood, joint.PHOTOMETRY_EXCLUSION_WAVELENGTH_FIELD):
        with pytest.raises(SystemExit, match="drop-sub-lyman-photometry"):
            joint.require_photometry_exclusion_support(SimpleNamespace(drop_sub_lyman_photometry=True))
        return
    assert off.likelihood.exclude_photometry_below_rest_wavelength is None
    on, _ = _sub_lyman_config(tmp_path, 2.6, drop_sub_lyman_photometry=True)
    assert on.likelihood.exclude_photometry_below_rest_wavelength == 912.0
    assert on.likelihood.exclude_photometry_max_fraction_below == 0.5
    off_dict, on_dict = off.to_dict(), on.to_dict()
    changed = {key for key in off_dict["likelihood"] if off_dict["likelihood"][key] != on_dict["likelihood"][key]}
    assert changed == {"exclude_photometry_below_rest_wavelength"}
    off_dict.pop("likelihood"), on_dict.pop("likelihood")
    assert json.dumps(off_dict, sort_keys=True, default=str) == json.dumps(on_dict, sort_keys=True, default=str)


@pytest.mark.parametrize(
    ("redshift", "max_fraction", "expected"),
    [
        (0.5, None, []),
        (1.0, None, ["FUV_galex"]),
        (2.0, None, ["FUV_galex", "NUV_galex"]),
        (2.6, None, ["FUV_galex", "NUV_galex"]),
        (2.8, None, ["FUV_galex", "NUV_galex"]),  # u straddles the limit, ~30% below
        (2.8, 0.25, ["FUV_galex", "NUV_galex", "u_sdss"]),
        (3.0, None, ["FUV_galex", "NUV_galex", "u_sdss"]),
    ],
)
def test_sub_lyman_bands_dropped_by_redshift(tmp_path, redshift, max_fraction, expected):
    pytest.importorskip("jaxsedfit")
    preload = pytest.importorskip("jaxsedfit.preload", reason="Optional sub-Lyman branch unavailable")
    if not hasattr(preload, "rest_frame_photometry_exclusion"):
        pytest.skip("installed jaxsedfit lacks sub-Lyman exclusion")
    rest_frame_photometry_exclusion = preload.rest_frame_photometry_exclusion

    overrides = {"drop_sub_lyman_photometry": True}
    if max_fraction is not None:
        overrides["sub_lyman_max_fraction"] = max_fraction
    config, used_phot = _sub_lyman_config(tmp_path, redshift, **overrides)
    names = used_phot["filter_name"].astype(str).tolist()
    assert names == ["FUV_galex", "NUV_galex", "u_sdss", "g_sdss", "r_sdss", "i_sdss", "z_sdss"]
    curves = [
        SimpleNamespace(wave=np.asarray(c.wave), native_transmission=np.asarray(c.transmission))
        for c in config.filters.curves
    ]
    _, excluded = rest_frame_photometry_exclusion(
        curves,
        redshift=config.observation.redshift,
        rest_wavelength=config.likelihood.exclude_photometry_below_rest_wavelength,
        max_fraction_below=config.likelihood.exclude_photometry_max_fraction_below,
    )
    summary = joint.excluded_photometry_summary(SimpleNamespace(photometry_rest_excluded=excluded), names)
    assert summary["photometry_filters_excluded"] == ",".join(expected)
    assert summary["n_photometry_excluded"] == len(expected)


def test_excluded_photometry_summary_without_the_option():
    names = ["NUV_galex", "u_sdss"]
    assert joint.excluded_photometry_summary(None, names) == {
        "photometry_filters_excluded": "",
        "n_photometry_excluded": 0,
    }
    assert joint.excluded_photometry_summary(
        SimpleNamespace(photometry_rest_excluded=np.zeros(0, dtype=bool)), names
    )["n_photometry_excluded"] == 0


def test_base_result_records_the_sub_lyman_setting(tmp_path):
    off = joint._base_result(_run_record(), _hybrid_args(tmp_path), execution_mode="fresh")
    for column in (
        "photometry_exclusion_rest_wavelength",
        "photometry_exclusion_max_fraction",
        "photometry_exclusion_rest_wavelength_sampled",
        "photometry_exclusion_max_fraction_sampled",
    ):
        assert np.isnan(off[column])
    args = _hybrid_args(tmp_path)
    args.drop_sub_lyman_photometry = True
    on = joint._base_result(_run_record(), args, execution_mode="fresh")
    assert on["photometry_exclusion_rest_wavelength"] == 912.0
    assert on["photometry_exclusion_max_fraction"] == 0.5
    # A bare namespace (older callers) is off.
    bare = joint._base_result(_run_record(), SimpleNamespace(), execution_mode="fresh")
    assert np.isnan(bare["photometry_exclusion_rest_wavelength"])


def _sub_lyman_likelihood(cut=None, fraction=0.5):
    return SimpleNamespace(
        use_host_capture_model=True,
        reference_spectrum_floor=0.08,
        reference_photometry_floor=0.10,
        reference_agn_floor=0.15,
        exclude_photometry_below_rest_wavelength=cut,
        exclude_photometry_max_fraction_below=fraction,
    )


def test_load_resume_fitter_applies_the_exclusion_and_keeps_the_sampled_setting(monkeypatch, tmp_path):
    def factory():
        return SimpleNamespace(config=SimpleNamespace(agn=SimpleNamespace(), likelihood=_sub_lyman_likelihood()))

    _stub_jaxsedfit_load(monkeypatch, {}, factory=factory)
    args = SimpleNamespace(drop_sub_lyman_photometry=True, sub_lyman_max_fraction=0.3)
    fitter, sampled = joint.load_resume_fitter(tmp_path / "bundle.h5", args)
    assert fitter.config.likelihood.exclude_photometry_below_rest_wavelength == 912.0
    assert fitter.config.likelihood.exclude_photometry_max_fraction_below == 0.3
    assert sampled[joint.SAMPLED_PHOTOMETRY_EXCLUSION_KEY] == {}
    # Without the flag the bundle's setting is kept and reported as sampled.
    plain, plain_sampled = joint.load_resume_fitter(tmp_path / "bundle.h5", SimpleNamespace())
    assert plain.config.likelihood.exclude_photometry_below_rest_wavelength is None
    assert plain_sampled[joint.SAMPLED_PHOTOMETRY_EXCLUSION_KEY] == {}
    # A jaxsedfit without the option fails clearly.
    _stub_jaxsedfit_load(monkeypatch, {})
    with pytest.raises(RuntimeError, match="does not support LikelihoodConfig"):
        joint.load_resume_fitter(tmp_path / "bundle.h5", args)


def test_resumed_fit_with_the_exclusion_records_bands_and_skips_chi2_comparison(monkeypatch, tmp_path):
    rec = _run_record()
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update({"ebv_gal": np.full(4, 0.02), "ebv_agn": np.full(4, 0.03)})
    DummyFitter = _dummy_resume_fitter_cls(rec, prediction, filter_names)
    DummyFitter.config.likelihood = _sub_lyman_likelihood()
    excluded = np.array([True, False, False, False, False])

    def factory():
        fitter = DummyFitter()
        fitter.context = SimpleNamespace(photometry_rest_excluded=excluded)
        return fitter

    _stub_jaxsedfit_load(monkeypatch, {}, factory=factory)
    monkeypatch.setattr(joint, "save_spectrum_figure", lambda fitter, record, fig_dir: Path(fig_dir) / "s.pdf")
    # The stored catalogue has other chi-squares; only m_2500 would be compared.
    monkeypatch.setattr(
        joint,
        "_resume_compare_rows",
        lambda path: {rec["object_id"]: {"sed_reduced_chi2": 999.0, "joint_reduced_chi2": 999.0}},
    )
    args = _hybrid_args(tmp_path)
    args.save_fig = False
    args.save_jaxsedfit_samples = False
    args.resume_compare_catalog = str(tmp_path / "old.h5")
    args.drop_sub_lyman_photometry = True
    source = joint.posterior_bundle_path(args.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"bundle sampled without the exclusion")
    try:
        row = joint.run_hybrid_fit(rec, args)
        assert row["fit_ok"] is True, row["error_message"]
        assert row["resume_prediction_mismatch"] == ""
        assert row["photometry_exclusion_rest_wavelength"] == 912.0
        assert np.isnan(row["photometry_exclusion_rest_wavelength_sampled"])
        assert row["photometry_filters_excluded"] == "u_sdss"
        assert row["n_photometry_excluded"] == 1
        assert row["n_photometry"] == 5

        # Same setting as the sampled one: the chi-squares are compared and differ.
        DummyFitter.config.likelihood = _sub_lyman_likelihood()
        plain_args = _hybrid_args(tmp_path)
        plain_args.save_fig = False
        plain_args.save_jaxsedfit_samples = False
        plain_args.resume_only = True
        plain_args.output_dir = str(tmp_path / "plain")
        plain_args.resume_compare_catalog = str(tmp_path / "old.h5")
        with pytest.raises(RuntimeError, match="sed_reduced_chi2: stored 999.0"):
            joint.run_hybrid_fit(rec, plain_args)
    finally:
        DummyFitter.config.likelihood = _sub_lyman_likelihood()


def test_resume_with_changed_exclusion_still_compares_the_spectroscopic_chi2(monkeypatch, tmp_path):
    rec = _run_record()
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update({"ebv_gal": np.full(4, 0.02), "ebv_agn": np.full(4, 0.03)})
    DummyFitter = _dummy_resume_fitter_cls(rec, prediction, filter_names)
    DummyFitter.config.likelihood = _sub_lyman_likelihood()
    _stub_jaxsedfit_load(monkeypatch, {}, factory=DummyFitter)
    monkeypatch.setattr(
        joint,
        "_resume_compare_rows",
        lambda path: {rec["object_id"]: {"spectroscopy_reduced_chi2": 999.0, "sed_reduced_chi2": 999.0}},
    )
    args = _hybrid_args(tmp_path)
    args.save_fig = False
    args.save_jaxsedfit_samples = False
    args.resume_only = True
    args.resume_compare_catalog = str(tmp_path / "old.h5")
    args.drop_sub_lyman_photometry = True
    source = joint.posterior_bundle_path(args.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"bundle sampled without the exclusion")
    with pytest.raises(RuntimeError) as error:
        joint.run_hybrid_fit(rec, args)
    message = str(error.value)
    assert "spectroscopy_reduced_chi2: stored 999.0" in message
    # The SED chi-square changes by design and is not compared.
    assert "sed_reduced_chi2" not in message
    assert joint.EXCLUSION_DEPENDENT_COLUMNS == ("sed_reduced_chi2", "joint_reduced_chi2")


def _resume_records(tmp_path, args, settings):
    records = []
    for index, setting in enumerate(settings):
        rec = {**_run_record(), "object_id": str(index), "sdss_name": f"J{index}", "z": 2.0 + 0.1 * index}
        path = joint.posterior_bundle_path(args.resume, rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        if setting != "missing":
            path.write_bytes(b"bundle")
        records.append((rec, setting))
    return records


@pytest.mark.parametrize(
    ("settings", "resume_only", "flag", "refused"),
    [
        ([{}, {}], False, False, False),  # all off, fallback off: fine
        ([{}, {"exclude_photometry_below_rest_wavelength": 912.0}], True, False, True),  # mixed bundles
        ([{"exclude_photometry_below_rest_wavelength": 912.0}] * 2, True, False, False),  # all on, no fallback
        ([{"exclude_photometry_below_rest_wavelength": 912.0}] * 2, False, False, True),  # fallback would be off
        ([{}, {"exclude_photometry_below_rest_wavelength": 912.0}], False, True, False),  # flag: one setting
        ([{}, "missing"], False, False, False),  # missing bundle: fails on its own
    ],
)
def test_resume_refuses_a_mixed_exclusion_catalogue(tmp_path, settings, resume_only, flag, refused):
    args = _hybrid_args(tmp_path)
    args.resume_only = resume_only
    args.drop_sub_lyman_photometry = flag
    pairs = _resume_records(tmp_path, args, settings)
    by_path = {str(joint.posterior_bundle_path(args.resume, rec)): setting for rec, setting in pairs}
    records = [rec for rec, _ in pairs]
    read = lambda path: by_path[str(path)]
    if refused:
        with pytest.raises(SystemExit, match="mixed sub-Lyman photometry exclusion"):
            joint.require_uniform_resume_photometry_exclusion(records, args, read=read)
    else:
        joint.require_uniform_resume_photometry_exclusion(records, args, read=read)
    # Fresh runs are never checked.
    joint.require_uniform_resume_photometry_exclusion(records, SimpleNamespace(resume=None), read=read)


def test_bundle_photometry_exclusion_reads_the_saved_config(monkeypatch, tmp_path):
    configs = {
        "off": {"likelihood": {"exclude_photometry_below_rest_wavelength": None}},
        "on": {"likelihood": {"exclude_photometry_below_rest_wavelength": 912.0, "exclude_photometry_max_fraction_below": 0.3}},
        "old": {"likelihood": {}},
    }
    paths = {}
    for name in configs:
        paths[name] = tmp_path / f"{name}.h5"
        with h5py.File(paths[name], "w") as handle:
            handle.attrs["name"] = name

    def read_node(handle, key):
        assert key == "config"
        return configs[handle.attrs["name"]]

    monkeypatch.setitem(
        sys.modules, "jaxsedfit", SimpleNamespace(JAXSEDFit=SimpleNamespace(_read_hdf5_node=read_node))
    )
    assert joint.bundle_photometry_exclusion(paths["off"]) == {}
    assert joint.bundle_photometry_exclusion(paths["old"]) == {}
    assert joint.bundle_photometry_exclusion(paths["on"]) == {
        "exclude_photometry_below_rest_wavelength": 912.0,
        "exclude_photometry_max_fraction_below": 0.3,
    }


def test_single_screen_catalog():
    def predict(*, required_return_sites, **kwargs):
        assert "ebv_gal_on_disk" in required_return_sites
        return dict(ebv_gal_on_disk=np.zeros(2), ebv_gal=np.full(2, 0.4), ebv_agn=np.full(2, 0.03))

    fitter = SimpleNamespace(config=SimpleNamespace(agn=SimpleNamespace(host_screen_on_agn=False)),
                             predict=predict)
    prediction = joint.predict_catalog_posterior(fitter, kind="plot")
    samples = dict(log_agn_amp=np.full(2, np.log(1e38)), pl_slope=np.full(2, -2.3),
                   pl_bend_loc=np.full(2, 1000.), pl_bend_width=np.full(2, 1.25),
                   uv_slope=np.full(2, -1.5), pl_cutoff=np.full(2, 1e5))
    draws = joint.posterior_samples_for_m2500(samples, prediction)
    result = estimate_m2500_dereddened(draws, redshift=1.)
    np.testing.assert_equal(draws["ebv_gal"], np.full(2, 0.4))
    np.testing.assert_equal(result["a_2500_galaxy_draws"], np.zeros(2))
    assert np.all(result["a_2500_internal_draws"] > 0)
    np.testing.assert_allclose(result["m_2500_attenuated_model_draws"] - result["m_2500_dereddened_draws"],
                               result["a_2500_internal_draws"])
