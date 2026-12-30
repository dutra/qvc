"""Read-only preflight for the separate spectral, light-curve and Hubble environments."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    spectra = stages.add_parser("spectra")
    spectra.add_argument("--config-variant", help="External JSON variant passed to the joint fitter")
    spectra.add_argument("--full-response", action="store_true", help="Verify Full Response variant settings")
    spectra.add_argument("--expect-target-accept", type=float)
    light = stages.add_parser("light_curve")
    light.add_argument("--expect-eta-loc", type=float, default=-0.48)
    light.add_argument("--expect-eta-scale", type=float, default=0.25)
    hubble = stages.add_parser("hubble")
    hubble.add_argument("--expect-sed-max", type=float, default=5)
    args = parser.parse_args()
    import jax
    import qvc

    check(ROOT / "src/qvc" == Path(qvc.__file__).resolve().parent, "Wrong QVC checkout")
    check(jax.config.x64_enabled, "Enable JAX x64")
    if args.stage == "spectra":
        import jaxsedfit
        from jaxsedfit.fitting.approximate import linearized_values
        from qvc.spectra import fit_spectra_jaxsedfit_joint as fitter

        check(callable(linearized_values), "Missing linearized Laplace")
        data = Path(os.environ.get("QVC_DATA_DIR", ROOT / "data"))
        sed = data / "jul14_master_input_file_chisqgt20_bandwagon_photometry.csv"
        options = ["--mode", "fit", "preflight.h5", "--sed-photometry-path", str(sed),
                   "--filter_object_id", "1", "--nuts-chains", "4"]
        if args.config_variant:
            options.extend(["--config-variant", args.config_variant])
        elif args.full_response:
            parser.error("--full-response requires --config-variant")
        config = fitter.parse_args(options)
        check(config.fit_method == "optax+nuts", "Check spectral method")
        preset = fitter.load_config_variant(args.config_variant).get("set", {}) if args.config_variant else {}
        expected = args.expect_target_accept
        if expected is None:
            expected = 0.9
            if args.config_variant:
                expected = 0.8 if preset.get("likelihood.fit_agn_variability_responsivity") else 0.65
        check(config.nuts_target_accept == expected, f"Unexpected target acceptance {config.nuts_target_accept}")
        check(not hasattr(jaxsedfit.InferenceConfig(), "map_screen_starts"), "Check native JAXSEDFit starts")
        if args.full_response:
            check(all(preset.get(key) for key in ("inference.staged_map", "likelihood.fit_agn_variability_responsivity",
                                                  "galaxy.extend_dust", "agn.spectrum_calibration_on_all_light")),
                  "Check Full Response and staged MAP settings")
            check(preset.get("likelihood.photometry_band_floor") == {f"{b}_sdss": 0.05 for b in "ugriz"},
                  "Check photometry floor")
        for path in [sed, data / Path(config.dsps_ssp_fn).name]:
            check(path.is_file() and path.stat().st_size > 0, f"Missing {path}")
        seeing = fitter.load_spectrum_seeing(config.spectrum_seeing_path)["seeing_fwhm"]
        check(len(seeing) and (seeing > 0).all(), "Check the spectrum seeing file")
        cache = data / "spectra_cache_all"
        check(cache.is_dir() and any(cache.iterdir()), f"Empty or missing {cache}")
        print("JAXSEDFit", jaxsedfit.__file__)
    elif args.stage == "light_curve":
        import numpy as np
        from numpyro.distributions import Normal
        from qvc.light_curve.fit_light_curves import eta_sigma_prior

        prior = eta_sigma_prior()
        check(isinstance(prior, Normal), "Expected an untruncated Normal prior for eta_sigma")
        np.testing.assert_allclose([prior.loc, prior.scale], [args.expect_eta_loc, args.expect_eta_scale])
    else:
        from qvc.hubble import cuts, hubble_eiv_lf, hubble_eiv_jax_gpu

        check(cuts.SED_REDUCED_CHI2_MAX == args.expect_sed_max and cuts.chi2_cut_statistics()["sed_reduced_chi2"] == "stored",
              "Check the stored SED chi-square cut")
        check(hubble_eiv_lf.EIV_TAU_Z_FIXED == 0.0, "Source scripts/production_env.bash for shared T0")
        check(hubble_eiv_jax_gpu.BEND_PARAM == "eiv_bend", "Missing curvature support")
    print(args.stage, "preflight passed with JAX", jax.__version__, "from", ROOT)


if __name__ == "__main__":
    main()
