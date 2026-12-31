"""Read-only preflight for the separate spectral, Model A and Hubble environments."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["spectra", "light_curve", "hubble"])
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
        config = fitter.parse_args(["--mode", "fit", "preflight.h5", "--sed-photometry-path", str(sed),
                                    "--filter_object_id", "1", "--nuts-chains", "4"])
        check(config.fit_method == "optax+nuts", "Check spectral method and MAP starts")
        check(config.nuts_target_accept == 0.8, "Unexpected target acceptance")
        preset = fitter.load_config_variant(config.config_variant)["set"]
        check(preset["inference.staged_map"] and not hasattr(jaxsedfit.InferenceConfig(), "map_screen_starts"), "Check staged MAP and JAXSEDFit #194")
        check(preset["likelihood.fit_agn_variability_responsivity"] and preset["galaxy.extend_dust"]
              and preset["agn.spectrum_calibration_on_all_light"], "Check full response")
        check(not jaxsedfit.LikelihoodConfig().photometry_band_floor
              and not any(key.startswith("likelihood.photometry_band_") for key in preset),
              "Use the native sampled SDSS mean-photometry floor")
        for path in [sed, data / Path(config.dsps_ssp_fn).name]:
            check(path.is_file() and path.stat().st_size > 0, f"Missing {path}")
        seeing = fitter.load_spectrum_seeing(config.spectrum_seeing_path)["seeing_fwhm"]
        check(len(seeing) and (seeing > 0).all(), "Check the spectrum seeing file")
        cache = data / "spectra_cache_all"
        check(cache.is_dir() and any(cache.iterdir()), f"Empty or missing {cache}")
        print("JAXSEDFit", jaxsedfit.__file__)
    elif args.stage == "light_curve":
        import numpy as np
        from qvc.light_curve.fit_light_curves import eta_sigma_prior

        prior = eta_sigma_prior()
        np.testing.assert_allclose([prior.mean, prior.variance], [-0.48, 0.25**2])
    else:
        from qvc.hubble import cuts, hubble_eiv_lf, hubble_eiv_jax_gpu

        check(cuts.SED_REDUCED_CHI2_MAX == 5 and cuts.chi2_cut_statistics()["sed_reduced_chi2"] == "stored",
              "Check the stored SED chi-square cut")
        check("014349.15+002128.3" in cuts.EXCLUDED_SPECTRAL_SDSS_NAMES, "Missing object 1411485 veto")
        check(hubble_eiv_lf.EIV_TAU_Z_FIXED == 0.0, "Source scripts/production_env.bash for shared T0")
        check(hubble_eiv_jax_gpu.BEND_PARAM == "eiv_bend", "Missing curvature support")
    print(args.stage, "preflight passed with JAX", jax.__version__, "from", ROOT)


if __name__ == "__main__":
    main()
