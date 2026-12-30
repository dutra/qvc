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
    stages.add_parser("spectra")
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
        config = fitter.parse_args(options)
        check(config.fit_method == "optax+nuts", "Check spectral method")
        check(config.nuts_target_accept == 0.8, "Check spectral sampler target acceptance")
        from jaxsedfit.config import AGNConfig, LikelihoodConfig
        model = AGNConfig()
        noise = LikelihoodConfig()
        check(model.fit_balmer_continuum and model.fit_spectrum_tilt,
              "Missing Balmer continuum or spectral calibration")
        check(noise.fit_spectrum_agn_variability and noise.fit_agn_variability_index
              and noise.fit_agn_variability_responsivity
              and noise.spectrum_agn_variability_prior_sigma_dex == 0.1,
              "Check JAXSEDFit spectral response defaults")
        check(jaxsedfit.InferenceConfig().staged_map, "Check staged MAP")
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
