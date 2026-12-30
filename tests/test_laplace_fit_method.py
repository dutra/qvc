"""--fit-method laplace (wrapper and launcher).

Off by default: without it the parsed arguments, the catalog row schema and the generated
job script are unchanged; with it the fitter asks jaxsedfit for method="laplace", the
catalog is filled from the Laplace draws and the Laplace settings are recorded.
"""
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from qvc.provenance import read_hdf5_provenance
from qvc.spectra import fit_spectra_jaxsedfit_joint as joint

import test_sfitspectra as L
from test_config_variant_option import _common, _config_args, _launch
from test_fit_spectra_jaxsedfit_joint import (
    _assert_spectral_fraction_summary,
    _component_prediction,
    _hybrid_args,
    _record_with_ugriz,
    _run_record,
)

LAPLACE_COLUMNS = {
    "fit_method",
    "laplace_num_draws",
    "laplace_hessian",
    "laplace_hessian_eigenvalue_floor",
    "laplace_map_seed",
    "laplace_draw_seed",
    "laplace_hessian_min_eigenvalue",
}


@pytest.fixture(autouse=True)
def _allow_missing_reference_chi2(monkeypatch):
    monkeypatch.setattr(joint, "_ALLOW_MISSING_REFERENCE_CHI2", True)


# ---------------------------------------------------------------- wrapper

def test_parse_args_accepts_laplace_and_keeps_the_default(tmp_path):
    assert joint.parse_args(_common(tmp_path)).fit_method == "optax+nuts"
    assert joint.parse_args(_common(tmp_path) + ["--fit-method", "laplace"]).fit_method == "laplace"
    with pytest.raises(SystemExit):
        joint.parse_args(_common(tmp_path) + ["--fit-method", "svi"])


def test_build_joint_config_passes_method_laplace(tmp_path):
    record = {**_record_with_ugriz(), "object_id": "1", "sdss_name": "000000.00+000000.0", "z": 1.0,
              "ra": 0.0, "dec": 0.0, "mjd": 55000.0}
    lam = np.linspace(3800.0, 9000.0, 400)
    args = _config_args(tmp_path)
    args.fit_method = "laplace"
    config, _ = joint.build_joint_config(
        record, pd.DataFrame(), lam=lam, flux=np.ones_like(lam), err=0.1 * np.ones_like(lam),
        resolving_power=2000.0, args=args, aperture_diameter_arcsec=2.0,
    )
    assert config.inference.method == "laplace"
    assert config.inference.num_samples == args.nuts_samples  # the number of Laplace draws
    assert config.inference.map_steps == args.optax_steps and config.inference.seed == args.seed


def test_laplace_columns_absent_for_other_methods():
    for method in ("optax", "nuts", "optax+nuts"):
        args = SimpleNamespace(fit_method=method, seed=3, nuts_samples=10)
        assert joint.laplace_settings(args) is None
        assert joint.laplace_fit_columns(args) == {}
    row = joint._base_result(_run_record(), SimpleNamespace(fit_method="optax+nuts", seed=3),
                             execution_mode="fresh")
    assert not (LAPLACE_COLUMNS & set(row))


def test_laplace_settings_and_failed_row():
    args = SimpleNamespace(fit_method="laplace", seed=5, nuts_samples=400)
    settings = joint.laplace_settings(args)
    assert settings == {
        "fit_method": "laplace", "laplace_num_draws": 400, "laplace_hessian": "exact",
        "laplace_hessian_eigenvalue_floor": 1.0, "laplace_map_seed": 5, "laplace_draw_seed": 7,
    }
    row = joint._base_result(_run_record(), args, execution_mode="fresh")
    assert LAPLACE_COLUMNS <= set(row) and np.isnan(row["laplace_hessian_min_eigenvalue"])
    fitter = SimpleNamespace(approx_result={"method": "laplace", "hessian_min_eigenvalue": 0.25})
    assert joint.laplace_fit_columns(args, fitter)["laplace_hessian_min_eigenvalue"] == 0.25


def test_jaxsedfit_laplace_draw_seed_is_seed_plus_two():
    """laplace_draw_seed documents jaxsedfit's PRNGKey(seed + 2); fail loudly if that changes."""
    import inspect

    from jaxsedfit import JAXSEDFit

    if not hasattr(JAXSEDFit, "fit_laplace"):
        pytest.skip("installed jaxsedfit has no fit_laplace")
    source = inspect.getsource(JAXSEDFit.fit_laplace)
    assert "PRNGKey(self.config.inference.seed + 2)" in source
    assert "refiner.winning_curvature" in source


def test_fresh_laplace_fit_fills_the_catalog_from_the_draws(monkeypatch, tmp_path):
    """Same fake fit as the NUTS/MAP fresh-fit test, with method laplace."""
    rec = _run_record()
    args = _hybrid_args(tmp_path)
    args.cache_dir = str(tmp_path / "cache")
    args.progress = False
    args.save_fig = False
    args.fit_method = "laplace"
    args.nuts_samples = 4
    filter_names = [f"{band}_sdss" for band in "ugriz"]
    prediction = _component_prediction(filter_names)
    prediction.update({"ebv_gal": np.full(4, 0.02), "ebv_agn": np.full(4, 0.03),
                       "spectral_balmer_vel": np.array([5000.0, 5100.0, 5200.0, 5300.0])})
    saved_path = joint.posterior_bundle_path(args.output_dir, rec)
    saved_path.parent.mkdir(parents=True)
    with h5py.File(saved_path, "w") as handle:
        handle.attrs["posterior_bundle_format"] = joint.POSTERIOR_BUNDLE_FORMAT
        handle.create_dataset("samples/log_host_capture_scale_arcsec", data=np.zeros(4))

    class DummyHDUL:
        def close(self):
            pass

    class DummyFitResult:
        method = "laplace"
        samples = {
            "log_agn_amp": np.log(np.array([1.0e38, 1.1e38, 1.2e38, 1.3e38])),
            "pl_slope": np.array([-1.9, -1.8, -1.7, -1.6]),
        }
        path = saved_path

    class DummyFitter:
        approx_result = None
        map_result = dict(best_start=0, starts=[dict(seed=3+10*i, loss=float(i)) for i in range(4)])

        def __init__(self, config):
            self.config = config

        def plot_sed(self, **kwargs):
            pytest.fail("Plotting requested with save_fig=False")

        def fit(self, *, progress_bar):
            assert self.config.inference.method == "laplace"
            DummyFitter.approx_result = {"method": "laplace", "hessian_min_eigenvalue": 0.5}
            return DummyFitResult()

        def predict(self, *, kind, **kwargs):
            return prediction

    config = SimpleNamespace(
        inference=SimpleNamespace(method="laplace", num_chains=1),
        likelihood=SimpleNamespace(reference_spectrum_floor=0.08, reference_photometry_floor=0.10,
                                   reference_agn_floor=0.15),
        galaxy=SimpleNamespace(cosmology_h0=70.0, cosmology_om0=0.3),
    )
    used_phot = pd.DataFrame({"filter_name": filter_names})
    monkeypatch.setattr(joint.legacy, "load_spec_from_cache", lambda *a, **k: DummyHDUL())
    monkeypatch.setattr(joint.legacy, "get_spectrum_arrays",
                        lambda hdul: (np.array([4000.0]), np.array([1.0]), np.array([0.1]), 2000.0))
    monkeypatch.setattr(joint, "sdss_spectrum_aperture_diameter_arcsec", lambda hdul: 2.0)
    monkeypatch.setattr(joint, "build_joint_config", lambda *a, **k: (config, used_phot))
    monkeypatch.setattr(joint, "summarize_spectral_convergence",
                        lambda *a, **k: pytest.fail("R-hat must not be computed for Laplace draws"))
    monkeypatch.setitem(sys.modules, "jaxsedfit", SimpleNamespace(JAXSEDFit=DummyFitter))

    result = joint.run_one_fit(rec, args)

    assert result["fit_ok"] is True, result["error_message"]
    _assert_spectral_fraction_summary(result)
    assert result["f_AGN_psf_i"] == pytest.approx(0.7)
    assert np.isfinite(result["f_cont_psf_r"]) and np.isfinite(result["f_cont_psf_r_err"])
    assert np.isfinite(result["m_2500_dereddened"]) and result["m_2500_dereddened_err"] > 0.0
    assert result["pl_slope"] == pytest.approx(-1.75) and result["pl_slope_err"] > 0.0
    assert result["spectral_balmer_vel"] == pytest.approx(5150.0)  # deterministic site from the prediction
    for name in joint.DERIVED_SPECTRAL_CONVERGENCE_SITES:
        assert np.isnan(result[f"{name}_rhat"])
    assert result["fit_method"] == "laplace" and result["laplace_num_draws"] == 4
    assert result["laplace_hessian"] == "exact" and result["laplace_draw_seed"] == 5
    assert result["laplace_hessian_min_eigenvalue"] == 0.5
    assert result["_joint_posterior_valid_count"] == 4
    record = read_hdf5_provenance(result["fit_result_path"])
    record = record.get("current", record)
    assert record["laplace"]["laplace_num_draws"] == 4
    assert record["laplace"]["laplace_hessian_min_eigenvalue"] == 0.5
    assert joint.saved_laplace_min_eigenvalue(result["fit_result_path"]) == 0.5


@pytest.mark.parametrize("saved, requested, refused", [
    ("laplace", "optax+nuts", True), ("optax+nuts", "laplace", True), ("optax", "laplace", True),
    ("laplace", "laplace", False), ("optax+nuts", "optax+nuts", False), ("optax", "optax+nuts", False),
    ("nuts", "optax", False),
])
def test_resume_refuses_mixing_laplace_with_another_method(saved, requested, refused):
    config = SimpleNamespace(inference=SimpleNamespace(method=saved))
    args = SimpleNamespace(fit_method=requested)
    if refused:
        with pytest.raises(joint.IncompatibleFitMethodResumeError, match="mix posterior methods"):
            joint.check_resume_fit_method(config, args, "bundle.h5")
    else:
        joint.check_resume_fit_method(config, args, "bundle.h5")


def test_hybrid_resume_does_not_fall_back_to_a_fresh_fit_on_a_method_mismatch(monkeypatch, tmp_path):
    rec = _run_record()
    args = _hybrid_args(tmp_path)
    args.fit_method = "laplace"
    source = joint.posterior_bundle_path(args.resume, rec)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"x")

    def refuse(*a, **k):
        raise joint.IncompatibleFitMethodResumeError("mix posterior methods")

    monkeypatch.setattr(joint, "_run_resumed_fit", refuse)
    monkeypatch.setattr(joint, "run_one_fit", lambda *a, **k: pytest.fail("fresh fallback started"))
    with pytest.raises(joint.IncompatibleFitMethodResumeError):
        joint.run_hybrid_fit(rec, args)


def test_saved_laplace_min_eigenvalue_is_nan_without_a_record(tmp_path):
    path = tmp_path / "b.h5"
    with h5py.File(path, "w"):
        pass
    assert np.isnan(joint.saved_laplace_min_eigenvalue(path))


# ---------------------------------------------------------------- launcher

@pytest.mark.parametrize("extra", [(), ("--fit-method", "optax"), ("--fit-method", "optax+nuts")])
def test_launcher_keeps_requested_method_and_native_starts(tmp_path, monkeypatch, extra):
    root, script_path, result = _launch(tmp_path, *extra)
    assert result.returncode == 0, result.stderr
    command = L._generated_fit_command(root, script_path, L._only_sbatch(root).read_text(), monkeypatch)
    args = joint.parse_args(command[command.index("--mode"):])
    assert args.fit_method == (extra[-1] if extra else "optax+nuts")
    assert "--map-starts" not in command
    assert args.nuts_chains == (1 if args.fit_method == "optax" else 4)


def test_launcher_forwards_laplace(tmp_path, monkeypatch):
    root, script_path, result = _launch(tmp_path, "--fit-method", "laplace", "--nuts-samples", "400")
    assert result.returncode == 0, result.stderr
    generated = L._only_sbatch(root).read_text()
    command = L._generated_fit_command(root, script_path, generated, monkeypatch)
    assert command[command.index("--fit-method") + 1] == "laplace" and command.count("--fit-method") == 1
    assert command[command.index("--nuts-samples") + 1] == "400"
    # The generated command parses in the fitter.
    args = joint.parse_args(command[command.index("--mode"):])
    assert args.fit_method == "laplace" and args.nuts_samples == 400


def test_launcher_rejects_unknown_method(tmp_path):
    root, _, result = _launch(tmp_path, "--fit-method", "svi")
    assert result.returncode != 0 and "invalid choice" in result.stderr


@pytest.mark.parametrize("old_method, new_method, refused", [
    ("laplace", None, True), (None, "laplace", True), ("optax", "laplace", True),
    ("laplace", "laplace", False), (None, None, False), ("optax", None, False),
])
def test_launcher_resume_refuses_a_different_method_with_laplace(tmp_path, old_method, new_method, refused):
    root, script_path, csv_path, _, env = L._fresh_workspace(tmp_path)
    L._use_full_qvc_package(root)
    old = L._original_run(root, script_path, csv_path, env, "orig",
                          *(("--fit-method", old_method) if old_method else ()))
    result = L._run_fresh(root, script_path, env, "--chisq-csv", str(csv_path), "--description", "res",
                          "--resume", old, *(("--fit-method", new_method) if new_method else ()))
    assert ("posterior methods" in result.stderr) is refused
    assert (result.returncode != 0) is refused, result.stderr

def test_linearized_disk_outputs_remain_centered_across_unphysical_tails():
    samples = dict(log_agn_amp=np.log([1.e38, 1.e38]), pl_slope=[-2., -2.],
                   pl_bend_loc=[-100., 2100.], pl_bend_width=[-1., 3.],
                   ebv_gal=[.1, .1], ebv_gal_on_disk=[0., 0.], ebv_agn=[-.04, .12])
    result = joint.linearized_hubble_draws(samples, 1.)
    center = joint.estimate_joint_hubble_posterior_draws(
        {k: np.mean(v) for k, v in samples.items()}, 1.)
    for k, v in result.items():
        assert np.all(np.isfinite(v))
        if k in ("m_2500_dereddened_draws", "alpha_nu_intrinsic_1450_2500_draws"):
            np.testing.assert_allclose(np.mean(v), center[k], atol=1e-8)
    dust = result["a_2500_total_draws"]
    assert np.all(dust > 0)
    np.testing.assert_allclose(np.mean(np.log(dust)), np.log(center["a_2500_total_draws"]), atol=1e-7)
    np.testing.assert_allclose(result["m_2500_attenuated_model_draws"] - result["m_2500_dereddened_draws"], dust)
    np.testing.assert_allclose(result["a_2500_galaxy_draws"], 0.)


def test_linearized_psf_fraction_respects_bounds_and_local_derivative(monkeypatch):
    monkeypatch.setattr(joint, "psf_host_capture_fraction", lambda r, scale, law: .5 / scale)
    offsets = np.array([-3., -1.e-5, 0., 1.e-5, 3.])
    prediction = dict(rest_wave=np.array([2000., 3000.]), host_total_rest_sed=(1+offsets[:, None])*np.ones((5, 2)),
                      dust_rest_sed=np.zeros((5, 2)), agn_rest_sed=np.ones((5, 2)),
                      log_host_capture_scale_arcsec_fit=np.zeros(5))
    f = joint.add_sdss_psf_host_fraction_prediction(prediction, linearized=True)["component_host_fraction"][:, 0]
    assert np.all((f > 0) & (f < 1))
    assert f[2] == pytest.approx(1/3)
    assert (f[3]-f[1])/2.e-5 == pytest.approx(2/9)
    with pytest.raises(ValueError, match="Derived f_host"):
        joint.add_sdss_psf_host_fraction_prediction(prediction)
