"""Joint spectral defaults, saved models and launcher settings."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint

import test_sfitspectra as L
from test_fit_spectra_jaxsedfit_joint import _record_with_ugriz

REPO_ROOT = Path(__file__).resolve().parents[1]


def _common(tmp_path):
    return ["--mode", "fit", str(tmp_path / "out.h5"), "--sed-photometry-path", str(tmp_path / "phot.csv"),
            "--filter_object_id", "1"]


def _build(tmp_path, *options):
    args = joint.parse_args([*_common(tmp_path), *options])
    record = {**_record_with_ugriz(), "object_id": "1", "sdss_name": "000000.00+000000.0", "z": 1.0,
              "ra": 0.0, "dec": 0.0, "mjd": 55000.0, "_joint_spectrum_seeing_arcsec": 1.4}
    lam = np.linspace(3800.0, 9000.0, 400)
    return joint.build_joint_config(
        record, pd.DataFrame(), lam=lam, flux=np.ones_like(lam), err=0.1 * np.ones_like(lam),
        resolving_power=2000.0, args=args, aperture_diameter_arcsec=2.0,
    )


def test_hot_dust_prior_and_historical_bundle(tmp_path):
    import h5py
    from jaxsedfit import JAXSEDFit
    from jaxsedfit.config import fit_config_from_mapping, serialize_config
    from jaxsedfit.model.priors import _prior_distribution
    from jaxsedfit.spectral.reparameterization import SplitNormal, TruncatedSplitNormal

    cfg = _build(tmp_path)[0]
    agn = cfg.prior_config.agn
    assert agn.hot_lam is None and agn.log_hot_width is None
    assert isinstance(agn.hot_width, joint.dist.Uniform)
    np.testing.assert_allclose([agn.hot_width.low, agn.hot_width.high], [0.20, 0.65])
    hot = agn.log_hot_lam
    assert isinstance(hot, TruncatedSplitNormal)
    np.testing.assert_allclose([hot.low, hot.loc, hot.high], np.log([1.4, 2.0, 5.5]))
    np.testing.assert_allclose([hot.scale_low, hot.scale_high], [0.15, 0.35])

    for prior in (hot, SplitNormal(np.log(2.0), 0.15, 0.35)):
        agn.log_hot_lam = prior
        with h5py.File(tmp_path / "hot.h5", "w") as handle:
            JAXSEDFit._write_hdf5_node(handle, "config", serialize_config(cfg))
            restored = fit_config_from_mapping(JAXSEDFit._read_hdf5_node(handle, "config"))
        saved = _prior_distribution(restored.prior_config.to_mapping(), "log_hot_lam", joint.dist.Normal())
        assert type(saved) is type(prior)
        points = np.log([1.2, 1.6, 2.0, 4.0, 6.0])
        np.testing.assert_allclose(saved.log_prob(points), prior.log_prob(points))


def test_native_full_response_defaults(tmp_path):
    cfg = _build(tmp_path)[0]
    assert cfg.inference.target_accept_prob == 0.8
    assert cfg.agn.fit_balmer_continuum
    assert cfg.agn.feii_template.name == "composite_with_full_Tsuzuki06_UV_2200_3500"
    assert cfg.agn.feii_template.wave is None
    assert cfg.likelihood.photometry_band_floor_replaces_variability
    assert cfg.likelihood.fit_agn_variability_index
    assert cfg.agn.spectrum_calibration_on_all_light and cfg.galaxy.extend_dust
    assert cfg.galaxy.extended_dust_max == 1.0
    assert cfg.galaxy.psf_host_response == "gaussian_fit"
    size = cfg.prior_config.likelihood.log_host_capture_scale_arcsec
    np.testing.assert_allclose([size.loc, size.scale], [np.log(0.607), 0.25 * np.log(10.0)], atol=0.01)  # z = 1
    assert cfg.agn.narrow_line_spatial == "point_like"
    assert cfg.agn.balmer_velocity_sigma_high == 0.3
    assert (cfg.agn.balmer_continuum_ratio_limit, cfg.agn.balmer_continuum_ratio_sigma) == (None, 0.35)
    assert cfg.galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv == pytest.approx(.30)
    assert cfg.galaxy.stellar_to_nuclear_disk_uv_ratio_scale == pytest.approx(.25)
    slope, hot = cfg.prior_config.agn.pl_slope, cfg.prior_config.agn.log_hot_lam
    assert isinstance(slope.base_dist, joint.dist.Normal)
    np.testing.assert_allclose([slope.base_dist.loc, slope.base_dist.scale, slope.low, slope.high], [-2.33, 0.30, -2.7, -1.0])
    np.testing.assert_array_equal(slope.support(np.array([-2.8, -2.33, -0.9])), [False, True, False])
    assert np.isfinite(slope.log_prob(-2.33))
    assert cfg.prior_config.agn.hot_lam is None
    np.testing.assert_allclose([hot.loc, hot.scale_low, hot.scale_high], [np.log(2.0), 0.15, 0.35])
    mass = cfg.prior_config.stellar_mass
    np.testing.assert_allclose([mass.loc, mass.scale], [10.8, 0.5])
    assert not cfg.agn.host_screen_on_agn and cfg.agn.disk_ebv_half_t_scale == 0.03
    for prior, loc, scale, low, high in (
        (cfg.prior_config.agn.pl_bend_loc, 900., 500., 500., 1500.),
        (cfg.prior_config.agn.log_pl_bend_width, np.log(0.9), 0.70, np.log(0.1), np.log(10.)),
    ):
        np.testing.assert_allclose([prior.base_dist.loc, prior.base_dist.scale, prior.low, prior.high],
                                   [loc, scale, low, high])
    assert cfg.inference.staged_map and not hasattr(cfg.inference, "map_screen_starts")
    assert cfg.likelihood.fit_spectrum_agn_variability
    assert cfg.likelihood.spectrum_agn_variability_prior_sigma_dex == pytest.approx(0.1)
    assert cfg.likelihood.fit_agn_variability_responsivity
    assert cfg.likelihood.photometry_band_floor == {b + "_sdss": 0.05 for b in "ugriz"}


def test_explicit_balmer_exclusion(tmp_path):
    assert not _build(tmp_path, "--no-fit-bc")[0].agn.fit_balmer_continuum


def test_host_size_prior_is_five_kpc_at_every_redshift():
    from astropy.cosmology import Planck18

    for z in (0.05, 0.4, 1.0, 3.0):
        prior = joint.host_size_prior(z)
        kpc = np.exp(float(prior.loc)) / Planck18.arcsec_per_kpc_proper(z).value
        np.testing.assert_allclose([np.log10(kpc), float(prior.scale) / np.log(10.0)], [np.log10(5.0), 0.25])
    for z in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            joint.host_size_prior(z)


@pytest.mark.parametrize("section, name", [
    ("likelihood", "log_host_capture_scale_arcsec"),
    (None, "stellar_mass"),
    ("agn", "pl_slope"),
    ("agn", "log_hot_lam"),
])
def test_host_priors_are_kept_by_saved_fits(tmp_path, section, name):
    """A saved fit restores its own prior; one saved without it keeps the JAXSEDFit default."""
    import h5py
    from jaxsedfit import JAXSEDFit
    from jaxsedfit.config import fit_config_from_mapping, serialize_config
    from jaxsedfit.model.priors import _prior_distribution

    def holder(config):
        return config.prior_config if section is None else getattr(config.prior_config, section)

    default = joint.dist.Normal(-7.0, 3.0)  # stands for the default used when no prior is saved
    cfg = _build(tmp_path)[0]
    for prior in (getattr(holder(cfg), name), None):
        setattr(holder(cfg), name, prior)
        with h5py.File(tmp_path / f"{prior is None}.h5", "w") as handle:
            JAXSEDFit._write_hdf5_node(handle, "config", serialize_config(cfg))
            restored = fit_config_from_mapping(JAXSEDFit._read_hdf5_node(handle, "config"))
        saved = getattr(holder(restored), name)
        assert (saved is None) == (prior is None)
        used = _prior_distribution({} if saved is None else {name: saved}, name, default)
        expected = default if prior is None else prior
        points = np.array([0.5, 1.0, 2.0, 5.0])
        np.testing.assert_allclose(used.log_prob(points), expected.log_prob(points), rtol=1e-6)


def test_balmer_and_narrow_line_options_are_kept_by_saved_fits(tmp_path):
    """A saved fit restores its own options; one saved before them keeps the old treatment."""
    from jaxsedfit.config import fit_config_from_mapping, serialize_config

    cfg = _build(tmp_path)[0]
    names = ("narrow_line_spatial", "balmer_velocity_sigma_high", "balmer_continuum_ratio_limit")
    default = fit_config_from_mapping(serialize_config(cfg))
    assert [getattr(default.agn, n) for n in names] == ["point_like", 0.3, None]
    # A saved explicit research setting must survive even when the current
    # production default leaves the Balmer strength uncapped.
    cfg.agn.balmer_continuum_ratio_limit = 0.3
    saved = serialize_config(cfg)
    assert [getattr(fit_config_from_mapping(saved).agn, n) for n in names] == ["point_like", 0.3, 0.3]
    for name in (*names, "balmer_continuum_ratio_sigma"):
        del saved["agn"][name]
    assert [getattr(fit_config_from_mapping(saved).agn, n) for n in names] == ["extended", None, None]


def _import_flags(env_extra, code):
    """Import qvc.spectra.fit_spectra in a fresh Python with the given environment; run code."""
    env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "QVC_XLA_MEMORY_SAVING")}
    env.update(NUM_CORES="2", PYTHONPATH=os.pathsep.join(sys.path), **env_extra)
    return subprocess.run([sys.executable, "-c", "import qvc.spectra.fit_spectra as F; " + code],
                          env=env, capture_output=True, text=True, check=False)


def test_fit_spectra_xla_flags_default_unchanged():
    from qvc.spectra import fit_spectra as F

    assert F.xla_flags_for(4, {}) == "--xla_force_host_platform_device_count=4"
    assert F.xla_flags_for(4, {"XLA_FLAGS": "--foo", "QVC_XLA_MEMORY_SAVING": "0"}) == (
        "--xla_force_host_platform_device_count=4")
    assert F.xla_flags_for(4, {"XLA_FLAGS": "--foo --xla_force_host_platform_device_count=9",
                               "QVC_XLA_MEMORY_SAVING": "1"}) == (
        "--foo --xla_force_host_platform_device_count=4 " + F.XLA_MEMORY_SAVING_FLAG)
    out = _import_flags({}, "import os; print(os.environ['XLA_FLAGS'])")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "--xla_force_host_platform_device_count=2"


def test_memory_saving_flags_reach_xla():
    """The kept flags really reach XLA: an unknown flag kept by the opt-in path makes the XLA
    backend abort at start-up; on the default path the same flag is overwritten and JAX starts."""
    pytest.importorskip("jax")
    code = "import jax, os; print(jax.device_count(), os.environ['XLA_FLAGS'])"
    bogus = {"XLA_FLAGS": "--xla_qvc_no_such_flag_for_test=1"}
    on = _import_flags({**bogus, "QVC_XLA_MEMORY_SAVING": "1"}, code)
    assert on.returncode != 0 and "xla_qvc_no_such_flag_for_test" in (on.stderr + on.stdout)
    off = _import_flags(bogus, code)
    assert off.returncode == 0, off.stderr
    assert off.stdout.split()[-2:] == ["2", "--xla_force_host_platform_device_count=2"]
    good = _import_flags({"QVC_XLA_MEMORY_SAVING": "1"}, code)
    assert good.returncode == 0, good.stderr
    from qvc.spectra import fit_spectra as F

    assert good.stdout.strip().endswith(F.XLA_MEMORY_SAVING_FLAG) and good.stdout.split()[0] == "2"


def test_wrapper_option_refuses_when_the_flag_is_not_active(tmp_path, monkeypatch):
    from qvc.spectra import fit_spectra as F

    calls = []
    monkeypatch.setattr(joint, "run_fit", lambda args: calls.append(1))
    monkeypatch.setattr(sys, "argv", ["x", *_common(tmp_path), "--output-dir", str(tmp_path / "o"),
                                      "--fig-dir", str(tmp_path / "f"), "--xla-memory-saving"])
    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=1")
    with pytest.raises(SystemExit, match="QVC_XLA_MEMORY_SAVING=1"):
        joint.main()
    assert calls == []
    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=1 " + F.XLA_MEMORY_SAVING_FLAG)
    joint.main()
    assert calls == [1]


# ---------------------------------------------------------------- launcher

def _launch(tmp_path, *extra):
    root, script_path, csv_path, calls_path, env = L._fresh_workspace(tmp_path)
    L._use_full_qvc_package(root)
    result = L._run_fresh(root, script_path, env, "--chisq-csv", str(csv_path), "--description", "cv", *extra)
    return root, script_path, result


def test_launcher_default_command_and_record_unchanged(tmp_path, monkeypatch):
    """Without the new options the fit command and the submission inputs match the parent commit's launcher."""
    parent = subprocess.run(["git", "show", "06d1ad25:hpc_scripts/sfitspectra.xsh"], cwd=REPO_ROOT,
                            capture_output=True, text=True)
    if parent.returncode != 0:
        pytest.skip("parent commit 06d1ad25 not available")
    import shutil

    out = {}
    for tag, text in (("new", L.SCRIPT.read_text()), ("old", parent.stdout)):
        shutil.rmtree(tmp_path / "ws", ignore_errors=True)  # same paths for both launchers
        root, script_path, csv_path, _, env = L._fresh_workspace(tmp_path / "ws")
        L._use_full_qvc_package(root)
        script_path.write_text(text)
        result = L._run_fresh(root, script_path, env, "--chisq-csv", str(csv_path), "--description", "cv",
                              "--nuts-chains", "1", "--cpus-per-task", "1")
        assert result.returncode == 0, result.stderr
        saved = L._only_sbatch(root)
        generated = saved.read_text()
        prefix = saved.name[len("submit_"):-len(".sbatch")]
        with monkeypatch.context() as m:
            command = L._generated_fit_command(root, script_path, generated, m)
        inputs = L._submission_inputs(generated)
        import base64
        import re

        encoded = re.search(r'^export QVC_SUBMISSION_PROVENANCE_B64="([^"]*)"$', generated, re.M).group(1)
        wrapper_args = json.loads(base64.b64decode(encoded))["resolved"]["wrapper_args"]
        body = generated.replace(prefix, "PREFIX")
        if tag == "new":
            # Production pins the checkout and makes the single Slurm task explicit.
            for line in ('export PYTHONPATH="' + str(root / "src") + '${PYTHONPATH:+:$PYTHONPATH}"',
                         "#SBATCH --ntasks=1"):
                assert line in body.splitlines()
                body = body.replace(line + "\n", "")
        body = re.sub(r'^export QVC_SUBMISSION_PROVENANCE_B64=.*$', "", body, flags=re.M)
        out[tag] = ([c.replace(prefix, "PREFIX") for c in command], inputs, wrapper_args, body,
                    sorted(p.name.replace(prefix, "PREFIX") for p in (root / "hpc_scripts/submit/jaxqsofit").iterdir()))
    # Since 26 Dec 2026 every fit is given the spectrum seeing file, which is also recorded.
    seeing = ["--spectrum-seeing-path", "data/qvc_seeing_master.fits"]
    i = out["new"][0].index(seeing[0])
    assert out["new"][0][i:i + 2] == seeing
    del out["new"][0][i:i + 2]
    assert out["new"][0] == out["old"][0]
    assert out["new"][1].pop("spectrum_seeing_path") == seeing[1]
    assert len(out["new"][1].pop("spectrum_seeing_sha256")) == 64
    assert out["new"][1] == out["old"][1]
    assert out["new"][2] == out["old"][2]
    assert out["new"][3].replace(" ".join(seeing), "") == out["old"][3]  # whole sbatch text apart from the run name and the provenance blob
    assert out["new"][4] == out["old"][4]


def test_launcher_forwards_memory_and_fit_flags(tmp_path, monkeypatch):
    root, script_path, result = _launch(tmp_path, "--xla-memory-saving",
                                        "--fit-method", "optax")
    assert 'export QVC_XLA_MEMORY_SAVING="1"\n' in L._only_sbatch(root).read_text()
    assert result.returncode == 0, result.stderr
    saved = L._only_sbatch(root)
    generated = saved.read_text()
    command = L._generated_fit_command(root, script_path, generated, monkeypatch)
    assert "--xla-memory-saving" in command
    assert command[command.index("--fit-method") + 1] == "optax" and command.count("--fit-method") == 1


def test_launcher_default_job_does_not_export_the_memory_flag(tmp_path):
    root, _, result = _launch(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "QVC_XLA_MEMORY_SAVING" not in L._only_sbatch(root).read_text()


def test_launcher_pjrt_nproc_exported_only_when_given(tmp_path):
    root, _, result = _launch(tmp_path / "a")
    assert result.returncode == 0, result.stderr
    assert "PJRT_NPROC" not in L._only_sbatch(root).read_text()
    root, _, result = _launch(tmp_path / "b", "--nuts-chains", "4", "--cpus-per-task", "4", "--pjrt-nproc", "8")
    assert result.returncode == 0, result.stderr
    text = L._only_sbatch(root).read_text()
    assert 'export PJRT_NPROC="8"\n' in text
    import base64
    import re

    encoded = re.search(r'^export QVC_SUBMISSION_PROVENANCE_B64="([^"]*)"$', text, re.M).group(1)
    assert json.loads(base64.b64decode(encoded))["resolved"]["resources"]["pjrt_nproc"] == 8


def test_launcher_refuses_a_pool_that_would_deadlock(tmp_path):
    _, _, result = _launch(tmp_path, "--nuts-chains", "4", "--cpus-per-task", "4", "--pjrt-nproc", "4")
    assert result.returncode != 0 and "deadlock" in result.stderr
