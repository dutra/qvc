"""--config-variant, --allow-missing-reference-chi2 and --xla-memory-saving (wrapper and launcher).

Production Full Response requires an explicit variant with its external Fe II template.
"""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


def _config_args(tmp_path, **extra):
    return SimpleNamespace(
        no_deredden=False, wave_min=1250.0, wave_max=8000.0, dsps_ssp_fn="unused.h5", sed_n_wave=512,
        fit_lines=True, fit_fe=True, fit_bc=True, fit_bal=False, line_flux_scale_mjy=0.1,
        photometry_systematics=0.08, spectrum_student_t_df=None, spectrum_scale_prior_sigma_dex=0.1,
        fit_method="optax", optax_steps=10, optax_lr=5.0e-3, plot_init=False, seed=3, nuts_warmup=10,
        nuts_samples=10, nuts_chains=1, nuts_target_accept=0.9, dense_mass="blocks",
        output_dir=tmp_path / "results", fig_dir=tmp_path / "figures", save_fig=False,
        save_jaxsedfit_samples=False, reference_spectrum_floor=0.08, **extra,
    )


@pytest.fixture(autouse=True)
def _allow_missing_reference_chi2(monkeypatch):
    """The jaxsedfit these options are run with (upstream main line) has no reference chi-square."""
    monkeypatch.setattr(joint, "_ALLOW_MISSING_REFERENCE_CHI2", True)


def _build(tmp_path):
    record = {**_record_with_ugriz(), "object_id": "1", "sdss_name": "000000.00+000000.0", "z": 1.0,
              "ra": 0.0, "dec": 0.0, "mjd": 55000.0}
    lam = np.linspace(3800.0, 9000.0, 400)
    return joint.build_joint_config(
        record, pd.DataFrame(), lam=lam, flux=np.ones_like(lam), err=0.1 * np.ones_like(lam),
        resolving_power=2000.0, args=_config_args(tmp_path), aperture_diameter_arcsec=2.0,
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


# ---------------------------------------------------------------- wrapper, default unchanged

def test_builtin_default_and_external_full_response(tmp_path):
    args = joint.parse_args(_common(tmp_path))
    assert not hasattr(args, "xla_memory_saving")
    assert not hasattr(args, "config_variant")
    assert args.nuts_target_accept == 0.9
    path = tmp_path / "response.json"
    path.write_text(json.dumps({"set": {
        "agn.feii_template": {"name": "synthetic", "wavelength_unit": "angstrom", "wave": np.linspace(2200, 3500, 10).tolist(),
                              "lumin": np.ones(10).tolist()},
        "agn.spectrum_calibration_on_all_light": True,
        "galaxy.extend_dust": True,
        "inference.staged_map": True,
        "likelihood.fit_spectrum_agn_variability": True,
        "likelihood.fit_agn_variability_responsivity": True,
        "likelihood.photometry_band_floor": {b + "_sdss": 0.05 for b in "ugriz"},
    }}))
    args = joint.parse_args(_common(tmp_path) + ["--config-variant", str(path)])
    assert args.nuts_target_accept == 0.8
    cfg = joint.apply_config_variant(_build(tmp_path)[0], joint.load_config_variant(args.config_variant))
    assert cfg.agn.feii_template.name == "synthetic"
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
    assert cfg.likelihood.fit_agn_variability_responsivity
    assert cfg.likelihood.photometry_band_floor == {b + "_sdss": 0.05 for b in "ugriz"}
    assert args.allow_missing_reference_chi2 is True  # on by default: the production jaxsedfit lacks it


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


def test_built_config_is_identical_when_the_option_is_absent(tmp_path, monkeypatch):
    """The fit path calls apply_config_variant only with --config-variant: compare pickles."""
    pytest.importorskip("jaxsedfit")
    first, _ = _build(tmp_path)
    second, _ = _build(tmp_path)
    assert pickle.dumps(first) == pickle.dumps(second)
    # An empty variant applies nothing but the wrapper's own normalization: the config is unchanged.
    third, _ = _build(tmp_path)
    joint.apply_config_variant(third, {})
    assert pickle.dumps(third) == pickle.dumps(first)


# ---------------------------------------------------------------- wrapper, option given

def test_config_variant_sets_fields_priors_and_masks(tmp_path):
    jaxsedfit = pytest.importorskip("jaxsedfit")
    import dataclasses

    fields = {f.name for f in dataclasses.fields(jaxsedfit.AGNConfig)}
    variant = {"set": {"likelihood.spectrum_student_t_df": 30.0},
               "agn_priors": {"uv_slope": {"dist": "Normal", "loc": 0.0, "scale": 0.3}},
               "mask_rest": [[2000.0, 2100.0]], "comment": "test"}
    if "spectral_feature_priors" in fields:
        variant["spectral_feature_priors"] = {
            "balmer_te": {"dist": "TruncatedNormal", "loc": 15000.0, "scale": 5000.0, "low": 5000.0,
                          "high": 30000.0}}
    path = tmp_path / "v.json"
    path.write_text(json.dumps(variant))
    config, _ = _build(tmp_path)
    n0 = len(config.spectroscopy.wave_obs)
    joint.apply_config_variant(config, joint.load_config_variant(path))
    assert config.likelihood.spectrum_student_t_df == 30.0
    assert float(config.prior_config.agn.uv_slope.scale) == pytest.approx(0.3)
    rest = np.asarray(config.spectroscopy.wave_obs) / 2.0
    assert not np.any((rest >= 2000.0) & (rest <= 2100.0))
    assert len(config.spectroscopy.wave_obs) < n0
    assert len(config.spectroscopy.fluxes) == len(config.spectroscopy.wave_obs) == len(config.spectroscopy.mask)
    if "spectral_feature_priors" in fields:
        assert "balmer_te" in config.agn.spectral_feature_priors


@pytest.mark.parametrize(
    "variant, message",
    [({"sett": {}}, "unknown keys"), ({"set": []}, "must be an object"),
     ({"agn_priors": {"uv_slope": {"dist": "Cauchy"}}}, "unsupported prior"),
     ({"mask_rest": [[3.0, 2.0]]}, "lo < hi"), ([1, 2], "JSON object"),
     ({"set": {"agn.no_such_field": 1}}, "no config field agn.no_such_field"),
     ({"set": {"nosection.x": 1}}, "no config field nosection.x"),
     ({"set": {"agn.fit_lines.x": 1}}, "is not a config section"),
     ({"agn_priors": {"no_such_prior": {"dist": "Normal", "loc": 0, "scale": 1}}}, "no prior_config.agn field"),
     ({"agn_priors": {"uv_slope": {"dist": "Normal"}}}, "bad prior"),
     ({"agn_priors": {"uv_slope": 3}}, "must be objects"),
     ({"mask_rest": [["a", 2.0]]}, "lo < hi"), ({"mask_rest": 5}, "list of")],
)
def test_load_config_variant_rejects_bad_files(tmp_path, variant, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(variant))
    with pytest.raises(ValueError, match=message):
        joint.load_config_variant(path)


def test_malformed_json_gives_a_clean_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        joint.load_config_variant(path)
    with pytest.raises(SystemExit) as exit_info:
        joint.parse_args([*_common(tmp_path), "--config-variant", str(path)])
    assert exit_info.value.code == 2
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        joint.load_config_variant(path)


def test_the_real_variants_pass_the_name_check(tmp_path):
    """The two variant files the sample runs use (written here as in the run folders)."""
    pytest.importorskip("jaxsedfit")
    no_fe_jitter = {"set": {"likelihood.spectrum_jitter_priors": {"frac_fe_jitter": {"dist": "Delta", "value": 0.0}}}}
    combo = {"set": {"agn.feii_group_windows": [[2200.0, 2600.0]], "agn.feii_group_log_scale_sigma": 1.0,
                     "likelihood.spectrum_jitter_priors": {"frac_fe_jitter": {"dist": "Delta", "value": 0.0}}},
             "spectral_feature_priors": {"balmer_te": {"dist": "TruncatedNormal", "loc": 1.5e4, "scale": 5e3}}}
    import dataclasses
    import jaxsedfit

    if "feii_group_windows" not in {f.name for f in dataclasses.fields(jaxsedfit.AGNConfig)}:
        pytest.skip("installed jaxsedfit lacks the opt-in Fe II group option")
    for name, v in (("nofejit", no_fe_jitter), ("combo", combo)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(v))
        joint.load_config_variant(path)


def test_unknown_config_field_is_refused(tmp_path):
    pytest.importorskip("jaxsedfit")
    config, _ = _build(tmp_path)
    with pytest.raises(ValueError, match="no config field agn.no_such_field"):
        joint.apply_config_variant(config, {"set": {"agn.no_such_field": 1}})


def test_parse_args_checks_the_variant_and_refuses_resume(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"comment": "x"}))
    args = joint.parse_args([*_common(tmp_path), "--config-variant", str(good)])
    assert args.config_variant == str(good)
    assert not hasattr(args, "map_starts") and args.nuts_target_accept == 0.65
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"nope": 1}))
    with pytest.raises(SystemExit):
        joint.parse_args([*_common(tmp_path), "--config-variant", str(bad)])
    (tmp_path / "old" / "all").mkdir(parents=True)
    with pytest.raises(SystemExit):
        joint.parse_args([*_common(tmp_path), "--config-variant", str(good), "--resume", str(tmp_path / "old/all")])
    # worker processes re-import fit_spectra with the inherited QVC_XLA_MEMORY_SAVING, so nproc > 1 is fine
    assert joint.parse_args([*_common(tmp_path), "--xla-memory-saving", "--nproc", "2"]).xla_memory_saving


def test_provenance_records_path_hash_and_compact_content(tmp_path):
    variant = {"set": {"agn.feii_template": {"name": "t", "wave": list(range(1000)), "flux": [1.0] * 1000}},
               "comment": "c"}
    path = tmp_path / "v.json"
    path.write_text(json.dumps(variant))
    record = joint.config_variant_provenance(path)
    import hashlib

    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["content_compact"]["comment"] == "c"
    tmpl = record["content_compact"]["set"]["agn.feii_template"]
    assert tmpl["name"] == "t" and tmpl["wave"]["list_len"] == 1000 and len(tmpl["flux"]["sha256"]) == 64
    assert len(json.dumps(record)) < 4000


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


def test_launcher_forwards_a_frozen_variant_and_the_flags(tmp_path, monkeypatch):
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"comment": "x", "set": {"likelihood.spectrum_student_t_df": 30.0}}))
    root, script_path, result = _launch(tmp_path, "--config-variant", str(variant),
                                        "--allow-missing-reference-chi2", "--xla-memory-saving",
                                        "--fit-method", "optax")
    assert 'export QVC_XLA_MEMORY_SAVING="1"\n' in L._only_sbatch(root).read_text()
    assert result.returncode == 0, result.stderr
    saved = L._only_sbatch(root)
    generated = saved.read_text()
    prefix = saved.name[len("submit_"):-len(".sbatch")]
    frozen = root / "hpc_scripts/submit/jaxqsofit" / f"{prefix}_config_variant.json"
    assert frozen.read_bytes() == variant.read_bytes()
    assert not os.access(frozen, os.W_OK)
    command = L._generated_fit_command(root, script_path, generated, monkeypatch)
    assert command[command.index("--config-variant") + 1] == str(frozen)
    assert "--allow-missing-reference-chi2" in command and "--xla-memory-saving" in command
    assert command[command.index("--fit-method") + 1] == "optax" and command.count("--fit-method") == 1
    inputs = L._submission_inputs(generated)
    import hashlib

    assert inputs["config_variant_sha256"] == hashlib.sha256(variant.read_bytes()).hexdigest()
    assert inputs["config_variant_frozen_path"] == str(frozen)


def test_launcher_refuses_a_bad_variant_before_submitting(tmp_path):
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"unknown": 1}))
    root, _, result = _launch(tmp_path, "--config-variant", str(variant))
    assert result.returncode != 0
    assert "rejected by the fitter" in result.stderr
    assert not (root / "hpc_scripts/submit/jaxqsofit").exists() or not list(
        (root / "hpc_scripts/submit/jaxqsofit").glob("*.sbatch"))


def test_launcher_refuses_variant_with_resume(tmp_path):
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"comment": "x"}))
    root, script_path, csv_path, _, env = L._fresh_workspace(tmp_path)
    L._use_full_qvc_package(root)
    (root / "results/data/jaxqsofit/old/all").mkdir(parents=True)
    result = L._run_fresh(root, script_path, env, "--chisq-csv", str(csv_path), "--description", "cv",
                          "--resume", "old", "--allow-resume-without-submission-record",
                          "--config-variant", str(variant))
    assert result.returncode != 0
    assert "--config-variant cannot be combined with --resume" in result.stderr


def test_launcher_default_job_does_not_export_the_memory_flag(tmp_path):
    root, _, result = _launch(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "QVC_XLA_MEMORY_SAVING" not in L._only_sbatch(root).read_text()


def test_retry_refuses_a_changed_or_missing_frozen_variant(tmp_path):
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"comment": "x"}))
    root, script_path, csv_path, calls_path, env = L._fresh_workspace(tmp_path)
    L._use_full_qvc_package(root)
    old = L._original_run(root, script_path, csv_path, env, "orig", "--config-variant", str(variant))
    L._write_fake_sacct(root, old)
    frozen = root / "hpc_scripts/submit/jaxqsofit" / f"{old}_config_variant.json"
    variant.write_text(json.dumps({"comment": "edited original: does not matter"}))
    retried = L._run_fresh(root, script_path, env, "--retry", old)
    assert retried.returncode == 0, retried.stderr
    frozen.chmod(0o644)
    frozen.write_text(json.dumps({"comment": "y"}))
    altered = L._run_fresh(root, script_path, env, "--retry", old)
    assert altered.returncode != 0 and "frozen config variant" in altered.stderr
    assert "changed after submission" in altered.stderr
    frozen.unlink()
    missing = L._run_fresh(root, script_path, env, "--retry", old)
    assert missing.returncode != 0 and "is missing" in missing.stderr
    assert len(L._sbatch_calls(calls_path)) == 2


def test_resume_of_a_variant_run_is_refused(tmp_path):
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"comment": "x"}))
    root, script_path, csv_path, _, env = L._fresh_workspace(tmp_path)
    L._use_full_qvc_package(root)
    old = L._original_run(root, script_path, csv_path, env, "orig", "--config-variant", str(variant))
    result = L._run_fresh(root, script_path, env, "--chisq-csv", str(csv_path), "--description", "res",
                          "--resume", old)
    assert result.returncode != 0
    assert "used --config-variant" in result.stderr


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


@pytest.mark.parametrize("field", ["galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv",
                                   "galaxy.stellar_to_nuclear_disk_uv_ratio_scale"])
def test_explicit_research_variant_may_override_new_default_uv_priors(tmp_path, field):
    mapping = {"set": {field: .4}}
    path = tmp_path / "override_uv.json"
    path.write_text(json.dumps(mapping))
    cfg = joint.apply_config_variant(_build(tmp_path)[0], joint.load_config_variant(path))
    assert getattr(cfg.galaxy, field.split(".")[-1]) == pytest.approx(.4)
