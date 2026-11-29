"""--config-variant, --allow-missing-reference-chi2 and --xla-memory-saving (wrapper and launcher).

The options are off by default; the tests check that, when absent, the parsed arguments, the
built FitConfig, the generated fit command and the submission record are unchanged.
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


# ---------------------------------------------------------------- wrapper, default unchanged

def test_parse_args_without_the_options_adds_no_attributes(tmp_path):
    args = joint.parse_args(_common(tmp_path))
    for name in ("config_variant", "xla_memory_saving"):
        assert not hasattr(args, name)
    assert args.allow_missing_reference_chi2 is False  # pre-existing option, unchanged


def test_xla_flags_untouched_without_the_option(tmp_path, monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=1")
    calls = []
    monkeypatch.setattr(joint, "run_fit", lambda args: calls.append(os.environ["XLA_FLAGS"]))
    monkeypatch.setattr(sys, "argv", ["x", *_common(tmp_path), "--output-dir", str(tmp_path / "o"),
                                      "--fig-dir", str(tmp_path / "f")])
    joint.main()
    assert calls == ["--xla_force_host_platform_device_count=1"]
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--xla-memory-saving"])
    joint.main()
    assert calls[-1] == "--xla_force_host_platform_device_count=1 " + joint.XLA_MEMORY_SAVING_FLAG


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
     ({"mask_rest": [[3.0, 2.0]]}, "lo < hi"), ([1, 2], "JSON object")],
)
def test_load_config_variant_rejects_bad_files(tmp_path, variant, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(variant))
    with pytest.raises(ValueError, match=message):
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
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"nope": 1}))
    with pytest.raises(SystemExit):
        joint.parse_args([*_common(tmp_path), "--config-variant", str(bad)])
    (tmp_path / "old" / "all").mkdir(parents=True)
    with pytest.raises(SystemExit):
        joint.parse_args([*_common(tmp_path), "--config-variant", str(good), "--resume", str(tmp_path / "old/all")])
    with pytest.raises(SystemExit):
        joint.parse_args([*_common(tmp_path), "--xla-memory-saving", "--nproc", "2"])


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
        result = L._run_fresh(root, script_path, env, "--chisq-csv", str(csv_path), "--description", "cv")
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
        body = re.sub(r'^export QVC_SUBMISSION_PROVENANCE_B64=.*$', "", body, flags=re.M)
        out[tag] = ([c.replace(prefix, "PREFIX") for c in command], inputs, wrapper_args, body,
                    sorted(p.name.replace(prefix, "PREFIX") for p in (root / "hpc_scripts/submit/jaxqsofit").iterdir()))
    assert out["new"][0] == out["old"][0]
    assert out["new"][1] == out["old"][1]
    assert out["new"][2] == out["old"][2]
    assert out["new"][3] == out["old"][3]  # whole sbatch text apart from the run name and the provenance blob
    assert out["new"][4] == out["old"][4]


def test_launcher_forwards_a_frozen_variant_and_the_flags(tmp_path, monkeypatch):
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"comment": "x", "set": {"likelihood.spectrum_student_t_df": 30.0}}))
    root, script_path, result = _launch(tmp_path, "--config-variant", str(variant),
                                        "--allow-missing-reference-chi2", "--xla-memory-saving",
                                        "--fit-method", "optax")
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
