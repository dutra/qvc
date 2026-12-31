"""Optional nested slice sampler (QVC_HUBBLE_SAMPLER=nss): selection, prior, scope, toy evidence, pipeline run."""

import json
import os
import sys
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from qvc.hubble import hubble_nss as N  # noqa: E402

_SAMPLER_ENVS = [k for k in os.environ if k.startswith("QVC_NSS_")] + [N.SAMPLER_ENV, N.PRECISION_ENV]


def _as_str(value):
    v = np.asarray(value).reshape(()).item()
    return v.decode() if isinstance(v, bytes) else str(v)


def _blackjax_nss_or_skip():
    try:
        N.import_blackjax()
    except ImportError as exc:
        pytest.skip(f"BlackJAX with nested slice sampling (>= 1.6) is not installed: {exc}")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in _SAMPLER_ENVS:
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------
# Selection and settings
# ---------------------------------------------------------------------------
def test_unset_selects_dynesty_unchanged(monkeypatch):
    sentinel = object()
    assert N.sampler_class_from_env(sentinel) is sentinel
    for value in ("", "dynesty", " Dynesty "):
        monkeypatch.setenv(N.SAMPLER_ENV, value)
        assert N.sampler_class_from_env(sentinel) is sentinel
    monkeypatch.setenv(N.SAMPLER_ENV, "nss")
    assert N.sampler_class_from_env(sentinel) is N.NssDynestyAdapter
    monkeypatch.setenv(N.SAMPLER_ENV, "unknown")
    with pytest.raises(ValueError):
        N.sampler_class_from_env(sentinel)


def test_settings_and_precision_from_env(monkeypatch):
    s = N.nss_settings_from_env()
    assert s["precision"] == "float64" and s["nlive"] == 500 and s["dlogz"] == 0.01
    r = N.resolve_settings(s, ndim_sampled=11)
    assert r["num_delete"] == 250 and r["inner_steps"] == 22
    assert N.resolve_settings(s, ndim_sampled=1)["inner_steps"] == 5
    monkeypatch.setenv(N.PRECISION_ENV, "mixed")
    monkeypatch.setenv("QVC_NSS_NLIVE", "64")
    monkeypatch.setenv("QVC_NSS_NDELETE", "8")
    monkeypatch.setenv("QVC_NSS_INNER_STEPS", "3")
    monkeypatch.setenv("QVC_NSS_SEED", "7")
    s = N.resolve_settings(N.nss_settings_from_env(), ndim_sampled=4)
    assert (s["precision"], s["nlive"], s["num_delete"], s["inner_steps"], s["seed"]) == ("mixed", 64, 8, 3, 7)
    for name, bad in ((N.PRECISION_ENV, "float32"), ("QVC_NSS_DEVICE", "tpu"), ("QVC_NSS_REPARAM_H0", "yes")):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError):
            N.nss_settings_from_env()
        monkeypatch.delenv(name)
    monkeypatch.setenv("QVC_NSS_NDELETE", "64")
    with pytest.raises(ValueError):
        N.resolve_settings(N.nss_settings_from_env(), ndim_sampled=4)


# ---------------------------------------------------------------------------
# Scope: everything but AGN-only latent-lf stops with an error
# ---------------------------------------------------------------------------
def _ok_kwargs():
    return dict(only_agn=True, only_sna=False, eiv_mode="latent-lf", cosmo_model="FlatLambdaCDM",
                agn_data={"z": np.ones(3)}, agn_pivot_context=object(), agn_calibrators_data=None,
                light_curve_uncertainty_mode="covariance")


@pytest.mark.parametrize("change", [
    {"only_agn": False},
    {"only_sna": True},
    {"eiv_mode": "none"},
    {"agn_calibrators_data": {"z": np.ones(2)}},
    {"cosmo_model": "FlatwpwaCDM"},
    {"use_redshift_mean_term": True},
    {"use_alpha_lambda_term": True},
    {"use_eta_sigma_term": True},
    {"use_redshift_log_f_term": True},
    {"use_f_agn_psf_2500_sigmoid_term": True},
    {"use_f_agn_psf_2500_flux_fraction_term": True},
    {"light_curve_uncertainty_mode": "posterior-draws"},
])
def test_unsupported_configurations_are_rejected(change):
    kw = dict(_ok_kwargs(), **change)
    labels = ["M0_agn", "H0"]
    with pytest.raises(NotImplementedError):
        N.NssDynestyAdapter(None, None, 2, logl_kwargs=kw,
                            ptform_kwargs={"priors": {"M0_agn": (-26, -18), "H0": (60, 80)}, "model_labels": labels})


def test_supported_configuration_and_default_eiv_mode_are_accepted():
    kw = _ok_kwargs()
    kw.pop("eiv_mode")  # log_likelihood's default for AGN data is latent-lf
    pt = {"priors": {"M0_agn": (-26, -18), "H0": (60, 80)}, "model_labels": ["M0_agn", "H0"]}
    adapter = N.NssDynestyAdapter(None, None, 2, logl_kwargs=kw, ptform_kwargs=pt)
    with pytest.raises(NotImplementedError):  # dynesty warm starts are not supported
        adapter.run_nested(live_points=np.zeros((5, 2)))
    with pytest.raises(ValueError):
        N.NssDynestyAdapter(None, None, 3, logl_kwargs=kw, ptform_kwargs=pt)


# ---------------------------------------------------------------------------
# Prior: dynesty box, fixed parameters, H0 reparametrization
# ---------------------------------------------------------------------------
PRIORS = OrderedDict([
    ("M0_agn", (-26.0, -18.0)),
    ("alpha_agn", (-20.0, 20.0)),
    ("H0", (60.0, 80.0)),
    ("Om0", (0.0, 1.0)),
    ("eiv_tau0", (-2.0, 2.0)),
    ("eiv_tau_lum", (-1.0, 1.0)),
])


def test_sampled_space_round_trip_and_fixed_parameters():
    pri = OrderedDict(PRIORS, H0=(70.0, 70.0))
    sp = N.SampledSpace(pri, list(pri), reparam_h0=False)
    assert "H0" not in sp.names and sp.fixed == {"H0": 70.0} and sp.ndim == 5
    rng = np.random.default_rng(0)
    u = sp.draw_prior_unit(rng, 1000)
    assert np.all((u >= 0) & (u <= 1))
    theta = sp.original_from_unit(u, rng)
    assert np.all(theta[:, list(pri).index("H0")] == 70.0)
    np.testing.assert_allclose(sp.unit_from_original(theta), u, atol=1e-12)
    with pytest.raises(ValueError):
        N.SampledSpace(pri, list(pri), reparam_h0=True)


def test_reparametrized_prior_reproduces_the_dynesty_box():
    """Box draws mapped to the cube, and mapped back with H0 from its conditional, keep uniform box marginals."""
    sp = N.SampledSpace(PRIORS, list(PRIORS), reparam_h0=True)
    assert sp.names == ["M0_agn_h70", "alpha_agn", "Om0", "eiv_tau0_h70", "eiv_tau_lum"]
    rng = np.random.default_rng(1)
    u = sp.draw_prior_unit(rng, 200000)
    assert np.all((u >= 0) & (u <= 1))
    back = sp.original_from_unit(u, rng)
    for j, (lo, hi) in enumerate(PRIORS.values()):
        x = (back[:, j] - lo) / (hi - lo)
        assert np.all((x >= 0) & (x <= 1))
        # uniform marginals: mean 1/2 and variance 1/12
        assert abs(x.mean() - 0.5) < 0.005 and abs(x.var() - 1 / 12) < 0.002
    # the cube prior density (ln w) is finite at every mapped prior draw
    import jax.numpy as jnp

    lp = np.array([float(sp.log_prior(jnp.asarray(x))) for x in u[:500]])
    assert np.all(np.isfinite(lp))


# ---------------------------------------------------------------------------
# Toy evidence in the same box structure (needs BlackJAX)
# ---------------------------------------------------------------------------
CENTRE = {"M0p": -25.9, "alpha_agn": 3.0, "Om0": 0.35, "tau0p": 1.8, "eiv_tau_lum": 0.4}
SD = {"M0p": 0.08, "alpha_agn": 0.5, "Om0": 0.05, "tau0p": 0.1, "eiv_tau_lum": 0.1}


def _toy_loglike_params(p):
    """Gaussian in (M0', tau0', alpha, Om0, tau_L) with M0' = M0 - delta(H0), tau0' = tau0 + tau_L delta(H0)."""
    import jax.numpy as jnp

    delta = 5.0 * jnp.log10(p["H0"] / N.H0_REF)
    x = {"M0p": p["M0_agn"] - delta, "tau0p": p["eiv_tau0"] + p["eiv_tau_lum"] * delta,
         "alpha_agn": p["alpha_agn"], "Om0": p["Om0"], "eiv_tau_lum": p["eiv_tau_lum"]}
    out = 0.0
    for k, c in CENTRE.items():
        out = out - 0.5 * ((x[k] - c) / SD[k]) ** 2 - jnp.log(SD[k] * jnp.sqrt(2 * jnp.pi))
    return out


def _toy_truth(n=2_000_000):
    """ln Z = ln E_G[w(M0', tau0', tau_L)] - ln V (V: box volume); w cuts the Gaussian at the M0 and tau0 edges."""
    rng = np.random.default_rng(11)
    x = {k: CENTRE[k] + SD[k] * rng.standard_normal(n) for k in CENTRE}
    lw = N.log_h0_width(x["M0p"], x["tau0p"], x["eiv_tau_lum"], PRIORS)
    inside = (np.abs(x["alpha_agn"]) < 20) & (x["Om0"] > 0) & (x["Om0"] < 1) & (np.abs(x["eiv_tau_lum"]) < 1)
    w = np.where(inside & np.isfinite(lw), np.exp(lw), 0.0)
    log_v = float(sum(np.log(hi - lo) for lo, hi in PRIORS.values()))
    return float(np.log(w.mean()) - log_v), float(w.std() / w.mean() / np.sqrt(n))


@pytest.mark.parametrize("reparam", [True, False])
def test_toy_evidence_is_recovered(reparam):
    _blackjax_nss_or_skip()
    truth, truth_err = _toy_truth()
    assert truth_err < 0.01
    sp = N.SampledSpace(PRIORS, list(PRIORS), reparam_h0=reparam)
    s = N.resolve_settings(dict(N.nss_settings_from_env(), nlive=300, num_delete=60, seed=4), sp.ndim)
    rng = np.random.default_rng(4)
    run = N.run_nested_slice(sp.cube_loglike(_toy_loglike_params), sp.log_prior, sp.draw_prior_unit(rng, s["nlive"]),
                             num_delete=s["num_delete"], inner_steps=s["inner_steps"], dlogz=s["dlogz"],
                             seed=s["seed"], volume_samples=200, log_every=0)
    assert run["status"] == "converged"
    assert 0.05 < run["lnZ_err"] < 0.5
    assert abs(run["lnZ"] - truth) < 4.0 * run["lnZ_err"], (run["lnZ"], truth, run["lnZ_err"])
    # posterior: the Gaussian in the sampled combinations, and H0 inside its box
    theta = sp.original_from_unit(run["positions"], rng)
    uniq, counts, ess = N.posterior_resample(run["mean_log_weight"], 4000, rng)
    post = np.repeat(theta[uniq], counts, axis=0)
    lab = list(PRIORS)
    assert ess > 300
    assert abs(post[:, lab.index("alpha_agn")].mean() - CENTRE["alpha_agn"]) < 0.1
    delta = 5 * np.log10(post[:, lab.index("H0")] / N.H0_REF)
    m0p = post[:, lab.index("M0_agn")] - delta
    assert abs(np.median(m0p) - CENTRE["M0p"]) < 0.1
    h0 = post[:, lab.index("H0")]
    assert h0.min() >= 60.0 and h0.max() <= 80.0


# ---------------------------------------------------------------------------
# hubble_fit.run_mcmc_pipeline on a tiny synthetic AGN-only latent-lf sample
# ---------------------------------------------------------------------------
def _run_pipeline(monkeypatch, tmp_path, n_agn=40, **extra):
    from test_hubble_eiv_lf import _quadratic_table
    from test_hubble_fit_smoke import _agn_pivot_context, _make_fake_agn_sample, _make_fake_pantheon_sample

    from qvc.hubble import hubble_eiv_lf as E
    from qvc.hubble import hubble_fit

    df = _make_fake_agn_sample(n_agn=n_agn)
    table, u0, du, _ = _quadratic_table(2)

    def fake_lf_table(z, **_):
        return {E.EIV_LNPSI_COL: table.astype(np.float32), E.EIV_Z0_COL: 0.0, E.EIV_DZ_COL: 5.0,
                E.EIV_U0_COL: u0, E.EIV_DU_COL: du}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hubble_fit, "get_qvc_result_dir", lambda: Path.cwd() / "results")
    monkeypatch.setattr(hubble_fit, "build_eiv_lf_table", fake_lf_table)
    # no worker pool: the stubbed completeness function below cannot be pickled (serial numpy evaluations)
    monkeypatch.setattr(hubble_fit.multiprocessing, "get_context",
                        lambda *a: SimpleNamespace(Pool=lambda **k: nullcontext(None)))
    monkeypatch.setattr(
        hubble_fit,
        "get_completeness_function_2d",
        lambda df_arg, *args, **kwargs: (
            lambda magnitude, redshift: np.ones(np.broadcast_shapes(np.shape(magnitude), np.shape(redshift))),
            np.array([19.0, 20.0]), np.array([0.5, 1.0]), 0.5, 0.1, 0.0,
        ),
    )
    out = hubble_fit.run_mcmc_pipeline(
        df_agn=df, df_agn_all=df.copy(), df_pantheon=_make_fake_pantheon_sample(), _sna_L=None, _sna_Lower=True,
        _sna_LogdetCov=None, agn_pivot_context=_agn_pivot_context(df, (0.44, 3.16)), cosmo_model="FlatLambdaCDM",
        completeness=True, plot_completeness=False, use_full_cov=False, speed="fastest", prefix="nss_unit",
        prior_profile="centered_lcdm", completeness_sim_file="dummy_completeness.h5", df_agn_completeness=df,
        only_agn=True, eiv_mode="latent-lf", rng_seed=1, **extra,
    )
    return df, out


def test_unset_sampler_builds_dynesty_with_unchanged_arguments(monkeypatch, tmp_path):
    from qvc.hubble import hubble_fit
    from qvc.hubble.hubble_likelihood import log_likelihood

    calls = []

    class Reached(Exception):
        pass

    def recorder(*args, **kwargs):
        calls.append((args, kwargs))
        raise Reached

    monkeypatch.setattr(hubble_fit, "DynamicNestedSampler", recorder)
    with pytest.raises(Reached):
        _run_pipeline(monkeypatch, tmp_path)
    (args, kwargs), = calls
    ndim = len(kwargs["ptform_kwargs"]["model_labels"])
    # dynesty gets the compact-blob wrapper of the numpy likelihood, as on preview
    assert isinstance(args[0], hubble_fit._CompactBlobLoglike) and args[0].func is log_likelihood
    assert args[1:] == (hubble_fit.prior_transform_dynesty, ndim)
    assert set(kwargs) == {"logl_kwargs", "ptform_kwargs", "update_interval", "bound", "sample", "pool",
                           "queue_size", "rstate", "blob"}
    assert (kwargs["update_interval"], kwargs["bound"], kwargs["sample"], kwargs["blob"]) == (
        10 * ndim, "multi", "rwalk", True)
    assert kwargs["queue_size"] == hubble_fit.num_cores and kwargs["pool"] is None
    assert kwargs["logl_kwargs"]["eiv_mode"] == "latent-lf" and kwargs["logl_kwargs"]["only_agn"] is True


# ---------------------------------------------------------------------------
# End to end through hubble_fit.run_mcmc_pipeline on a tiny synthetic sample (needs BlackJAX)
# ---------------------------------------------------------------------------
def test_run_mcmc_pipeline_with_nss_writes_checkpoint(monkeypatch, tmp_path):
    _blackjax_nss_or_skip()
    from qvc.hubble.hubble_utils import load_chains

    monkeypatch.setenv(N.SAMPLER_ENV, "nss")
    for k, v in {"QVC_NSS_NLIVE": "60", "QVC_NSS_NDELETE": "20", "QVC_NSS_SEED": "5",
                 "QVC_NSS_POSTERIOR_DRAWS": "100", "QVC_NSS_DEVICE": "cpu"}.items():
        monkeypatch.setenv(k, v)
    df, out = _run_pipeline(monkeypatch, tmp_path)
    flat_samples, model_labels, logz, logzerr = out[0], out[1], out[4], out[5]
    assert np.isfinite(logz) and 0.0 < logzerr < 2.0
    assert flat_samples.ndim == 2 and flat_samples.shape[1] == len(model_labels)
    files = list((tmp_path / "results").rglob("*.h5"))
    assert len(files) == 1
    r = load_chains(str(files[0]))
    assert r["logZ"] == pytest.approx(logz) and r["logZerr"] == pytest.approx(logzerr)
    assert _as_str(r["sampler"]) == "nss"
    summary = json.loads(_as_str(r["nss_summary_json"]))
    assert summary["status"] == "converged" and summary["reparam_h0"] is True
    assert summary["numpy_minus_jax_logl_max_abs"] < 0.05
    assert np.asarray(r["dmi_posterior_median"]).shape == (len(df),)
    assert np.asarray(r["eiv_hyper_samples"]).shape[0] == flat_samples.shape[0]
    # the checkpoint resumes like a dynesty one
    _, again = _run_pipeline(monkeypatch, tmp_path, resume=str(files[0]))
    assert again[4] == pytest.approx(logz) and np.array_equal(again[0], flat_samples)


def test_max_steps_stop_is_an_error_unless_allowed(monkeypatch, tmp_path):
    _blackjax_nss_or_skip()
    from qvc.hubble.hubble_utils import load_chains

    monkeypatch.setenv(N.SAMPLER_ENV, "nss")
    for k, v in {"QVC_NSS_NLIVE": "60", "QVC_NSS_NDELETE": "20", "QVC_NSS_SEED": "5", "QVC_NSS_MAX_STEPS": "3",
                 "QVC_NSS_POSTERIOR_DRAWS": "50", "QVC_NSS_DEVICE": "cpu"}.items():
        monkeypatch.setenv(k, v)
    (tmp_path / "strict").mkdir()
    with pytest.raises(RuntimeError, match="QVC_NSS_ALLOW_MAX_STEPS"):
        _run_pipeline(monkeypatch, tmp_path / "strict")
    monkeypatch.setenv("QVC_NSS_ALLOW_MAX_STEPS", "1")
    (tmp_path / "allowed").mkdir()
    _run_pipeline(monkeypatch, tmp_path / "allowed")
    files = list((tmp_path / "allowed" / "results").rglob("*.h5"))
    r = load_chains(str(files[0]))
    assert bool(np.asarray(r["logZ_is_approximate"]).reshape(()).item()) is True
    assert bool(np.asarray(r["nss_converged"]).reshape(()).item()) is False
    assert json.loads(_as_str(r["nss_summary_json"]))["status"] == "stopped_at_max_steps"


# ---------------------------------------------------------------------------
# Two-pass sigma clipping: the warm second pass is refused before anything runs
# ---------------------------------------------------------------------------
def test_check_sigma_clip_second_pass():
    N.check_sigma_clip_second_pass(True, "warm", environ={})  # dynesty: no effect
    env = {N.SAMPLER_ENV: "nss"}
    N.check_sigma_clip_second_pass(True, "fresh", environ=env)
    N.check_sigma_clip_second_pass(False, "warm", environ=env)
    with pytest.raises(NotImplementedError, match="--sigma_clip_second_pass_mode fresh.*--disable_sigma_clip_pass"):
        N.check_sigma_clip_second_pass(True, "warm", environ=env)


@pytest.mark.parametrize("sampler,options,refused", [
    ("nss", {}, True),  # CLI defaults: two passes, warm second pass
    ("nss", {"sigma_clip_second_pass_mode": "fresh"}, False),
    ("nss", {"disable_sigma_clip_pass": True}, False),
    ("", {}, False),  # dynesty
])
def test_run_single_refuses_nss_warm_second_pass_before_any_fit(monkeypatch, tmp_path, sampler, options, refused):
    from test_hubble_fit_smoke import _make_fake_agn_sample, _make_fake_pantheon_sample

    from qvc.hubble import hubble_fit

    monkeypatch.setenv(N.SAMPLER_ENV, sampler)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hubble_fit, "get_qvc_result_dir", lambda: Path.cwd() / "results")
    calls = []

    class Reached(Exception):
        pass

    def first_fit(*args, **kwargs):
        calls.append(kwargs)
        raise Reached

    monkeypatch.setattr(hubble_fit, "run_mcmc_pipeline", first_fit)
    monkeypatch.setattr(hubble_fit, "generate_fresh_completeness_sim_file", first_fit)
    df = _make_fake_agn_sample(n_agn=12)
    kwargs = dict(df_agn=df, df_agn_all=df.copy(), df_pantheon=_make_fake_pantheon_sample(), _sna_L=None,
                  _sna_Lower=True, _sna_LogdetCov=None, cosmo_model="FlatLambdaCDM", completeness=False,
                  use_full_cov=False, only_agn=True, speed="fastest", z_range=(0.44, 3.16), prefix="unit",
                  eiv_mode="none", **options)
    if refused:
        with pytest.raises(NotImplementedError, match="--disable_sigma_clip_pass"):
            hubble_fit.run_single(**kwargs)
        assert calls == []
    else:
        with pytest.raises(Reached):
            hubble_fit.run_single(**kwargs)
        assert len(calls) == 1 and calls[0].get("warm_start_flat_samples") is None
