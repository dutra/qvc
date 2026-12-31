"""NUTS sampler for the latent-lf EIV Hubble fit: H0 reparametrization, Savage-Dickey, adapter."""

import os
import sys
from collections import OrderedDict

import numpy as np
import pytest

jax = pytest.importorskip("jax")
numpyro = pytest.importorskip("numpyro")

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_nuts as N  # noqa: E402
from qvc.hubble.hubble_likelihood import log_likelihood  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"


def _priors(model="FlatLambdaCDM", **kw):
    pri, labels, _ = get_model_params(model, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE, **kw)
    return OrderedDict((k, tuple(float(v) for v in pri[k])) for k in labels), labels


def test_nuts_cpu_settings_respect_affinity(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {3, 5}, raising=False)
    monkeypatch.setenv("NUM_CORES", "8")
    monkeypatch.setenv("QVC_NUTS_CHAINS", "2")
    monkeypatch.delenv("QVC_NUTS_THREADS_PER_CHAIN", raising=False)
    monkeypatch.setenv("QVC_NUTS_PARALLEL", "1")
    assert N.nuts_settings_from_env()["threads_per_chain"] == 1
    assert N._cpu_sets(2, 1) == [[3], [5]]
    monkeypatch.setenv("QVC_NUTS_PARALLEL", "0")
    assert N.nuts_settings_from_env()["threads_per_chain"] == 2
    assert N._cpu_sets(2, 2, parallel=False) == [[3, 5], [3, 5]]
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {3}, raising=False)
    assert N.nuts_settings_from_env()["threads_per_chain"] == 1
    assert N._cpu_sets(2, 1, parallel=False) == [[3], [3]]
    with pytest.raises(ValueError, match="2 concurrent chains"):
        N._cpu_sets(2, 1, parallel=True)
    with pytest.raises(ValueError, match="1 concurrent chains"):
        N._cpu_sets(2, 2, parallel=False)


def test_sequential_nuts_restores_affinity_on_chain_failure(monkeypatch):
    affinity = {3, 5}

    def set_affinity(pid, cpus):
        affinity.clear()
        affinity.update(cpus)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: affinity.copy(), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", set_affinity, raising=False)

    settings = N.nuts_settings_from_env()
    settings.update(chains=2, threads_per_chain=1, parallel=False, reparam_h0="0")
    calls = []

    def fail_second_chain(payload):
        calls.append(payload["cpus"])
        os.sched_setaffinity(0, payload["cpus"])
        if payload["chain"] == 1:
            raise RuntimeError("chain failed")

    monkeypatch.setattr(N, "run_one_chain", fail_second_chain)
    with pytest.raises(RuntimeError, match="chain failed"):
        N.run_nuts({"z": np.asarray([1.0])}, "FlatLambdaCDM", {}, [], settings=settings)
    assert calls == [[3], [3]]
    assert affinity == {3, 5}


def test_sampler_selection_default_is_dynesty(monkeypatch):
    from qvc.hubble.hubble_nss import sampler_class_from_env
    sentinel = object()
    monkeypatch.delenv(N.SAMPLER_ENV, raising=False)
    assert sampler_class_from_env(sentinel) is sentinel
    monkeypatch.setenv(N.SAMPLER_ENV, "nuts")
    assert sampler_class_from_env(sentinel) is N.NutsDynestyAdapter
    monkeypatch.setenv(N.SAMPLER_ENV, "bogus")
    with pytest.raises(ValueError):
        sampler_class_from_env(sentinel)


def test_h0_shift_is_exactly_absorbed_by_m0_and_tau0():
    data = _mock(n=800)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    lik = J.EivJaxLikelihood(static, "FlatwCDM")
    p = dict(TRUTH, H0=63.0, Om0=0.3, w0=-1.2)
    delta = 5 * np.log10(63.0 / 70.0)
    q = dict(p, H0=70.0, M0_agn=p["M0_agn"] - delta, eiv_tau0=p["eiv_tau0"] + p["eiv_tau_lum"] * delta)
    a, b = float(lik.loglike(p)), float(lik.loglike(q))
    assert abs(a - b) < 1e-8
    r = dict(p, H0=70.0)  # moving M0 alone is not enough
    assert abs(float(lik.loglike(dict(r, M0_agn=q["M0_agn"]))) - a) > 1e-3


def test_h0_width_matches_monte_carlo():
    priors, _ = _priors()
    rng = np.random.default_rng(2)
    h0 = rng.uniform(*priors["H0"], 400000)
    delta = 5 * np.log10(h0 / 70.0)
    for m0p, t0p, tl in [(-24.0, 0.1, -0.05), (-25.9, 0.0, 0.3), (-18.2, 1.95, -0.9), (-22.0, -2.1, 0.8)]:
        m0 = m0p + delta
        t0 = t0p - tl * delta
        ok = (m0 > priors["M0_agn"][0]) & (m0 < priors["M0_agn"][1]) & (t0 > priors["eiv_tau0"][0]) & (t0 < priors["eiv_tau0"][1])
        mc = 20.0 * ok.mean()
        w = float(np.exp(N.log_h0_width(m0p, t0p, tl, priors)))
        assert abs(w - mc) < 0.05 + 0.01 * mc, (m0p, t0p, tl, w, mc)


def test_reparametrized_prior_reproduces_the_dynesty_box_prior():
    """Prior-only NUTS run (log-likelihood 0) in the reparametrized space: M0, tau0, H0 must be uniform on their boxes."""
    from numpyro.infer import MCMC, NUTS

    priors, labels = _priors()
    model = N.build_numpyro_model(lambda p: 0.0, priors, labels, reparam_h0=True)
    mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=6000, num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0))
    sites = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    theta = N.to_original(sites, priors, labels, reparam_h0=True, rng=np.random.default_rng(0))
    from scipy.stats import kstest

    for lab in ("M0_agn", "eiv_tau0", "H0", "eiv_tau_lum"):
        x = theta[:, labels.index(lab)]
        lo, hi = priors[lab]
        assert x.min() > lo and x.max() < hi
        # thinned against autocorrelation
        assert kstest(x[::10], "uniform", args=(lo, hi - lo)).pvalue > 1e-3, lab


def test_uniform_prior_density_with_guard():
    bounds = {"w0": (-3.0, 1.0), "wa": (-3.0, 2.0)}
    lp, frac = N.uniform_prior_log_density({"w0": -1.0, "wa": 0.0}, bounds, N.early_de_guard_fn)
    assert abs(frac - 15.5 / 20.0) < 2e-3
    assert abs(lp - np.log(1 / 15.5)) < 3e-3
    lp0, _ = N.uniform_prior_log_density({"w0": -1.0, "wa": 0.0}, bounds)
    assert abs(lp0 - np.log(1 / 20.0)) < 1e-12


def test_savage_dickey_recovers_analytic_ratio():
    from scipy.stats import truncnorm

    rng = np.random.default_rng(5)
    # 1D: posterior N(-1.8, 0.7) truncated to the prior [-3, 1]; prior density 1/4
    a, b = (-3 + 1.8) / 0.7, (1 + 1.8) / 0.7
    x = truncnorm.rvs(a, b, loc=-1.8, scale=0.7, size=(4, 2000), random_state=rng)
    true = truncnorm.logpdf(-1.0, a, b, loc=-1.8, scale=0.7) - np.log(0.25)
    r = N.savage_dickey(x[:, :, None], ["w0"], {"w0": -1.0}, {"w0": (-3.0, 1.0)})
    assert abs(r["ln_B_nested_vs_full"] - true) < 4 * r["ln_B_nested_vs_full_err"] + 0.03
    assert abs(r["ln_B_nested_vs_full_logit_kde"] - true) < 0.1
    assert r["reliable"]
    # 2D with the point near nothing special; correlated Gaussian far from edges, prior box 4 x 5
    cov = np.array([[0.5, -0.3], [-0.3, 1.0]])
    mean = np.array([-1.5, 0.4])
    y = rng.multivariate_normal(mean, cov, size=8000).reshape(4, 2000, 2)
    from scipy.stats import multivariate_normal

    true2 = multivariate_normal(mean, cov).logpdf([-1.0, 0.0]) - np.log(1 / 20.0)
    r2 = N.savage_dickey(y, ["w0", "wa"], {"w0": -1.0, "wa": 0.0}, {"w0": (-3.0, 1.0), "wa": (-3.0, 2.0)})
    assert abs(r2["ln_B_nested_vs_full"] - true2) < 4 * r2["ln_B_nested_vs_full_err"] + 0.05


def test_adapter_runs_tiny_fit_and_feeds_the_dynesty_path(monkeypatch, tmp_path):
    """Tiny mock through the adapter exactly as hubble_fit builds it; equal-weight resampling as in hubble_fit."""
    from dynesty import utils as dyfunc

    data = _mock(n=400)
    data["z_err"] = np.zeros(400)
    priors, labels = _priors("FlatwCDM")
    for k, v in dict(QVC_NUTS_CHAINS="2", QVC_NUTS_WARMUP="150", QVC_NUTS_SAMPLES="100", QVC_NUTS_PARALLEL="0",
                     QVC_NUTS_INIT_DRAWS="16", QVC_NUTS_INIT_OPT="1", QVC_NUTS_THREADS_PER_CHAIN="1",
                     QVC_NUTS_OUTPUT_DIR=str(tmp_path)).items():
        monkeypatch.setenv(k, v)
    logl_kwargs = dict(
        agn_data=data, agn_calibrators_data=None, pantheon_data=None, _sna_L=None, _sna_Lower=None,
        _sna_LogdetCov=None, cosmo_model="FlatwCDM", z_pivot_agn=None, agn_pivot_context=_pivot_context(),
        completeness_params=None, only_sna=False, only_agn=True, prior_profile=PROFILE, early_de_guard=True,
        eiv_mode="latent-lf", eiv_free_error_scale=False,
    )
    s = N.NutsDynestyAdapter(log_likelihood, None, len(labels), logl_kwargs=logl_kwargs,
                             ptform_kwargs=dict(priors=priors, model_labels=labels),
                             rstate=np.random.default_rng(1), blob=False)
    original_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    res = s.run_nested(dlogz_init=0.01)
    if original_affinity is not None:
        assert os.sched_getaffinity(0) == original_affinity
    assert res.samples.shape == (200, len(labels))
    assert np.argmax(res.logl) == 0
    weights = np.exp(res.logwt - res.logz[-1])
    flat_idx = dyfunc.resample_equal(np.arange(weights.size), weights, rstate=np.random.default_rng(2))
    assert np.array_equal(np.sort(flat_idx), np.arange(200))
    assert np.isnan(s.evidence_override[0])
    lo = np.array([priors[k][0] for k in labels])
    hi = np.array([priors[k][1] for k in labels])
    assert np.all((res.samples > lo) & (res.samples < hi))
    assert "LCDM_vs_wCDM" in s.summary["savage_dickey"]
    assert max(abs(d) for d in s.summary["numpy_minus_jax_logl_checks"]) < 1e-3
    assert (tmp_path / "nuts_summary_FlatwCDM.json").exists()
    with pytest.raises(ValueError):
        N.NutsDynestyAdapter(log_likelihood, None, len(labels), logl_kwargs=logl_kwargs,
                             ptform_kwargs=dict(priors=priors, model_labels=labels), blob=True)


def test_nuts_checkpoint_preserves_chains_without_evidence(monkeypatch, tmp_path):
    from test_hubble_nss import _run_pipeline, _as_str
    from qvc.hubble import hubble_fit
    from qvc.hubble.hubble_utils import load_chains

    monkeypatch.setattr(hubble_fit, "num_cores", 1)
    for name, value in dict(QVC_HUBBLE_SAMPLER="nuts", QVC_HUBBLE_BLOBS="recompute",
                            QVC_NUTS_CHAINS="2", QVC_NUTS_WARMUP="8", QVC_NUTS_SAMPLES="10",
                            QVC_NUTS_MAX_TREE_DEPTH="3", QVC_NUTS_PARALLEL="0",
                            QVC_NUTS_THREADS_PER_CHAIN="1",
                            QVC_NUTS_INIT_DRAWS="8", QVC_NUTS_INIT_OPT="1").items():
        monkeypatch.setenv(name, value)
    original_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    try:
        if original_affinity is not None:
            os.sched_setaffinity(0, {min(original_affinity)})
        df, result = _run_pipeline(monkeypatch, tmp_path)
        if original_affinity is not None:
            assert os.sched_getaffinity(0) == {min(original_affinity)}
    finally:
        if original_affinity is not None:
            os.sched_setaffinity(0, original_affinity)
    assert np.isnan(result[4]) and np.isnan(result[5])
    path, = (tmp_path / "results").rglob("*.h5")
    saved = load_chains(str(path))
    assert _as_str(saved["sampler"]) == "nuts"
    assert np.isnan(saved["logZ"]) and np.isnan(saved["logZerr"])
    assert saved["nuts_chain_samples"].shape[:2] == (2, 10)
    assert saved["nuts_chain_diverging"].shape == (2, 10)
    assert saved["dmi_posterior_median"].shape == (len(df),)


def test_nuts_selection_matches_numpy_quadrature(tmp_path, monkeypatch):
    from test_eiv_selection import _table, _kw
    from qvc.hubble import hubble_eiv_lf as E

    data = _mock(n=20, seed=17)
    data["z_err"] = np.zeros(20)
    monkeypatch.setattr(E, "EIV_SELECTION_TABLE", str(_table(tmp_path / "sel.npz", data["object_id"])))
    monkeypatch.setattr(E, "EIV_SELECTION_QUAD", "plain")
    p = dict(TRUTH, H0=72., Om0=.31)
    lik = N._build_likelihood(dict(static=J.eiv_static_inputs(data, _pivot_context().values),
                                   cosmo_model="FlatLambdaCDM", early_de_guard=False,
                                   selection=E._selection_for(data)))
    kw = _kw(data, p)
    expected, _ = E.eiv_lf_agn_loglike(p, data, **kw)
    terms, valid = lik.per_object_from_distances(p, kw["mu_cosmo"], kw["sigma_lens"], kw["sigma_mu_z"])
    assert valid and float(terms.sum()) == pytest.approx(expected, abs=1e-9)
