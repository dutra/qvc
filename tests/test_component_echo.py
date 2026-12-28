"""Spectrally weighted line, Fe II and Balmer-continuum echoes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density
from scipy.linalg import expm

from qvc.light_curve import fit_light_curves as fit
from qvc.light_curve import multiband_fit_utils as utils
from qvc.light_curve.multiband_model_shared_latent_blr import (
    SharedLatentDiskBLRQS,
    shared_echo_kernel_kwargs,
)

jax.config.update("jax_enable_x64", True)

BASE = dict(
    tau_fast=jnp.array([15.0]),
    tau_slow=jnp.array([180.0]),
    lag_disk=jnp.array([2.0, 4.0]),
    lag_blr=jnp.array([30.0, 70.0]),
    amp_cont=jnp.array([0.10, 0.08]),
    amp_blr=jnp.array([0.03, 0.02]),
    disk_order=4,
    blr_order=3,
)
ECHOES = dict(
    lag_feii=jnp.array([80.0]),
    lag_bc=jnp.array([15.0]),
    amp_feii=jnp.array([0.004, 0.012]),
    amp_bc=jnp.array([0.02, 0.0]),
)
FRACTIONS = {
    "f_cont_psf_g": 0.6, "f_line_psf_g": 0.15, "f_feii_psf_g": 0.05, "f_bc_psf_g": 0.12,
    "f_AGN_psf_g": 0.95, "f_broad_psf_g": 0.12, "f_narrow_psf_g": 0.03,
    "f_cont_psf_i": 0.5, "f_line_psf_i": 0.10, "f_feii_psf_i": 0.08, "f_bc_psf_i": 0.0,
    "f_AGN_psf_i": 0.80, "f_broad_psf_i": 0.08, "f_narrow_psf_i": 0.02,
}


def _pairs():
    times = [0.0, 3.0, 10.0, 40.0, 95.0]
    return [((t1, b1), (t2, b2)) for t1 in times for t2 in times for b1 in (0, 1) for b2 in (0, 1)]


def test_zero_amplitude_echoes_leave_covariance_unchanged():
    plain = SharedLatentDiskBLRQS(**BASE)
    silent = SharedLatentDiskBLRQS(
        **BASE, **{**ECHOES, "amp_feii": jnp.zeros(2), "amp_bc": jnp.zeros(2)}
    )
    for X1, X2 in _pairs():
        np.testing.assert_allclose(
            float(silent.evaluate(X1, X2)), float(plain.evaluate(X1, X2)), rtol=1e-10, atol=1e-14
        )
    np.testing.assert_allclose(silent.stationary_rms(), plain.stationary_rms(), rtol=1e-10)


def test_echo_kernel_adds_two_shared_chains_and_solves_lyapunov():
    kernel = SharedLatentDiskBLRQS(**BASE, **ECHOES)
    expected = 2 + 2 * BASE["disk_order"] + 2 * BASE["blr_order"] + 2 * BASE["blr_order"]
    A = np.asarray(kernel.design_matrix())
    assert A.shape == (expected, expected)
    P = np.asarray(kernel.stationary_covariance())
    base = kernel._base()
    A0, P0 = np.asarray(base.design_matrix()), np.asarray(base.stationary_covariance())
    Q = np.zeros_like(P)
    Q[:2, :2] = -(A0 @ P0 + P0 @ A0.T)
    np.testing.assert_allclose(A @ P + P @ A.T + Q, 0.0, atol=2e-8)
    analytic = np.asarray(kernel.transition_matrix((1.0, 0), (8.5, 1)))
    np.testing.assert_allclose(analytic, expm(A * 7.5), rtol=2e-6, atol=2e-7)


def test_echo_loadings_are_stationary_rms_normalized():
    kernel = SharedLatentDiskBLRQS(**BASE, **ECHOES)
    P = np.asarray(kernel.stationary_covariance())
    slices, _ = kernel._chain_slices()
    for band in range(2):
        h = np.asarray(kernel.observation_model((0.0, band)))
        for offset, amp in enumerate((ECHOES["amp_feii"], ECHOES["amp_bc"])):
            endpoint = slices[4 + offset].stop - 1
            rms = h[endpoint] * np.sqrt(P[endpoint, endpoint])
            np.testing.assert_allclose(rms, np.asarray(amp)[band], rtol=2e-6, atol=1e-14)


def test_echo_only_band_has_the_echo_rms():
    tiny = dict(BASE, amp_cont=jnp.full(2, 1e-9), amp_blr=jnp.full(2, 1e-9))
    kernel = SharedLatentDiskBLRQS(**tiny, **ECHOES)
    # Band 1 has no Balmer continuum, so its RMS is the Fe II echo alone.
    np.testing.assert_allclose(
        kernel.stationary_rms()[1], float(ECHOES["amp_feii"][1]), rtol=1e-6
    )


def test_quasiseparable_covariance_matches_pairwise_kernel():
    kernel = SharedLatentDiskBLRQS(**BASE, **ECHOES)
    t = jnp.array([0.0, 2.0, 2.0, 9.0, 30.0, 31.0, 77.0])
    b = jnp.array([0, 0, 1, 1, 0, 1, 0])
    dense = np.asarray(kernel.to_symm_qsm((t, b)).to_dense())
    pairwise = np.array(
        [[float(kernel.evaluate((ti, bi), (tj, bj))) for tj, bj in zip(t, b)] for ti, bi in zip(t, b)]
    )
    np.testing.assert_allclose(dense, pairwise, rtol=1e-8, atol=1e-14)


def test_fe_ii_echo_peaks_near_its_lag():
    tiny = dict(BASE, amp_cont=jnp.array([0.1, 1e-9]), amp_blr=jnp.full(2, 1e-9))
    echoes = dict(ECHOES, amp_bc=jnp.zeros(2))
    kernel = SharedLatentDiskBLRQS(**tiny, **echoes)
    lags = np.linspace(0.0, 200.0, 201)
    cross = [float(kernel.evaluate((0.0, 0), (lag, 1))) for lag in lags]
    peak = lags[int(np.argmax(cross))]
    # An order-3 Erlang chain with mean lag 80 peaks before 80 and well after 0.
    assert 30.0 < peak < 80.0


@pytest.mark.parametrize("normalization,denominators", [
    ("total", {"g": 1.0, "i": 1.0}),
    ("agn", {"g": 0.95, "i": 0.80}),
    ("continuum", {"g": 0.6, "i": 0.5}),
])
def test_component_echo_weights_divide_by_the_light_curve_normalization(normalization, denominators):
    weights = fit.component_echo_weights(FRACTIONS, ("g", "i"), normalization=normalization)
    for name in fit.COMPONENT_ECHO_NAMES:
        component = "broad" if name == "line" else name
        expected = [FRACTIONS[f"f_{component}_psf_{band}"] / denominators[band] for band in ("g", "i")]
        np.testing.assert_allclose(weights[name], expected)


def test_pure_narrow_lines_are_steady_and_total_line_is_never_a_fallback():
    data = dict(FRACTIONS, f_broad_psf_g=0., f_narrow_psf_g=FRACTIONS["f_line_psf_g"])
    w = fit.component_echo_weights(data, ("g",))
    assert w["line"][0] == 0.
    assert w["feii"][0] == FRACTIONS["f_feii_psf_g"]
    del data["f_broad_psf_g"]
    with pytest.raises(ValueError, match="f_broad_psf_g"):
        fit.component_echo_weights(data, ("g",))


def test_component_echo_weights_reject_missing_fractions():
    source = {k: v for k, v in FRACTIONS.items() if k != "f_feii_psf_i"}
    with pytest.raises(ValueError, match="f_feii_psf_i"):
        fit.component_echo_weights(source, ("g", "i"), normalization="continuum")
    with pytest.raises(ValueError, match="normalization"):
        fit.component_echo_weights(FRACTIONS, ("g", "i"), normalization="host")


def _object():
    X = (jnp.array([0., 1., 3., 5., 8., 13., 21., 34.]), jnp.array([0, 1, 0, 1, 0, 1, 0, 1]))
    y = jnp.array([.01, -.02, .03, .02, -.01, .01, .02, -.01])
    bands = ("g", "i")
    obj = dict(
        object_id="echo-test",
        X=X,
        y=y,
        yerr=jnp.full(len(y), .03),
        survey_idx=np.zeros(len(y), dtype=int),
        z=1.0,
        bands=bands,
        clean_bands=bands,
        mags_means=np.array([20.0, 20.0]),
        log_jitter_active_mask=np.ones((2, 3), bool),
        survey_offset_active_mask=np.zeros((2, 3), bool),
        survey_names=("sdss", "ps1", "ztf"),
        **FRACTIONS,
    )
    lam = jnp.array([utils.lambda_pivot[b] / 2 for b in bands])
    return obj, lam


def _build(normalization="continuum", **kwargs):
    obj, lam = _object()
    model = fit.build_single_object_model_mag_flux_linearized(
        obj, lam, None, shared_latent=True, disk_order=1, erlang_order=1,
        disable_linear_trend=True, component_echo_normalization=normalization, **kwargs,
    )
    return model, obj, lam


def test_no_broad_component_gives_exactly_zero_line_amplitude():
    obj, lam = _object()
    obj.update(f_broad_psf_g=0., f_narrow_psf_g=obj["f_line_psf_g"])
    model = fit.build_single_object_model_mag_flux_linearized(
        obj, lam, None, shared_latent=True, disk_order=1, erlang_order=1,
        disable_linear_trend=True, component_echo_normalization="total",
    )
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(3))).get_trace()
    log_amp = np.asarray(sites["dlog_amp_blr"]["value"])
    assert np.isfinite(log_amp).all()
    assert np.exp(log_amp[0]) == 0 and np.exp(log_amp[1]) > 0


def test_component_echo_model_builds_amplitudes_from_spectral_weights():
    model, obj, _lam = _build()
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(3))).get_trace()
    value = lambda name: np.asarray(sites[name]["value"])  # noqa: E731
    weights = fit.component_echo_weights(obj, obj["bands"], normalization="continuum")

    for name in ("log_resp_line", "log_resp_feii", "log_resp_bc", "delta_log_amp_line",
                 "log_lag_ratio_feii_to_line", "log_lag_ratio_bc_to_line"):
        assert sites[name]["type"] == "sample"
    assert "log_amp_ratio_blr_raw" not in sites
    np.testing.assert_allclose(
        value("dlog_amp_blr"),
        np.log(weights["line"]) + value("log_resp_line") + value("delta_log_amp_line"),
    )
    sigma = np.exp(value("log_sigma_uv_relflux"))
    for name, key in (("feii", "feii"), ("bc", "bc_shared")):
        np.testing.assert_allclose(
            value(f"amp_{key}_relflux"),
            sigma * np.exp(value(f"log_resp_{name}")) * weights[name],
        )
        np.testing.assert_allclose(
            value(f"lag_{key}"),
            np.exp(np.mean(value("log_lag_blr")) + value(f"log_lag_ratio_{name}_to_line")),
        )
    logp, _ = log_density(model, (), {}, {k: v["value"] for k, v in sites.items() if v["type"] == "sample"})
    assert np.isfinite(float(logp))


def test_component_echo_changes_the_likelihood_kernel():
    model, _obj, _lam = _build()
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(5))).get_trace()
    params = {k: v["value"] for k, v in sites.items() if v["type"] == "deterministic"}
    kwargs = shared_echo_kernel_kwargs(params)
    assert set(kwargs) == {"lag_feii", "amp_feii", "lag_bc", "amp_bc"}


def test_legacy_model_has_no_component_echo_sites():
    obj, lam = _object()
    model = fit.build_single_object_model_mag_flux_linearized(
        obj, lam, None, shared_latent=True, disk_order=1, erlang_order=1, disable_linear_trend=True,
    )
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(3))).get_trace()
    assert "log_amp_ratio_blr_raw" in sites
    assert not any(name in sites for name in fit.COMPONENT_ECHO_EXPLICIT_KEYS)
    params = {k: v["value"] for k, v in sites.items() if v["type"] == "deterministic"}
    assert shared_echo_kernel_kwargs(params) == {}


def test_component_echo_requires_shared_latent_and_median_fractions():
    obj, lam = _object()
    with pytest.raises(ValueError, match="shared-latent"):
        fit.build_single_object_model_mag_flux_linearized(
            obj, lam, None, shared_latent=False, component_echo_normalization="total")
    with pytest.raises(ValueError, match="median"):
        _build(psf_fraction_mode="empirical")


def test_prediction_summary_and_kls_carry_the_echoes():
    model, obj, lam = _build()
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(7))).get_trace()
    raw = {k: np.asarray(v["value"]) for k, v in sites.items()
           if v["type"] in {"sample", "deterministic"} and not v.get("is_observed", False)}
    draws = {k: np.stack([v] * 16) for k, v in raw.items()}
    draws["log_resp_feii"] = np.linspace(-2.5, -1.0, 16)
    explicit = fit.add_model_prediction_params(
        draws, lam, model_variant=fit.SHARED_LATENT_BLR_VARIANT, disk_order=1)
    np.testing.assert_allclose(
        explicit["amp_feii_relflux"][:, 1],
        np.exp(explicit["log_sigma_uv_relflux"] + draws["log_resp_feii"]) * raw["echo_weight_feii"][1],
    )
    flat = utils.flatten_flat_samples_per_band(explicit, obj["bands"], obj["survey_names"])
    for band in obj["bands"]:
        assert f"lag_feii_{band}" in flat and f"amp_bc_shared_relflux_{band}" in flat
    kls = fit.compute_parameter_kls(
        flat, bands=obj["bands"], survey_names=obj["survey_names"], t_ref=obj["X"][0],
        z=obj["z"], lambda_center_rf=float(raw["lambda_center_rf"]),
        log_jitter_mean=np.full((2, 3), -4.), model_variant=fit.SHARED_LATENT_BLR_VARIANT,
        disable_linear_trend=True)
    for key in ("log_resp_line_kl", "log_resp_feii_kl", "log_resp_bc_kl",
                "log_lag_ratio_feii_to_line_kl", "log_lag_ratio_bc_to_line_kl",
                "delta_log_amp_line_g_kl"):
        assert np.isfinite(kls[key]), key
    assert "dlog_amp_blr_g_kl" not in kls


GROUP_FRACTIONS = {
    f"f_broad_{group}_psf_{band}": share * FRACTIONS[f"f_broad_psf_{band}"]
    for band, shares in (("g", (0.5, 0.2, 0.2, 0.1)), ("i", (0.0, 0.0, 0.3, 0.7)))
    for group, share in zip(fit.COMPONENT_BROAD_GROUP_COLUMNS, shares)
}


def _split_model(prior, groups=GROUP_FRACTIONS):
    obj, lam = _object()
    obj.update(groups)
    return fit.build_single_object_model_mag_flux_linearized(
        obj, lam, None, shared_latent=True, disk_order=1, erlang_order=1, disable_linear_trend=True,
        component_echo_normalization="continuum", component_echo_line_prior=prior,
    ), obj


def _z_of_responsivity(value, center, width=0.2):
    return -fit.ndtri(fit.ndtr((center - value) / width) / fit.ndtr(center / width))


@pytest.mark.parametrize("prior", fit.COMPONENT_LINE_GROUP_PRIORS)
def test_equal_line_group_responsivities_reproduce_the_shared_responsivity(prior):
    shared, _obj, _lam = _build()
    sites = fit.trace(fit.seed(shared, jax.random.PRNGKey(11))).get_trace()
    latent = {k: v["value"] for k, v in sites.items()
              if v["type"] == "sample" and not v["is_observed"]}
    log_resp = latent.pop("log_resp_line")
    split, _obj = _split_model(prior)
    key, value = (("log_resp_line_", log_resp) if prior == "pr34-prior"
                  else ("resp_line_", jnp.exp(log_resp)))
    if prior.startswith("tuned"):
        for name in ("feii", "bc"):
            latent[f"resp_{name}"] = jnp.exp(latent.pop(f"log_resp_{name}"))
    for group in fit.COMPONENT_LINE_GROUPS:
        latent[key + group] = value
    if prior == "tuned-exact":
        for name, center in fit.TUNED_RESPONSIVITY_CHOICES[prior].items():
            latent[f"z_resp_{name}"] = _z_of_responsivity(latent.pop(f"resp_{name}"), center)
    split_sites = fit.trace(fit.substitute(fit.seed(split, jax.random.PRNGKey(11)), latent)).get_trace()
    assert {k for k, v in split_sites.items() if v["type"] == "sample" and not v["is_observed"]} == set(latent)
    for name, site in sites.items():
        if site["type"] == "deterministic":
            np.testing.assert_allclose(split_sites[name]["value"], site["value"], rtol=1e-12, err_msg=name)
    like = lambda s: sum(float(jnp.sum(v["fn"].log_prob(v["value"]))) for v in s.values()  # noqa: E731
                         if v["type"] == "sample" and v["is_observed"])
    factors = lambda s: [k for k, v in s.items() if v["type"] == "sample" and v["is_observed"]]  # noqa: E731
    assert factors(sites) and factors(sites) == factors(split_sites)
    np.testing.assert_allclose(like(split_sites), like(sites), rtol=1e-10)


def test_line_group_amplitude_is_the_weighted_sum():
    model, obj = _split_model("literature")
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(4))).get_trace()
    R = np.array([float(sites[f"resp_line_{g}"]["value"]) for g in fit.COMPONENT_LINE_GROUPS])
    f = np.array([[obj[f"f_broad_{g}_psf_{b}"] for b in obj["bands"]] for g in fit.COMPONENT_BROAD_GROUP_COLUMNS])
    expected = np.log(R @ f / np.array([obj[f"f_cont_psf_{b}"] for b in obj["bands"]]))
    np.testing.assert_allclose(
        sites["dlog_amp_blr"]["value"], expected + np.asarray(sites["delta_log_amp_line"]["value"]), rtol=1e-12)


@pytest.mark.parametrize("choice, moved", [
    ("tuned", {}), ("tuned-feii", {"feii": 0.6}), ("tuned-feii-mgii", {"feii": 0.6, "line_mgii": 0.45})])
def test_tuned_priors_are_normal_in_linear_responsivity(choice, moved):
    centers = {"line_mgii": 0.0004, "line_civ": 0.9996, "line_ciii": 0.9933, "line_lineother": 0.7296,
               "feii": 0.0, "bc": 0.7963, **moved}
    model, obj = _split_model(choice)
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(4))).get_trace()
    sampled = {k for k, v in sites.items() if "resp" in k and v["type"] == "sample"}
    assert sampled == {f"resp_{k}" for k in centers}
    for name, center in centers.items():
        prior = sites[f"resp_{name}"]["fn"]
        x = np.linspace(1e-6, 3.0, 400001)
        pdf = np.exp(np.asarray(prior.log_prob(x)))
        np.testing.assert_allclose(np.trapezoid(pdf, x), 1.0, atol=1e-4)
        expected = np.exp(-0.5 * ((x - center) / 0.2) ** 2)
        np.testing.assert_allclose(pdf / pdf.max(), expected / expected.max(), atol=1e-6)
        assert float(np.min(prior.sample(jax.random.PRNGKey(0), (2000,)))) >= 0.0
    for name in ("feii", "bc"):
        np.testing.assert_allclose(sites[f"log_resp_{name}"]["value"], np.log(sites[f"resp_{name}"]["value"]))


def test_line_groups_must_sum_to_the_line_fraction():
    with pytest.raises(ValueError, match="sum to"):
        _split_model("pr34-prior", {**GROUP_FRACTIONS, "f_broad_civ_psf_g": 0.5})
    empty = {f"f_broad_{g}_psf_g": 0.0 for g in fit.COMPONENT_BROAD_GROUP_COLUMNS}
    empty["f_broad_psf_g"] = 0.0
    np.testing.assert_allclose(fit.component_line_group_shares(empty, ("g",))[:, 0], [0, 0, 0, 1])
    # Legacy template columns may persist in the input but cannot supply new native shares.
    stale = {f"f_{g}_psf_g": .025 for g in fit.COMPONENT_LINE_GROUPS}
    stale.update(f_line_psf_g=.1, f_broad_psf_g=.1)
    with pytest.raises(ValueError, match="group fractions"):
        fit.component_line_group_shares(stale, ("g",))
    fresh = {**FRACTIONS, **GROUP_FRACTIONS, **stale}
    fresh["f_broad_psf_g"] = FRACTIONS["f_broad_psf_g"]
    np.testing.assert_allclose(fit.component_line_group_shares(fresh, ("g",))[:, 0], [.5,.2,.2,.1])


@pytest.mark.parametrize("choice", list(fit.TUNED_RESPONSIVITY_CHOICES))
def test_tuned_kls_use_the_tuned_priors_only(choice):
    model, obj = _split_model(choice)
    _unused, lam = _object()
    sites = fit.trace(fit.seed(model, jax.random.PRNGKey(7))).get_trace()
    raw = {k: np.asarray(v["value"]) for k, v in sites.items()
           if v["type"] in {"sample", "deterministic"} and not v.get("is_observed", False)}
    draws = {k: np.stack([v] * 4000) for k, v in raw.items()}
    for name in fit.TUNED_RESPONSIVITY_CENTERS:
        draws[f"resp_{name}"] = np.asarray(fit.tuned_responsivity_prior(name, choice).sample(jax.random.PRNGKey(1), (4000,)))
    explicit = fit.add_model_prediction_params(draws, lam, model_variant=fit.SHARED_LATENT_BLR_VARIANT, disk_order=1)
    flat = utils.flatten_flat_samples_per_band(explicit, obj["bands"], obj["survey_names"])
    kls = fit.compute_parameter_kls(
        flat, bands=obj["bands"], survey_names=obj["survey_names"], t_ref=obj["X"][0],
        z=obj["z"], lambda_center_rf=float(raw["lambda_center_rf"]),
        log_jitter_mean=np.full((2, 3), -4.), model_variant=fit.SHARED_LATENT_BLR_VARIANT,
        disable_linear_trend=True, component_echo_line_prior=choice)
    assert {k for k in kls if "resp" in k} == {f"resp_{n}_kl" for n in fit.TUNED_RESPONSIVITY_CENTERS}
    for name in fit.TUNED_RESPONSIVITY_CENTERS:
        # draws from the prior itself: KL 0, except that the estimator's Gaussian q is
        # offset by about -0.18 for a half-normal (centers at 0)
        assert abs(kls[f"resp_{name}_kl"]) < 0.2, name


def test_tuned_exact_has_the_tuned_prior_and_laplace_reproduces_it():
    draws, laplace = {}, {}
    for choice in ("tuned", "tuned-exact"):
        def model(choice=choice):
            for name in fit.TUNED_RESPONSIVITY_CENTERS:
                fit.sample_tuned_responsivity(name, choice)

        draws[choice] = fit.Predictive(model, num_samples=20000)(jax.random.PRNGKey(2))
        start = {k: v["value"] * 0 + 0.3 for k, v in fit.trace(fit.seed(model, jax.random.PRNGKey(0))).get_trace().items()
                 if v["type"] == "sample"}
        laplace[choice], _, _, point = fit._run_laplace_inference(
            model, jax.random.PRNGKey(0), init_values=start, num_samples=8000, num_steps=500, learning_rate=1e-2)
        for name, center in fit.TUNED_RESPONSIVITY_CENTERS.items():
            prior = fit.tuned_responsivity_prior(name)
            mode = (0.5 * (center + np.sqrt(center**2 + 4 * 0.2**2)) if choice == "tuned" else float(prior.icdf(0.5)))
            np.testing.assert_allclose(np.ravel(point[f"resp_{name}"])[0], mode, atol=1e-3)
    for name in fit.TUNED_RESPONSIVITY_CENTERS:
        quantiles = np.array([float(fit.tuned_responsivity_prior(name).icdf(q)) for q in (0.16, 0.5, 0.84)])
        for x in (*[d[f"resp_{name}"] for d in draws.values()], laplace["tuned-exact"][f"resp_{name}"]):
            assert np.min(x) >= 0
            np.testing.assert_allclose(np.percentile(x, [16, 50, 84]), quantiles, atol=0.012)


def test_tuned_file_centers_are_required_and_used(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs the centers"):
        _split_model("tuned-file")[0] and fit.trace(
            fit.seed(_split_model("tuned-file")[0], jax.random.PRNGKey(0))).get_trace()
    monkeypatch.setattr(fit, "TUNED_RESPONSIVITY_CHOICES", dict(fit.TUNED_RESPONSIVITY_CHOICES))
    path = tmp_path / "centers.json"
    path.write_text('{"centers": {"feii": 0.1}}')
    with pytest.raises(ValueError, match="exactly the centers"):
        fit.load_tuned_responsivity_centers(path)
    new = {"line_mgii": 0.2, "line_civ": 0.9, "line_ciii": 0.8, "line_lineother": 0.6, "feii": 0.3, "bc": 0.7}
    path.write_text(fit.json.dumps({"centers": new}))
    assert fit.load_tuned_responsivity_centers(path) == new
    sites = fit.trace(fit.seed(_split_model("tuned-file")[0], jax.random.PRNGKey(4))).get_trace()
    for name, center in new.items():
        z = float(sites[f"z_resp_{name}"]["value"])
        expected = fit.tuned_responsivity_prior(name, "tuned-file").icdf(fit.ndtr(z))
        np.testing.assert_allclose(sites[f"resp_{name}"]["value"], expected, rtol=1e-6)
        assert float(fit.tuned_responsivity_prior(name, "tuned-file").base_dist.loc) == center
    # with the built-in centers in the file, 'tuned-file' is 'tuned-exact' to the last bit
    path.write_text(fit.json.dumps({"centers": fit.TUNED_RESPONSIVITY_CENTERS}))
    fit.load_tuned_responsivity_centers(path)
    traces = [fit.trace(fit.seed(_split_model(c)[0], jax.random.PRNGKey(6))).get_trace() for c in ("tuned-file", "tuned-exact")]
    assert list(traces[0]) == list(traces[1])
    for name in traces[0]:
        if traces[0][name]["value"] is not None:
            np.testing.assert_array_equal(traces[0][name]["value"], traces[1][name]["value"])
