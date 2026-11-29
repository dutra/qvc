import jax
import numpy as np
import pytest

from qvc.light_curve import fit_light_curves as fit_lc


def _gaussian_model():
    latent = fit_lc.numpyro.sample("latent", fit_lc.dist.Normal(0.0, 1.0))
    fit_lc.numpyro.deterministic("twice_latent", 2.0 * latent)
    fit_lc.numpyro.sample("observed", fit_lc.dist.Normal(latent, 1.0), obs=2.0)


def test_map_laplace_recovers_gaussian_posterior():
    # prior N(0, 1), one observation 2 with unit error: posterior N(1, 1/sqrt(2)); Laplace is exact here
    samples_flat, samples_per_chain, diag = fit_lc._run_map_laplace_inference(
        _gaussian_model,
        jax.random.PRNGKey(0),
        init_values={"latent": np.array(0.3)},
        num_samples=4000,
        num_steps=3000,
        learning_rate=1e-2,
    )
    x = np.asarray(samples_flat["latent"])
    assert x.shape == (4000,)
    assert samples_per_chain["latent"].shape == (1, 4000)
    assert np.mean(x) == pytest.approx(1.0, abs=0.04)
    assert np.std(x) == pytest.approx(1 / np.sqrt(2), rel=0.05)
    assert np.allclose(samples_flat["twice_latent"], 2 * x)
    assert diag["num_divergences"] == 0
    assert np.isnan(diag["accept_prob"])
    assert diag["map_laplace_finite_fraction"] == 1.0
    assert np.isfinite(diag["map_final_loss"])
    # the per-chain draws feed the same R-hat summary as NUTS draws
    summary = fit_lc.summarize_final_hubble_nuts_posterior(
        {"log_sigma_uv": samples_per_chain["latent"]}, fit_method="map", heading="test")
    assert "log_sigma_uv" in summary


def test_map_requires_svi_then_nuts_schedule():
    with pytest.raises(ValueError, match="fit_method='map' requires"):
        fit_lc.run_iterated_mag_flux_linearized_inference(
            {},
            np.array([2500.0]),
            np.array([np.log(0.01)]),
            rng_key=jax.random.PRNGKey(0),
            fit_method="map",
            num_warmup=2,
            num_samples=2,
            num_chains=1,
            chain_method="sequential",
            progress_bar=False,
            dense_mass=True,
            max_tree_depth=4,
            svi_steps=2,
            svi_lr=1e-2,
            refinement_strategy="nuts_each",
        )
