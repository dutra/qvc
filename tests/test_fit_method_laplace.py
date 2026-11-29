import jax
import numpy as np
import pytest

from qvc.light_curve import fit_light_curves as fit_lc


def _gaussian_model():
    latent = fit_lc.numpyro.sample("latent", fit_lc.dist.Normal(0.0, 1.0))
    scale = fit_lc.numpyro.sample("scale", fit_lc.dist.LogNormal(0.0, 0.5))
    fit_lc.numpyro.deterministic("twice_latent", 2.0 * latent)
    fit_lc.numpyro.sample("observed", fit_lc.dist.Normal(latent, 1.0), obs=2.0)
    fit_lc.numpyro.sample("observed_scale", fit_lc.dist.Normal(0.0, scale), obs=np.zeros(3))


def test_laplace_recovers_gaussian_posterior_and_centre_is_map():
    # latent: prior N(0, 1), one observation 2 with unit error -> N(1, 1/sqrt(2)); Laplace exact here
    samples_flat, samples_per_chain, diag, map_point = fit_lc._run_laplace_inference(
        _gaussian_model,
        jax.random.PRNGKey(0),
        init_values={"latent": np.array(0.3), "scale": np.array(1.0)},
        num_samples=4000,
        num_steps=200,
        learning_rate=1e-2,
    )
    x = np.asarray(samples_flat["latent"])
    assert x.shape == (4000,)
    assert samples_per_chain["latent"].shape == (1, 4000)
    assert float(map_point["latent"][0]) == pytest.approx(1.0, abs=1e-5)
    assert np.mean(x) == pytest.approx(1.0, abs=0.04)
    assert np.std(x) == pytest.approx(1 / np.sqrt(2), rel=0.05)
    assert np.median(np.log(samples_flat["scale"])) == pytest.approx(np.log(map_point["scale"][0]), abs=0.05)
    assert np.allclose(samples_flat["twice_latent"], 2 * x)
    assert diag["num_divergences"] == 0
    assert np.isnan(diag["accept_prob"])
    assert diag["laplace_n_dim"] == 2
    assert diag["laplace_n_eigen_floored"] == 0
    assert diag["laplace_grad_norm"] < 1e-4
    assert diag["laplace_n_eigen_nonpositive"] == 0
    assert set(diag["laplace_extra_draws"]) == {0.1, 0.01}
    # same random numbers at another floor: no eigenvalue is below 0.1 here, so the draws are identical
    assert np.allclose(diag["laplace_extra_draws"][0.1]["latent"], x)
    summary = fit_lc.summarize_final_hubble_nuts_posterior(
        {"log_sigma_uv": samples_per_chain["latent"]}, fit_method="laplace", heading="test")
    assert "log_sigma_uv" in summary


def test_laplace_floor_counts_flat_directions():
    def flat_model():
        fit_lc.numpyro.sample("wide", fit_lc.dist.Normal(0.0, 10.0))   # Hessian 0.01 < 1 -> floored
    _, _, diag, _ = fit_lc._run_laplace_inference(
        flat_model, jax.random.PRNGKey(1), init_values={"wide": np.array(1.0)},
        num_samples=10, num_steps=10, learning_rate=1e-2)
    assert diag["laplace_n_eigen_floored"] == 1
    assert diag["laplace_min_eigenvalue"] == pytest.approx(0.01, rel=1e-3)


def test_laplace_requires_svi_then_nuts_schedule():
    with pytest.raises(ValueError, match="fit_method='laplace' requires"):
        fit_lc.run_iterated_mag_flux_linearized_inference(
            {},
            np.array([2500.0]),
            np.array([np.log(0.01)]),
            rng_key=jax.random.PRNGKey(0),
            fit_method="laplace",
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
