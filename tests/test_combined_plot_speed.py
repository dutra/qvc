"""The combined light-curve plot's batched PSD draws and cached Lomb-Scargle products
match the per-draw computation."""
import numpy as np
import jax.numpy as jnp

from qvc.light_curve import multiband_fit_plotting as plotting


class _DrwModel:
    def psd(self, params, omega, b=0, sigma_n2=0.0):
        tau = jnp.exp(params["log_tau_uv"])
        amp = params["amp"][b]
        return amp**2 * tau / (1.0 + (omega * tau) ** 2) + sigma_n2 + params["const"]


def _samples(n=37):
    rng = np.random.default_rng(1)
    return {
        "log_tau_uv": rng.normal(4.5, 0.3, n),
        "amp": rng.uniform(0.1, 0.3, (n, 3)),
        "const": np.array([1e-3]),
        "fixed": np.arange(4.0),
    }


def test_batched_psd_draws_match_loop():
    model, samples = _DrwModel(), _samples()
    omega = 2 * np.pi * np.logspace(-6, 2, 50)
    for n_draws, batch in [(37, 100), (37, 10), (5, 3)]:
        fast = plotting._model_psd_draws(model, samples, n_draws, 37, omega, b=1, batch_size=batch)
        slow = np.stack([
            np.asarray(model.psd(plotting._posterior_sample_params_at_index(samples, i, 37), omega, b=1))
            for i in range(n_draws)
        ])
        np.testing.assert_allclose(fast, slow, rtol=1e-12, atol=0)


def test_content_cache_reuses_and_distinguishes():
    cache = plotting._ContentCache(maxsize=2)
    calls = []
    model = object()

    def compute():
        calls.append(1)
        return (np.arange(3.0), np.ones(2))

    a = cache.get_or_compute(model, ({"x": np.arange(4.0)}, 3), compute)
    a[0][0] = 99.0  # callers may modify the result without touching the cache
    b = cache.get_or_compute(model, ({"x": np.arange(4.0)}, 3), compute)
    assert len(calls) == 1 and b[0][0] == 0.0
    cache.get_or_compute(model, ({"x": np.arange(4.0) + 1}, 3), compute)
    cache.get_or_compute(object(), ({"x": np.arange(4.0)}, 3), compute)
    assert len(calls) == 3
