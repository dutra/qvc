"""Batched / mixed-precision latent-lf likelihood (hubble_eiv_jax_gpu) against the validated JAX port."""

import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

sys.path.insert(0, os.path.dirname(__file__))
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta  # noqa: E402

from qvc.hubble import hubble_eiv_jax as J  # noqa: E402
from qvc.hubble import hubble_eiv_jax_gpu as G  # noqa: E402
from qvc.hubble.hubble_model import get_model_params  # noqa: E402

PROFILE = "centered_lcdm_om01"


@pytest.fixture(scope="module")
def data():
    d = _mock(n=1500)
    d["z_err"] = np.where(np.random.default_rng(1).random(1500) < 0.7, 1e-3, 0.0)
    return d


@pytest.mark.parametrize("model,extra", [("FlatLambdaCDM", {}), ("Flatw0waCDM", {"w0": -0.9, "wa": -0.4})])
def test_batched_precisions_match_reference(data, model, extra):
    _, labels, _ = get_model_params(model, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = np.asarray(_theta(TRUTH, {"H0": 72.0, "Om0": 0.31, **extra}, labels), dtype=float)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    ref = float(J.EivJaxLikelihood(static, model).loglike_vector(labels)(theta))
    rng = np.random.default_rng(0)
    thetas = theta[None, :] * (1.0 + 1e-3 * rng.standard_normal((5, theta.size)))
    thetas[0] = theta
    refs = np.array([float(J.EivJaxLikelihood(static, model).loglike_vector(labels)(t)) for t in thetas])
    assert abs(refs[0] - ref) < 1e-12
    out = {}
    for prec in G.PRECISIONS:
        for chunk in (None, 2):
            L = G.BatchedLogL(static, model, labels, precision=prec, chunk=chunk)
            out[prec, chunk] = np.asarray(jax.jit(L.batch)(thetas))
    for chunk in (None, 2):
        np.testing.assert_allclose(out["f64", chunk], refs, rtol=0, atol=1e-8)
        # float32 bulk: absolute error small for 1500 objects
        assert np.max(np.abs(out["mixed", chunk] - refs)) < 2e-3
        assert np.max(np.abs(out["f32", chunk] - refs)) < 2e-2


def test_unit_cube_loglike_is_minus_inf_outside():
    prior = G.BoxPrior({"a": (-1.0, 3.0), "b": (0.0, 1.0)})
    f = G.unit_cube_loglike(lambda x: -0.5 * (x[0] ** 2 + x[1] ** 2), prior)
    assert np.isfinite(float(f(jax.numpy.array([0.5, 0.5]))))
    assert float(f(jax.numpy.array([1.2, 0.5]))) == -np.inf
    np.testing.assert_allclose(np.asarray(prior.from_unit(jax.numpy.array([0.25, 0.5]))), [0.0, 0.5])
