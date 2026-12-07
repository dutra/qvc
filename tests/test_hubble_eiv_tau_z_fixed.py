"""Tests for the QVC_EIV_TAU_Z_FIXED switch of the latent-lf EIV likelihood."""


import numpy as np
import pytest

from qvc.hubble import hubble_eiv_lf as E
from qvc.hubble.hubble_likelihood import log_likelihood
from qvc.hubble.hubble_model import get_model_params

import test_hubble_eiv_lf as T

# ln L of T._mock(n=400, seed=11) computed with the code before the switch existed
# (commit 67c27f5): at TRUTH, at TRUTH with tau_z = 0, and at TRUTH with tau_z = 0.7, alpha = 8.
REFERENCE = (
    ({}, 226.8706589598878),
    ({E.EIV_TAU_Z_PARAM: 0.0}, 213.40423379720863),
    ({E.EIV_TAU_Z_PARAM: 0.7, "alpha_agn": 8.0}, 164.49950058955017),
)
COSMO = {"H0": 70.0, "Om0": 0.3}


def _setup(seed=11, n=400):
    data = T._mock(n=n, seed=seed)
    common = dict(
        agn_data=data, pantheon_data=None, _sna_L=None, _sna_Lower=None, _sna_LogdetCov=None,
        cosmo_model="FlatLambdaCDM", z_pivot_agn=None, agn_pivot_context=T._pivot_context(), only_agn=True,
        eiv_mode="latent-lf", prior_profile="centered_lcdm_om01", completeness_params=None,
    )
    return common


def _labels():
    return get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile="centered_lcdm_om01")


def test_switch_off_by_default_and_likelihood_unchanged(monkeypatch):
    monkeypatch.delenv("QVC_EIV_TAU_Z_FIXED", raising=False)
    assert E._eiv_tau_z_fixed_from_env() is None
    assert E.EIV_TAU_Z_FIXED is None
    priors, labels, _ = _labels()
    assert E.EIV_TAU_Z_PARAM in labels and priors[E.EIV_TAU_Z_PARAM] == (-5.0, 5.0)
    common = _setup()
    for change, expected in REFERENCE:
        theta = T._theta(dict(T.TRUTH, **change), COSMO, labels)
        assert log_likelihood(theta, **common)[0] == expected  # bit for bit


def test_env_parsing(monkeypatch):
    monkeypatch.setenv("QVC_EIV_TAU_Z_FIXED", "")
    assert E._eiv_tau_z_fixed_from_env() is None
    monkeypatch.setenv("QVC_EIV_TAU_Z_FIXED", "0")
    assert E._eiv_tau_z_fixed_from_env() == 0.0
    monkeypatch.setenv("QVC_EIV_TAU_Z_FIXED", "-0.4")
    assert E._eiv_tau_z_fixed_from_env() == -0.4
    for bad in ("7", "nan", "abc"):
        monkeypatch.setenv("QVC_EIV_TAU_Z_FIXED", bad)
        with pytest.raises(ValueError):
            E._eiv_tau_z_fixed_from_env()


@pytest.mark.parametrize("fixed", [0.0, -0.45])
def test_fixed_equals_free_likelihood_at_that_value(monkeypatch, fixed):
    common = _setup()
    _, labels_free, _ = _labels()
    rng = np.random.default_rng(5)
    points = []
    for _ in range(5):
        p = dict(T.TRUTH)
        p["alpha_agn"] += rng.normal(0, 0.5)
        p["beta_agn"] += rng.normal(0, 0.3)
        p["M0_agn"] += rng.normal(0, 0.2)
        p["log_f"] += rng.normal(0, 0.3)
        p[E.EIV_TAU0_PARAM] += rng.normal(0, 0.05)
        p[E.EIV_TAU_LUM_PARAM] += rng.normal(0, 0.05)
        p[E.EIV_LOG_TAU_STD_PARAM] += rng.normal(0, 0.2)
        p[E.EIV_LOG_ETA_PARAM] += rng.normal(0, 0.2)
        points.append((p, {"H0": 70.0, "Om0": rng.uniform(0.15, 0.5)}))
    free = []
    for p, c in points:
        free.append(log_likelihood(T._theta(dict(p, **{E.EIV_TAU_Z_PARAM: fixed}), c, labels_free), **common))

    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", fixed)
    priors_fixed, labels_fixed, _ = _labels()
    assert len(labels_fixed) == len(labels_free) - 1
    assert E.EIV_TAU_Z_PARAM not in labels_fixed and E.EIV_TAU_Z_PARAM not in priors_fixed
    assert labels_fixed == [lab for lab in labels_free if lab != E.EIV_TAU_Z_PARAM]
    for (p, c), (ll_free, blob_free) in zip(points, free):
        theta = T._theta({k: v for k, v in p.items() if k != E.EIV_TAU_Z_PARAM}, c, labels_fixed)
        assert theta.size == len(labels_fixed)
        ll_fixed, blob_fixed = log_likelihood(theta, **common)
        assert np.isfinite(ll_fixed)
        assert ll_fixed == ll_free
        np.testing.assert_array_equal(blob_fixed, blob_free)
    # a parameter point that still carries a different tau_z is refused
    with pytest.raises(ValueError):
        E._eiv_tau_z_value({E.EIV_TAU_Z_PARAM: fixed + 0.1})
    assert E._eiv_tau_z_value({E.EIV_TAU_Z_PARAM: fixed}) == fixed
    assert E._eiv_tau_z_value({}) == fixed


def test_fixed_object_terms_match_free(monkeypatch):
    data = T._mock(n=300, seed=4)
    from astropy.cosmology import FlatLambdaCDM
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], FlatLambdaCDM(H0=70.0, Om0=0.3))
    p_free = dict(T.TRUTH, **{E.EIV_TAU_Z_PARAM: 0.0})
    ref = E.eiv_object_terms(p_free, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=T.PIVOTS)
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", 0.0)
    p_fixed = {k: v for k, v in T.TRUTH.items() if k != E.EIV_TAU_Z_PARAM}
    out = E.eiv_object_terms(p_fixed, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=T.PIVOTS)
    for key in ref:
        np.testing.assert_array_equal(out[key], ref[key])
