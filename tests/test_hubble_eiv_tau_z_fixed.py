"""The latent-lf EIV likelihood without sigma_M, and the QVC_EIV_TAU_Z_FIXED switch (tau_z = 0 by default)."""

import numpy as np
import pytest

from qvc.hubble import hubble_eiv_lf as E
from qvc.hubble.hubble_likelihood import log_likelihood
from qvc.hubble.hubble_model import get_model_params

import test_hubble_eiv_lf as T

# ln L of T._mock(n=400, seed=11, sigma_m=0.3) at the points of _points(), computed with the code before sigma_M was
# removed (commit cd87eed) at sigma_M = 0 (log_f = -1000, so exp(2 log_f) = 0.0 exactly) and without tau_z.
REFERENCE_SIGMA_M_ZERO = (
    222.4154920907257,
    -30.42269061515219,
    131.5310149538604,
    205.10359633925327,
    202.70974902788055,
    181.23989167513952,
)


def _common():
    return dict(
        agn_data=T._mock(n=400, seed=11, sigma_m=0.3), pantheon_data=None, _sna_L=None, _sna_Lower=None, _sna_LogdetCov=None,
        cosmo_model="FlatLambdaCDM", z_pivot_agn=None, agn_pivot_context=T._pivot_context(), only_agn=True,
        eiv_mode="latent-lf", prior_profile="centered_lcdm_om01", completeness_params=None,
    )


def _labels():
    return get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile="centered_lcdm_om01")[1]


def _points():
    rng = np.random.default_rng(5)
    points = []
    for i in range(6):
        p = dict(T.TRUTH)
        if i:
            p["alpha_agn"] += rng.normal(0, 0.5)
            p["beta_agn"] += rng.normal(0, 0.3)
            p["M0_agn"] += rng.normal(0, 0.2)
            p[E.EIV_TAU0_PARAM] += rng.normal(0, 0.05)
            p[E.EIV_TAU_LUM_PARAM] += rng.normal(0, 0.05)
            p[E.EIV_LOG_TAU_STD_PARAM] += rng.normal(0, 0.2)
            p[E.EIV_LOG_ETA_PARAM] += rng.normal(0, 0.2)
        points.append((p, {"H0": 70.0, "Om0": float(rng.uniform(0.15, 0.5))}))
    return points


def test_likelihood_is_the_earlier_one_at_sigma_m_zero_and_tau_z_zero(monkeypatch):
    monkeypatch.delenv(E.EIV_TAU_Z_ENV, raising=False)
    assert E._eiv_tau_z_fixed_from_env() == 0.0 and E.EIV_TAU_Z_FIXED == 0.0
    labels = _labels()
    assert "log_f" not in labels and E.EIV_TAU_Z_PARAM not in labels
    common = _common()
    for (p, c), expected in zip(_points(), REFERENCE_SIGMA_M_ZERO):
        # Equal to round-off: the stored values come from one machine, and the
        # last digits change with the BLAS and CPU the test runs on.
        assert log_likelihood(T._theta(p, c, labels), **common)[0] == pytest.approx(
            expected, rel=1e-12, abs=1e-12
        )


def test_env_parsing(monkeypatch):
    for raw, expected in (("", 0.0), ("  ", 0.0), ("0", 0.0), ("-0.4", -0.4), ("free", None), ("FREE", None)):
        monkeypatch.setenv(E.EIV_TAU_Z_ENV, raw)
        assert E._eiv_tau_z_fixed_from_env() == expected
    for bad in ("7", "nan", "inf", "abc"):
        monkeypatch.setenv(E.EIV_TAU_Z_ENV, bad)
        with pytest.raises(ValueError):
            E._eiv_tau_z_fixed_from_env()


@pytest.mark.parametrize("value", [0.0, -0.45])
def test_fixed_tau_z_equals_free_tau_z_at_that_value(monkeypatch, value):
    common = _common()
    points = _points()
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", None)
    labels_free = _labels()
    assert labels_free[-1] == E.EIV_TAU_Z_PARAM
    free = [log_likelihood(T._theta(dict(p, **{E.EIV_TAU_Z_PARAM: value}), c, labels_free), **common) for p, c in points]

    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", value)
    labels_fixed = _labels()
    assert labels_fixed == labels_free[:-1]
    for (p, c), (ll_free, blob_free) in zip(points, free):
        ll_fixed, blob_fixed = log_likelihood(T._theta(p, c, labels_fixed), **common)
        assert np.isfinite(ll_fixed) and ll_fixed == ll_free
        np.testing.assert_array_equal(blob_fixed, blob_free)
    # a parameter point that carries a different tau_z is refused
    with pytest.raises(ValueError):
        E.eiv_tau_z_value({E.EIV_TAU_Z_PARAM: value + 0.1})
    assert E.eiv_tau_z_value({E.EIV_TAU_Z_PARAM: value}) == value
    assert E.eiv_tau_z_value({}) == value


def test_object_distance_uses_tau_z(monkeypatch):
    """With tau_z free, the per-object distance equals the tau_z = 0 one with tau0 + tau_z zeta per object."""
    data = T._mock(n=300, seed=4)
    kw = T._kw(data)
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", None)
    p = dict(T.TRUTH, **{E.EIV_TAU_Z_PARAM: 0.5})
    out = E.eiv_object_distance(p, data, **kw)
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", 0.0)
    ref_params = dict(T.TRUTH)
    ref_params[E.EIV_TAU0_PARAM] = T.TRUTH[E.EIV_TAU0_PARAM] + 0.5 * E.eiv_zeta(data["z"])
    ref = E.eiv_object_distance(ref_params, data, **kw)
    for key in ("mu", "err", "sd"):
        np.testing.assert_array_equal(out[key], ref[key])
    base = E.eiv_object_distance(dict(T.TRUTH), data, **kw)
    assert np.nanmax(np.abs(out["mu"] - base["mu"])) > 1e-3
