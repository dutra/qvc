"""QVC_HUBBLE_COMPACT_BLOBS (off by default): switch parsing and the dynesty log-likelihood wrapper."""
import pickle

import numpy as np
import pytest

from qvc.hubble import hubble_fit as hf


def _toy_loglike(theta, *, n_obj):
    dmi = np.linspace(-0.3, 0.2, n_obj) * float(theta[0])
    sel = np.full(n_obj, 0.17) + 1e-9 * np.arange(n_obj)
    return -0.5 * float(np.sum(theta ** 2)), np.vstack([np.ones(n_obj), dmi, sel])


@pytest.mark.parametrize("raw, expected", [(None, False), ("", False), ("0", False), (" 0 ", False), ("1", True)])
def test_switch_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("QVC_HUBBLE_COMPACT_BLOBS", raising=False)
    else:
        monkeypatch.setenv("QVC_HUBBLE_COMPACT_BLOBS", raw)
    assert hf._compact_blobs_from_env() is expected


@pytest.mark.parametrize("raw", ["yes", "2", "true"])
def test_switch_rejects_other_values(monkeypatch, raw):
    monkeypatch.setenv("QVC_HUBBLE_COMPACT_BLOBS", raw)
    with pytest.raises(ValueError):
        hf._compact_blobs_from_env()


def test_wrapper_drops_ones_row_and_stores_float32():
    theta = np.array([1.3, -0.4])
    logl, blob = _toy_loglike(theta, n_obj=7)
    wrapped = hf._CompactBlobLoglike(_toy_loglike)
    logl_c, blob_c = wrapped(theta, n_obj=7)
    assert logl_c == logl
    assert blob_c.shape == (2, 7) and blob_c.dtype == np.float32
    np.testing.assert_array_equal(blob_c, blob[1:].astype(np.float32))
    np.testing.assert_allclose(blob_c, blob[1:], rtol=1e-7, atol=0)


def test_wrapper_passes_minus_inf_and_pickles():
    def bad(theta, *, n_obj):
        return -np.inf, np.zeros((3, n_obj))
    logl_c, blob_c = hf._CompactBlobLoglike(bad)(np.zeros(2), n_obj=4)
    assert logl_c == -np.inf and blob_c.shape == (2, 4)
    w = pickle.loads(pickle.dumps(hf._CompactBlobLoglike(hf.log_likelihood)))
    assert w.func is hf.log_likelihood
