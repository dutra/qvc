"""QVC_HUBBLE_BLOBS (off by default): switch parsing, the log-likelihood-only wrapper, the recomputed per-object
summaries, which must equal bit for bit the summaries of the full float64 blob, and the verify report against the
stored compact blobs."""
import pickle

import numpy as np
import pytest
from dynesty import utils as dyfunc

from qvc.hubble import hubble_fit as hf

N_OBJ = 37


def toy_loglike(theta, *, n_obj, offset=0.0):
    """Deterministic in theta: blob rows (integrals, dmi, sd(L | m)), like the latent-lf / completeness blobs."""
    theta = np.asarray(theta, dtype=float)
    grid = np.linspace(-1.0, 1.0, n_obj)
    dmi = np.sin(3.1 * theta[0] * grid + theta[1]) * 0.07 + offset * grid ** 2
    sel = 0.1 + 0.05 * np.cos(theta[1] * grid) ** 2 + 1e-3 * theta[0]
    integrals = np.exp(-0.5 * (theta[0] - grid) ** 2)
    return -0.5 * float(np.sum(theta ** 2)), np.vstack([integrals, dmi, sel])


def _posterior(seed=3, nsamp=400):
    rng = np.random.default_rng(seed)
    samples = rng.normal(size=(nsamp, 2))
    logl = np.array([toy_loglike(t, n_obj=N_OBJ)[0] for t in samples])
    logwt = logl + rng.normal(scale=0.5, size=nsamp)
    weights = np.exp(logwt - np.logaddexp.reduce(logwt))
    flat_idx = dyfunc.resample_equal(np.arange(nsamp), weights, rstate=np.random.default_rng(seed + 1))
    return samples, logl, weights, flat_idx


def _stored_path(samples, weights, flat_idx, *, completeness):
    """The float64 reference: the summaries of the full (samples, rows, N) float64 blob array."""
    blobs = np.asarray([toy_loglike(t, n_obj=N_OBJ)[1] for t in samples])
    flat_blobs = blobs[flat_idx]
    idx_max_weight = np.argmax(weights)
    integrals_max_w = blobs[idx_max_weight, :][0]
    dmi_max_w = blobs[idx_max_weight, :][1]
    dmi_posterior_median = np.median(flat_blobs[:, 1, :], axis=0)
    dmi_posterior_sigma = 0.5 * (
        np.percentile(flat_blobs[:, 1, :], 84, axis=0)
        - np.percentile(flat_blobs[:, 1, :], 16, axis=0)
    )
    if completeness and flat_blobs.ndim == 3 and flat_blobs.shape[1] >= 3:
        sel = np.median(flat_blobs[:, 2, :], axis=0)
    else:
        sel = None
    return idx_max_weight, (integrals_max_w, dmi_max_w, dmi_posterior_median, dmi_posterior_sigma, sel)


def _assert_bitwise(stored, recomputed):
    for name, a, b in zip(hf._BLOB_SUMMARY_NAMES, stored, recomputed):
        if a is None:
            assert b is None, name
            continue
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype == np.float64, name
        assert a.shape == b.shape, name
        assert a.tobytes() == b.tobytes(), name


@pytest.mark.parametrize("raw, expected", [(None, "stored"), ("", "stored"), (" stored ", "stored"),
                                           ("recompute", "recompute"), ("verify", "verify")])
def test_switch_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("QVC_HUBBLE_BLOBS", raising=False)
    else:
        monkeypatch.setenv("QVC_HUBBLE_BLOBS", raw)
    assert hf._blobs_mode_from_env() == expected


@pytest.mark.parametrize("raw", ["1", "yes", "Recompute", "compact"])
def test_switch_rejects_other_values(monkeypatch, raw):
    monkeypatch.setenv("QVC_HUBBLE_BLOBS", raw)
    with pytest.raises(ValueError):
        hf._blobs_mode_from_env()


def test_logl_only_wrapper_returns_identical_value_and_pickles():
    theta = np.array([0.3, -1.2])
    logl, _ = toy_loglike(theta, n_obj=5)
    out = hf._LoglOnlyLoglike(toy_loglike)(theta, n_obj=5)
    assert out == logl and type(out) is type(logl)
    w = pickle.loads(pickle.dumps(hf._LoglOnlyLoglike(hf.log_likelihood)))
    assert w.func is hf.log_likelihood


@pytest.mark.parametrize("completeness", [True, False])
@pytest.mark.parametrize("in_memory_max_bytes, chunk_bytes", [(2 ** 40, 2 ** 30), (0, 8 * 400 * 5)])
def test_recomputed_summaries_equal_stored_serial(tmp_path, completeness, in_memory_max_bytes, chunk_bytes):
    samples, logl, weights, flat_idx = _posterior()
    idx_max_weight, stored = _stored_path(samples, weights, flat_idx, completeness=completeness)
    out = hf.recompute_blob_summaries(
        samples, logl, flat_idx, idx_max_weight,
        loglike_func=toy_loglike, logl_kwargs=dict(n_obj=N_OBJ), completeness=completeness,
        num_cores=1, store_dir=str(tmp_path), in_memory_max_bytes=in_memory_max_bytes, chunk_bytes=chunk_bytes,
    )
    _assert_bitwise(stored, out[:5])
    assert out[5]["n_logl_mismatch"] == 0
    assert out[5]["n_eval"] == np.unique(np.append(flat_idx, idx_max_weight)).size
    assert list(tmp_path.iterdir()) == []  # temporary row files removed


def test_highest_weight_row_outside_resampled_rows():
    samples, logl, weights, flat_idx = _posterior()
    idx_max_weight = int(np.argmax(weights))
    flat_idx = flat_idx[flat_idx != idx_max_weight]
    blobs = np.asarray([toy_loglike(t, n_obj=N_OBJ)[1] for t in samples])
    out = hf.recompute_blob_summaries(
        samples, logl, flat_idx, idx_max_weight,
        loglike_func=toy_loglike, logl_kwargs=dict(n_obj=N_OBJ), completeness=True,
    )
    assert out[0].tobytes() == blobs[idx_max_weight, 0].tobytes()
    assert out[1].tobytes() == blobs[idx_max_weight, 1].tobytes()
    assert out[2].tobytes() == np.median(blobs[flat_idx][:, 1, :], axis=0).tobytes()


def test_recomputed_summaries_equal_stored_pool():
    samples, logl, weights, flat_idx = _posterior(seed=11, nsamp=300)
    idx_max_weight, stored = _stored_path(samples, weights, flat_idx, completeness=True)
    out = hf.recompute_blob_summaries(
        samples, logl, flat_idx, idx_max_weight,
        loglike_func=toy_loglike, logl_kwargs=dict(n_obj=N_OBJ), completeness=True, num_cores=2,
    )
    _assert_bitwise(stored, out[:5])
    assert out[5]["n_logl_mismatch"] == 0


def test_logl_mismatch_is_reported(capsys):
    samples, logl, weights, flat_idx = _posterior()
    out = hf.recompute_blob_summaries(
        samples, logl + 1e-9, flat_idx, int(np.argmax(weights)),
        loglike_func=toy_loglike, logl_kwargs=dict(n_obj=N_OBJ), completeness=True,
    )
    assert out[5]["n_logl_mismatch"] == out[5]["n_eval"]
    assert "WARNING" in capsys.readouterr().out


def test_non_finite_likelihood_refused():
    samples, logl, weights, flat_idx = _posterior()

    def bad(theta, *, n_obj):
        return -np.inf, np.zeros((3, n_obj))

    with pytest.raises(RuntimeError):
        hf.recompute_blob_summaries(
            samples, logl, flat_idx, 0, loglike_func=bad, logl_kwargs=dict(n_obj=N_OBJ), completeness=True,
        )


@pytest.mark.parametrize("integrals_constant", [True, False])
def test_verify_report(tmp_path, integrals_constant):
    """verify: summaries from the stored compact float32 blobs agree with the recomputed float64 ones."""
    samples, logl, weights, flat_idx = _posterior()
    idx_max_weight = int(np.argmax(weights))

    def loglike(theta, *, n_obj):
        value, blob = toy_loglike(theta, n_obj=n_obj)
        if integrals_constant:
            blob = blob.copy()
            blob[0] = 1.0
        return value, blob

    compact = np.asarray(
        [hf.compact_blob(loglike(t, n_obj=N_OBJ)[1], integrals_constant=integrals_constant) for t in samples]
    )
    stored = hf.compact_blob_summaries(
        compact, flat_idx, idx_max_weight, integrals_constant=integrals_constant, completeness=True
    )
    rec = hf.recompute_blob_summaries(
        samples, logl, flat_idx, idx_max_weight,
        loglike_func=loglike, logl_kwargs=dict(n_obj=N_OBJ), completeness=True,
    )
    ckpt = str(tmp_path / "ckpt.h5")
    assert hf._report_blobs_verify(ckpt, stored=stored, recomputed=rec[:5]) is True
    saved = np.load(ckpt + ".blobs_verify.npz")
    assert bool(saved["all_agree"])
    perturbed = list(rec[:5])
    perturbed[2] = perturbed[2] * (1.0 + 1e-4)
    assert hf._report_blobs_verify(ckpt, stored=stored, recomputed=perturbed) is False
