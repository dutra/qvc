"""Stored dynesty blobs: the compact float32 format (integrals row dropped in latent-lf, stored as its logarithm in the
other modes) and the per-object summaries computed from it, against the float64 blob."""
import pickle

import numpy as np
import pytest
from dynesty import NestedSampler
from dynesty import utils as dyfunc

from qvc.hubble import hubble_fit as hf

N_OBJ = 41
RTOL = 1e-6

# Blob layouts of the likelihood, one per mode:
#   latent-lf:              (ones, dmi, sd(L | m));
#   none with completeness: (selection integrals, dmi, sd), integrals spanning 1e-300 .. 1;
#   none without completeness (and SN-only): the zero placeholder blob.
LAYOUTS = {
    "latent-lf": dict(integrals_constant=True, completeness=True),
    "none": dict(integrals_constant=False, completeness=True),
    "none-no-completeness": dict(integrals_constant=False, completeness=False),
}


def toy_loglike(theta, *, layout):
    theta = np.asarray(theta, dtype=float)
    logl = -0.5 * float(np.sum(theta ** 2))
    if layout == "none-no-completeness":
        return logl, np.zeros((3, N_OBJ))
    grid = np.linspace(-1.0, 1.0, N_OBJ)
    dmi = 0.07 * np.sin(3.1 * theta[0] * grid + theta[1]) + 0.01 * grid
    sel = 0.1 + 0.05 * np.cos(theta[1] * grid) ** 2 + 1e-3 * theta[0]
    if layout == "latent-lf":
        integrals = np.ones(N_OBJ)
    else:
        log10_z = np.linspace(-300.0, 0.0, N_OBJ) * (1.0 + 0.01 * np.tanh(theta[0]))
        integrals = 10.0 ** log10_z
    return logl, np.vstack([integrals, dmi, sel])


def _posterior(layout, seed=3, nsamp=500):
    rng = np.random.default_rng(seed)
    samples = rng.normal(size=(nsamp, 2))
    full = [toy_loglike(t, layout=layout) for t in samples]
    logl = np.array([v[0] for v in full])
    blobs = np.asarray([v[1] for v in full])
    logwt = logl + rng.normal(scale=0.5, size=nsamp)
    weights = np.exp(logwt - np.logaddexp.reduce(logwt))
    flat_idx = dyfunc.resample_equal(np.arange(nsamp), weights, rstate=np.random.default_rng(seed + 1))
    return samples, logl, blobs, int(np.argmax(weights)), flat_idx


def float64_reference(blobs, flat_idx, idx_max_weight, *, completeness):
    """The per-object summaries from the full float64 blob (the previous stored-blob path)."""
    flat_blobs = blobs[flat_idx]
    sel = np.median(flat_blobs[:, 2, :], axis=0) if completeness else None
    return (
        blobs[idx_max_weight, 0],
        blobs[idx_max_weight, 1],
        np.median(flat_blobs[:, 1, :], axis=0),
        0.5 * (np.percentile(flat_blobs[:, 1, :], 84, axis=0) - np.percentile(flat_blobs[:, 1, :], 16, axis=0)),
        sel,
    )


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_compact_blob_format(layout):
    integrals_constant = LAYOUTS[layout]["integrals_constant"]
    _, blob = toy_loglike(np.array([0.4, -0.2]), layout=layout)
    compact = hf.compact_blob(blob, integrals_constant=integrals_constant)
    assert compact.dtype == np.float32
    assert compact.shape == ((2, N_OBJ) if integrals_constant else (3, N_OBJ))
    np.testing.assert_array_equal(compact[-2:], blob[1:].astype(np.float32))
    if not integrals_constant:
        with np.errstate(divide="ignore"):
            np.testing.assert_array_equal(compact[0], np.log(blob[0]).astype(np.float32))


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_compact_summaries_match_float64_reference(layout):
    cfg = LAYOUTS[layout]
    _, _, blobs, idx_max_weight, flat_idx = _posterior(layout)
    reference = float64_reference(blobs, flat_idx, idx_max_weight, completeness=cfg["completeness"])
    compact = np.asarray([hf.compact_blob(b, integrals_constant=cfg["integrals_constant"]) for b in blobs])
    assert compact.dtype == np.float32
    out = hf.compact_blob_summaries(compact, flat_idx, idx_max_weight, **cfg)
    dmi_scale = float(np.max(np.abs(reference[2])))
    for name, a, b in zip(hf._BLOB_SUMMARY_NAMES, out, reference):
        if b is None:
            assert a is None, name
            continue
        assert a.dtype == np.float64 and a.shape == b.shape, name
        assert np.all(hf.blob_summaries_agree(name, a, b, dmi_scale=dmi_scale)), name
        if name != "dmi_posterior_sigma" and not (name == "integrals_max_w" and layout == "none"):
            # elementwise relative agreement (the zero placeholder and the ones row are exact)
            np.testing.assert_allclose(a, b, rtol=RTOL, atol=0, err_msg=name)
    if layout == "none":
        # the integrals span 1e-300 .. 1: none underflows to 0 through the float32 logarithm
        assert np.all(out[0] > 0)
        np.testing.assert_allclose(out[0], reference[0], rtol=1e-6 * 700, atol=0)


def test_tiny_integral_survives_round_trip():
    blob = np.vstack([np.array([1e-60, 1e-200, 1e-300, 0.5, 1.0]), np.full(5, 0.03), np.full(5, 0.2)])
    assert np.float32(blob[0, 0]) == 0.0  # what a raw float32 row would store
    compact = hf.compact_blob(blob, integrals_constant=False)
    assert np.all(np.isfinite(compact[0]))
    out = hf.compact_blob_summaries(compact[None], np.array([0]), 0, integrals_constant=False, completeness=True)
    assert np.all(out[0] > 0)
    # |d ln Z| <= 2**-24 |ln Z|: relative error of Z below 1e-6 * max(1, |ln Z|)
    np.testing.assert_allclose(np.log(out[0]), np.log(blob[0]), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(out[0][[0]], 1e-60, rtol=1e-5)
    assert np.all(hf.blob_summaries_agree("integrals_max_w", out[0], blob[0]))


def test_zero_placeholder_round_trips():
    compact = hf.compact_blob(np.zeros((3, 4)), integrals_constant=False)
    assert np.all(np.isneginf(compact[0]))
    out = hf.compact_blob_summaries(compact[None], np.array([0]), 0, integrals_constant=False, completeness=False)
    np.testing.assert_array_equal(out[0], np.zeros(4))
    np.testing.assert_array_equal(out[1], np.zeros(4))
    assert out[4] is None


def test_dmi_and_sd_stay_inside_float32_range():
    # magnitudes of order 1: no overflow; a value below the float32 normal range changes by < 1e-38 mag
    info = np.finfo(np.float32)
    blob = np.vstack([np.ones(3), np.array([-5.0, 1e-40, 5.0]), np.array([0.0, 1e-3, 3.0])])
    compact = hf.compact_blob(blob, integrals_constant=True)
    assert np.all(np.isfinite(compact))
    assert np.max(np.abs(compact - blob[1:])) < max(float(info.tiny), 1e-6)


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_dynesty_logz_and_samples_unchanged_with_compact_blobs(layout):
    """Same seed: dynesty with the float64 blob and with the compact blob gives bitwise-identical ln Z and samples."""
    integrals_constant = LAYOUTS[layout]["integrals_constant"]

    def prior_transform(u):
        return 6.0 * u - 3.0

    def run(loglike):
        sampler = NestedSampler(
            loglike, prior_transform, 2, nlive=60, logl_kwargs=dict(layout=layout),
            rstate=np.random.default_rng(7), blob=True,
        )
        sampler.run_nested(dlogz=0.5, print_progress=False)
        return sampler.results

    base = run(toy_loglike)
    compact = run(hf._CompactBlobLoglike(toy_loglike, integrals_constant=integrals_constant))
    assert base.logz[-1] == compact.logz[-1]
    assert base.samples.tobytes() == compact.samples.tobytes()
    assert base.logl.tobytes() == compact.logl.tobytes()
    assert np.asarray(compact.blob).dtype == np.float32


def test_wrapper_passes_minus_inf_and_pickles():
    def bad(theta, **kwargs):
        return -np.inf, np.zeros((3, 4))

    logl_c, blob_c = hf._CompactBlobLoglike(bad, integrals_constant=True)(np.zeros(2))
    assert logl_c == -np.inf and blob_c.shape == (2, 4)
    w = pickle.loads(pickle.dumps(hf._CompactBlobLoglike(hf.log_likelihood, integrals_constant=False)))
    assert w.func is hf.log_likelihood and w.integrals_constant is False
