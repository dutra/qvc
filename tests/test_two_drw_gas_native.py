"""The independent native ABI has ten band columns; fixed remains separate."""
import numpy as np
import pytest

from qvc.light_curve.two_drw import _native as native
from qvc.light_curve.two_drw.priors import INDEPENDENT, FIXED, prior


def native_inputs():
    rows = native.doubles(np.column_stack((
        [1., 0., 3., 20., 90., 0.], [0, 1, 2, 3, 1, 2],
        [.02] * 6, [.12, -.08, .05, .01, -.13, .07],
        [.01] * 6, [0, 0, 1, 1, 2, 0],
    )))
    bands = native.doubles(np.c_[
        np.log(np.array([1800., 2500., 3500., 4500.]) / 2500.),
        [.65, .7, .76, .81],
        np.full((4, 6), .02),
        [.02, .1, .14, .24],
        np.full(4, np.log(100.)),
    ])
    p = prior(INDEPENDENT)
    x = native.doubles(p.physical(p.center)[None])
    q = native.doubles(np.c_[rows[:, :2], np.eye(4)[rows[:, 1].astype(int)]])
    return rows, bands, x, q


def test_native_gas_batch_gradient_covariance_and_visit_mixture():
    obs, bands, x, rows = native_inputs()
    batch = np.repeat(x, 9, axis=0)
    batch[:, 0] += np.linspace(-.2, .2, len(batch))
    batch[:, 1] += np.linspace(.1, -.1, len(batch))
    actual = native.evaluate(obs, bands, batch)
    expected = [native.evaluate(obs, bands, y[None])[0] for y in batch]
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)

    value, gradient = native.evaluate(obs, bands, x, True)
    assert value == pytest.approx(native.evaluate(obs, bands, x)[0], abs=1e-12)
    numeric = []
    for i in range(x.size):
        step = np.zeros_like(x)
        step[0, i] = 1e-5
        numeric.append((native.evaluate(obs, bands, x + step)[0]
                        - native.evaluate(obs, bands, x - step)[0]) / 2e-5)
    np.testing.assert_allclose(gradient, numeric, atol=2e-6, rtol=2e-5)

    cov = native.project(rows, bands, batch, False)
    np.testing.assert_allclose(cov, cov.swapaxes(1, 2), atol=1e-14)
    assert (np.linalg.eigvalsh(cov) >= -1e-13).all()
    zero = bands.copy()
    zero[:, 8] = 0.
    assert np.max(abs(cov - native.project(rows, zero, batch, False))) > 1e-4
    info = native.information(obs, bands, batch)
    assert np.isfinite(info).all()
    assert np.all(info[:, 0] * info[:, 2] > info[:, 1]**2)

    ix = np.array([1, 2], dtype=np.int32)
    group = np.array([0, 0], dtype=np.int32)
    scale, odds = .20, .07
    changed = obs.copy()
    changed[ix, 2] += scale**2
    a = native.evaluate(obs, bands, batch)
    b = native.evaluate(changed, bands, batch)
    expected = -np.logaddexp(-a, np.log(odds) - b) + np.log1p(odds)
    loss, _ = native.visit_likelihood(obs, bands, batch, ix, group, scale, odds, False)
    np.testing.assert_allclose(loss, expected, atol=2e-10, rtol=1e-10)
    loss, moments = native.visit_likelihood(obs, bands, x, ix, group, scale, odds, True)
    assert loss.shape == (1,) and moments.shape == (len(ix) * (len(ix) + 2),)
    np.testing.assert_allclose(loss[0], -np.logaddexp(-value,
        np.log(odds) - native.evaluate(changed, bands, x)[0]) + np.log1p(odds), atol=2e-10)

    # Fixed projection reads three columns and six physical parameters.
    fixed_band = native.doubles(np.c_[bands[:, 0], bands[:, 1], bands[:, 2:6].sum(1) / 2])
    f = prior(FIXED)
    fx = native.doubles(f.physical(f.center)[None])
    fixed_cov = native.project(rows, fixed_band, fx, True)
    assert np.isfinite(fixed_cov).all()
    fixed_obs = tuple(native.doubles(a) for a in (
        obs[:, 0], fixed_band[obs[:, 1].astype(int), 1],
        fixed_band[obs[:, 1].astype(int), 2], fixed_band[obs[:, 1].astype(int), 0],
        obs[:, 2], obs[:, 4],
    )) + (obs[:, 5].astype(np.int32), native.doubles(obs[:, 3, None]))
    fixed_value, fixed_grad = native.fixed_likelihood(fixed_obs, fx, True)
    assert fixed_value == pytest.approx(native.fixed_likelihood(fixed_obs, fx)[0], abs=1e-12)
    assert np.isfinite(fixed_grad).all()
    np.testing.assert_array_equal(native.project(rows[:0], bands, x, False), np.zeros((1, 4, 4)))


def test_every_malformed_native_buffer_rejected_before_ctypes(monkeypatch):
    obs, bands, x, rows = native_inputs()
    ix = np.array([1, 2], dtype=np.int32)
    group = np.array([0, 0], dtype=np.int32)
    short = bands[:, :8].copy()
    lag = bands.copy()
    lag[3, -1] += .1
    bad_index = obs.copy()
    bad_index[0, 1] = 4
    unaligned = np.ndarray(bands.shape, dtype=np.float64,
                           buffer=bytearray(bands.nbytes + 1), offset=1)
    unaligned[:] = bands

    def forbidden(*args, **kwargs):
        raise AssertionError("Malformed native buffers reached ctypes")

    monkeypatch.setattr(native, "library", forbidden)
    for invalid in (short, bands.T, bands[::-1], bands.astype(np.float32), lag, unaligned):
        with pytest.raises(ValueError):
            native.evaluate(obs, invalid, x)
        with pytest.raises(ValueError):
            native.information(obs, invalid, x)
        with pytest.raises(ValueError):
            native.project(rows, invalid, x, False)
        with pytest.raises(ValueError):
            native.visit_likelihood(obs, invalid, x, ix, group, .2, .1, False)
    with pytest.raises(ValueError):
        native.evaluate(bad_index, bands, x)
    with pytest.raises(ValueError):
        native.evaluate(obs[::-1], bands, x)
    with pytest.raises(ValueError):
        native.evaluate(obs, bands, x.reshape(-1))
    with pytest.raises(ValueError):
        native.evaluate(obs, bands, np.repeat(x, 2, 0), True)
    with pytest.raises(ValueError):
        native.visit_likelihood(obs, bands, x, ix[::-1], group, .2, .1, True)
    with pytest.raises(ValueError):
        native.visit_likelihood(obs, bands, x, ix, np.array([0, 2], np.int32), .2, .1, False)
    with pytest.raises(ValueError):
        native.project(rows, bands, np.zeros((1, 6)), True)
