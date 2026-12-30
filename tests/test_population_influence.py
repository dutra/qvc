"""Synthetic in-memory tests of fixed-table influence and curvature."""

import jax
import jax.numpy as jnp
import numpy as np

from qvc.hubble.conditional_population import (
    BOUNDS, SCALE, SpectralInputs, population_moments,
)
from qvc.hubble.population_influence import diagnose_influence, _derivatives
from qvc.hubble.two_drw import _block


def _toy():
    """Balanced empirical Gaussian support with exactly cancelling row scores."""
    rng = np.random.default_rng(27)
    p = np.mean(BOUNDS, axis=1)
    count = 16
    base = SpectralInputs(
        np.linspace(.25, 3., 7), np.linspace(17., 22., 7),
        np.broadcast_to(np.diag([.02, .03, .001, .002, .004]), (7, 5, 5)),
        np.linspace(-.15, .2, 7), np.linspace(.7, .95, 7))
    mean, cov, *_ = population_moments(p, base.arrays())
    ix = np.repeat(np.arange(7), count)
    spectra = base.take(ix)
    rows = []
    gates = []
    for i in range(7):
        support = rng.multivariate_normal(mean[i], cov[i], count)
        # The packed base weight cancels the Gaussian exponent at p. After
        # selection every targeting node has precisely equal mass.
        q = support - mean[i]
        target_mass = .5 * np.sum((q @ np.linalg.inv(cov[i])) * q, axis=1)
        gate = lambda nodes, side: (.17 if side == "light_curve" else -.08) * nodes[..., 0]
        for point in support:
            lc = np.broadcast_to(point, (2, 3, 3)).copy()
            lc_mass = -gate(lc, "light_curve")
            target = support.reshape(2, -1, 3)
            w = target_mass.reshape(2, -1) - gate(target, "targeting")
            rows.append(dict(lc_nodes=np.concatenate((lc, lc_mass[..., None]), axis=-1),
                             target_nodes=np.concatenate((target, w[..., None]), axis=-1)))
            gates.append(gate)
    return p, spectra, rows, gates


def _blocks(rows, gates):
    indices = np.arange(len(rows))[::-1]
    for start in range(0, len(rows), 17):
        ix = indices[start:start + 17]
        subset, selection = [rows[i] for i in ix], [gates[i] for i in ix]
        yield ix, _block(subset, selection, "lc_nodes", "light_curve"), _block(
            subset, selection, "target_nodes", "targeting")


def test_influence():
    p, spectra, rows, gates = _toy()
    arr = spectra.arrays()
    scores, H = _derivatives(p, arr, _blocks(rows, gates))
    result = diagnose_influence(p, arr, _blocks(rows, gates))
    assert result["influence_valid"], result["influence_note"]
    assert np.isfinite(result["omega_sigma"]) and result["omega_sigma"] > 0
    up = _block(rows, gates, "lc_nodes", "light_curve")
    down = _block(rows, gates, "target_nodes", "targeting")

    def side_terms(point, side, stream):
        mean, cov, *_ = population_moments(point, arr, xp=jnp)
        q, w = side
        if stream:
            half = q.shape[-1] // 2
            sl = slice((stream - 1) * half, stream * half)
            q, w = q[..., sl], w[..., sl]
        delta = q - mean[:, :, None]
        P = jnp.linalg.inv(cov)
        return jax.scipy.special.logsumexp(w - .5 * (delta * (P @ delta)).sum(axis=1), axis=1)

    def terms(point, stream):
        return side_terms(point, up, stream) - side_terms(point, down, stream)

    independent_H = np.asarray(jax.hessian(lambda x: -terms(x, 0).sum())(p))
    independent_score = np.asarray(jax.jacfwd(lambda x: terms(x, 0))(p))
    np.testing.assert_allclose(H, independent_H, rtol=1.e-9, atol=1.e-8)
    np.testing.assert_allclose(scores[:, 0, 0] - scores[:, 1, 0], independent_score, atol=1.e-9)
    V = np.linalg.inv(independent_H)
    np.testing.assert_allclose(result["omega_sigma"], np.sqrt(V[0, 0]), rtol=1.e-8)
    np.testing.assert_allclose(result["omega_delete"], -independent_score @ V[:, 0], atol=1.e-8)
    for side, label in ((up, "lc_omega_error"), (down, "target_omega_error")):
        pooled = jax.jacfwd(lambda point: side_terms(point, side, 0))(p)
        dev = []
        for stream in (1, 2):
            half = jax.jacfwd(lambda point: side_terms(point, side, stream))(p)
            dev.append(abs((half - pooled) @ V[:, 0]))
        np.testing.assert_allclose(result[label], np.max(dev, axis=0), atol=1.e-8)
        assert np.all(result[label] >= 0)

    # Each side and object may have an independent arbitrary constant.
    rng = np.random.default_rng(2)
    shifted = []
    for row in rows:
        modified = {key: value.copy() for key, value in row.items()}
        for table in modified.values():
            table[..., 3] += rng.uniform(-1000., 1000.)
        shifted.append(modified)
    unchanged = diagnose_influence(p, arr, _blocks(shifted, gates))
    assert unchanged["influence_valid"], unchanged["influence_note"]
    for name in ("omega_delete", "lc_omega_error", "target_omega_error", "omega_sigma"):
        np.testing.assert_allclose(unchanged[name], result[name], atol=1.e-7)


def test_invalid_geometry():
    p, spectra, rows, gates = _toy()
    p[0] = BOUNDS[0, 0]
    invalid = diagnose_influence(p, spectra.arrays(), iter(()))
    assert not invalid["influence_valid"] and "bound" in invalid["influence_note"]
    assert np.isnan(invalid["omega_delete"]).all()
    p = np.mean(BOUNDS, axis=1)
    # Flat likelihood for every row: exactly zero gradient and zero Hessian.
    one = spectra.take([0])
    _, top, _ = next(_blocks(rows[:1], gates[:1]))
    bad = diagnose_influence(p, one.arrays(), [(np.array([0]), top, top)])
    assert not bad["influence_valid"] and "Hessian" in bad["influence_note"]
    assert np.isnan(bad["omega_sigma"])
