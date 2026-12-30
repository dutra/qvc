"""Local influence of objects and integration streams for a fixed EIV fit."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from .conditional_population import BOUNDS, NAMES, SCALE, population_moments


def _natural(p, arrays, center):
    mean, cov, *_ = population_moments(p, arrays, xp=jnp)
    precision = jnp.linalg.inv(cov)
    # Center is fixed at the fitted Gaussian mean during differentiation.
    return jnp.concatenate((
        jnp.einsum("nij,nj->ni", precision, mean - center),
        -.5 * jnp.diagonal(precision, axis1=-2, axis2=-1),
        -precision[:, (0, 0, 1), (1, 2, 2)],
    ), axis=1)


@jax.jit
def _jets(p, arrays, center):
    return (
        jax.jacfwd(_natural)(p, arrays, center),
        jax.jacfwd(jax.jacfwd(_natural))(p, arrays, center),
    )


def _row_derivatives(nodes, weight, mean, precision, jac, hess):
    """Pooled and half-stream scores, pooled positive log likelihood Hessian.

    Gaussian normalization terms are omitted since the two sides share them.
    The half-stream scores use their own normalization of the fixed weights.
    """
    x = np.asarray(nodes, dtype=float).T - mean
    weight = np.asarray(weight, dtype=float)
    if not np.isfinite(x).all() or np.isnan(weight).any() or np.isposinf(weight).any():
        raise ValueError("Invalid integration nodes or weights")
    lw = weight - .5 * np.sum((x @ precision) * x, axis=1)
    half = len(x) // 2
    if not (np.isfinite(lw[:half]).any() and np.isfinite(lw[half:]).any()):
        raise ValueError("Each independent stream needs finite integration mass")
    f = np.concatenate((x, x**2, x[:, (0, 0, 1)] * x[:, (1, 2, 2)]), axis=1)
    prob = np.exp(lw - logsumexp(lw))
    avg = prob @ f
    delta = f - avg
    cov = delta.T @ (prob[:, None] * delta)
    score = np.empty((3, jac.shape[-1]))
    score[0] = avg @ jac
    for stream, sl in enumerate((slice(0, half), slice(half, None)), 1):
        local = np.exp(lw[sl] - logsumexp(lw[sl]))
        score[stream] = (local @ f[sl]) @ jac
    return score, jac.T @ cov @ jac + np.einsum("a,ajk->jk", avg, hess)


def _derivatives(p, arrays, side_blocks):
    """Use one node table at a time and chunk the small AD calculation."""
    mean, cov, *_ = population_moments(p, arrays)
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise ArithmeticError("Nonfinite Gaussian population moments")
    np.linalg.cholesky(cov)
    precision = np.linalg.inv(cov)
    n, d = len(mean), len(p)
    jac = np.empty((n, 9, d))
    hess = np.empty((n, 9, d, d))
    for start in range(0, n, 128):
        sl = slice(start, start + 128)
        jac[sl], hess[sl] = _jets(p, tuple(a[sl] for a in arrays), mean[sl])
    if not np.isfinite(jac).all() or not np.isfinite(hess).all():
        raise ArithmeticError("Nonfinite Gaussian natural parameter derivatives")

    scores = np.empty((n, 2, 3, d))
    H = np.zeros((d, d))
    seen = np.zeros(n, dtype=bool)
    for indices, up, down in side_blocks:
        indices = np.asarray(indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Invalid population influence block indices")
        if len(indices) == 0 or np.any(indices < 0) or np.any(indices >= n):
            raise ValueError("Invalid population influence block indices")
        if np.any(seen[indices]) or len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate objects in population influence blocks")
        seen[indices] = True
        for side, (q, w) in enumerate((up, down)):
            if (q.ndim != 3 or q.shape[:2] != (len(indices), 3)
                    or w.shape != (len(indices), q.shape[-1])
                    or q.shape[-1] < 2 or q.shape[-1] % 2):
                raise ValueError("Expected equally sized integration streams")
            # Transfer each small block once, including for GPU-resident fits.
            q, w = np.asarray(q), np.asarray(w)
            for j, i in enumerate(indices):
                scores[i, side], row_H = _row_derivatives(
                    q[j], w[j], mean[i], precision[i], jac[i], hess[i])
                H += row_H if side == 1 else -row_H
    if not seen.all():
        raise ValueError("Missing objects in population influence blocks")
    if not np.isfinite(scores).all() or not np.isfinite(H).all():
        raise ArithmeticError("Nonfinite population score or Hessian")
    return scores, H


def diagnose_influence(p, arrays, side_blocks):
    """Estimate signed deletion and separate numerical stream sensitivity.

    The blocks pair (indices, light_curve, targeting), where each side has
    (nodes, log_weight) from the actual fitted integration tables, including
    any fixed selection gates. Arrays and returned row vectors use the
    original spectral order. Invalid curvature, derivative consistency or
    active parameter bounds produce NaN estimates and an explanatory note.

    These are local estimates at the fixed-table optimum. They assume
    locally unconstrained, positive definite nuisance-profiled curvature.
    Stream differences cannot identify support missed by both streams.
    """
    n = len(arrays[0])
    invalid = dict(omega_delete=np.full(n, np.nan), lc_omega_error=np.full(n, np.nan),
                   target_omega_error=np.full(n, np.nan), omega_sigma=float("nan"),
                   influence_valid=False)
    p = np.asarray(p, dtype=float)
    if p.shape != (len(NAMES),) or not np.isfinite(p).all() or not n:
        return dict(invalid, influence_note="Invalid population parameter vector or empty sample")
    if np.any(np.min((p[:, None] - BOUNDS) * np.array([1, -1]), axis=1) / SCALE < 1.e-5):
        return dict(invalid, influence_note="Population parameter at or near a bound")
    try:
        scores, H = _derivatives(p, arrays, side_blocks)
        score = scores[:, 0, 0] - scores[:, 1, 0]
        # The production optimizer accepts projected gradient <= 1e-3.
        # For a fully interior mode this is the scaled gradient norm.
        if np.max(abs(score.sum(axis=0) * SCALE)) > 1.e-3:
            return dict(invalid, influence_note="Fixed-table score inconsistent with an interior optimum")
        scaled = SCALE[:, None] * H * SCALE
        if not np.allclose(scaled, scaled.T, rtol=1.e-9, atol=1.e-8):
            return dict(invalid, influence_note="Asymmetric population Hessian")
        scaled = .5 * (scaled + scaled.T)
        eig = np.linalg.eigvalsh(scaled)
        if eig[0] <= 0 or eig[0] < 1.e-12 * eig[-1]:
            return dict(invalid, influence_note="Population Hessian is indefinite or ill-conditioned")
        cholesky = np.linalg.cholesky(scaled)
        unit = np.zeros(len(p))
        unit[0] = SCALE[0]
        projection = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, unit)) * SCALE
        if (not np.isfinite(projection).all() or projection[0] <= 0
                or not np.allclose(scaled @ (projection / SCALE), unit, rtol=1.e-7, atol=1.e-8)):
            return dict(invalid, influence_note="Inconsistent inverse population curvature")
        projected = scores @ projection
        deletion = -(score @ projection)
        errors = np.max(abs(projected[:, :, 1:] - projected[:, :, :1]), axis=2)
        if not np.isfinite(deletion).all() or not np.isfinite(errors).all():
            return dict(invalid, influence_note="Nonfinite projected population influence")
        return dict(omega_delete=deletion, lc_omega_error=errors[:, 0],
                    target_omega_error=errors[:, 1], omega_sigma=float(np.sqrt(projection[0])),
                    influence_valid=True, influence_note="Local fixed-table curvature and stream sensitivity")
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(invalid, influence_note=f"Population influence unavailable: {exc}")
