"""Dispersed proposal pilots for difficult light curves.

Four transformed NUTS chains supply locations for a transport proposal.
Only fresh, annealed importance samples estimate probabilities. Failed
exploration must never be interpreted as a posterior constraint.
"""

import numpy as np
from scipy.special import logit, expit, log_expit
from .sampler import law, curvature, forward
from .refinement import physical

D = 26


def _precondition(model, g, v0, C, modes):
    """Whiten logits around the MAP, retaining derivatives of both Jacobians."""
    p = model.prior
    center, root = p.center, p.root
    low = p.bounds[0, :2]
    width = p.bounds[1, :2] - low
    a = center + root @ v0
    X = p.physical(a)
    z = v0.copy()
    # A saturated Gaussian CDF can round the optimizer's endpoint to the
    # exact bound. Recenter its preconditioner, leaving the target intact.
    ratio = (X[:2] - low) / width
    inside = (ratio > 1e-10) & (ratio < 1.0 - 1e-10)
    z[:2] = logit(np.clip(ratio, 1e-10, 1.0 - 1e-10))
    scale = np.ones(D)
    scale[:2] = (
        root.diagonal()[:2]
        * p.derivative(a, X)[:2]
        / (width * expit(z[:2]) * expit(-z[:2]))
    )
    scale[:2] = np.where(inside, scale[:2], 1.0)
    B = scale[:, None] * np.linalg.cholesky(C)

    def calc(y):
        x = z + B @ y
        if not np.isfinite(x).all() or abs(x[2:]).max() > 16 or abs(x[:2]).max() > 50:
            return np.r_[1.0e35 + y @ y, 2 * y]
        physical_point = physical(p, x)
        v, lgrad = model.cost(physical_point, True)
        if not np.isfinite(v) or v > 1.0e90 or not np.isfinite(lgrad).all():
            return np.r_[1.0e35 + y @ y, 2 * y]
        q = p.coordinates(physical_point)
        penalty = (
            0.5 * x[3:] @ x[3:]
            - g.log_density(q)
            - (log_expit(x[:2]) + log_expit(-x[:2]) + np.log(width / p.units[:2])).sum()
        )
        deriv = p.derivative(center + root @ x, physical_point)
        lgrad = lgrad.copy()
        lgrad[:3] += g.precision @ (q - g.mean) / p.units
        dl = root.T @ (lgrad * deriv)
        dl[:2] = (
            lgrad[:2] * width * expit(x[:2]) * expit(-x[:2]) + 2 * expit(x[:2]) - 1.0
        )
        dl[3:] += x[3:]
        return np.r_[v + penalty, dl @ B]

    Z0 = np.array(modes, dtype=float, copy=True)
    A = p.physical(center + Z0 @ root.T)
    Z0[:, :2] = logit(np.clip((A[:, :2] - low) / width, 1e-10, 1 - 1e-10))
    return calc, dict(center=z, B=B, offset=np.linalg.solve(B, (Z0 - z).T).T)


def _curve(z, coeff, back=None):
    """Scalar version of sampler.forward with the reverse-mode derivative."""
    mat, S, c, I, J = coeff
    r = 3.6 * np.tanh(z / 3.6)
    a = (r[I] * r[J]) @ mat
    b = r @ S
    h = np.tanh(b / 0.76)
    f = np.tanh(a / 4.0)
    e = np.exp(0.76 * h)
    w = z + c * (2.0 + 8.0 * (np.logaddexp(0.5 * z, -0.5 * z) - np.log(2.0)))
    t = np.tanh(z / 2.0)
    d = 1.0 + 4.0 * c * t
    x = w * e + 4.0 * f
    logj = 0.76 * h.sum() + np.log(d).sum()
    if back is None:
        return x, logj
    cost = back(x)
    g = cost[1:]
    # for -log p(x) - log|dx/dz|.
    da = mat @ (g * (1.0 - f * f))
    dr = S @ ((g * w * e - 1.0) * (1.0 - h * h))
    dr += np.bincount(I, r[J] * da, len(z)) + np.bincount(J, r[I] * da, len(z))
    dz = g * d * e - 2.0 * c * (1 - t * t) / d + (1 - (r / 3.6) ** 2) * dr
    return np.r_[cost[0] - logj, dz]


def _reverse(x, coeff):
    # triangular with derivative bounded away from zero
    from scipy.optimize import brentq

    z = np.zeros_like(x)
    for j, v in enumerate(x):

        def f(t):
            z[j] = t
            return _curve(z, coeff)[0][j] - v

        z[j] = brentq(f, -1.0e5, 1.0e5)
    if not np.allclose(_curve(z, coeff)[0], x, atol=1.0e-8):
        raise ArithmeticError("Invalid pilot inverse")
    return z


def _parabolic(calc, meta, amount):
    order = np.r_[3:9, 9:15, 15, 16, 24, 25, 1, 2, 0, 17:24]
    B = meta["B"]
    O = np.linalg.solve(B, np.linalg.cholesky(B[order] @ B[order].T)[np.argsort(order)])
    if not np.allclose(O.T @ O, np.eye(len(O)), atol=5.0e-9):
        raise ArithmeticError("Invalid whitening")

    def cost(x):
        u = calc(O @ x)
        return np.r_[u[0], u[1:] @ O]

    coeff = law(curvature(lambda v: -cost(v)[1:], O), amount)

    def transport(z):
        return _curve(z, coeff, cost)

    def raw(y):
        X, lj = forward(y, np.zeros(len(B)), O, coeff)
        return meta["center"] + X @ B.T, lj

    o = []
    for x in meta["offset"]:
        v = _reverse(O.T @ x, coeff)
        o.append(v)
    meta.update(offset=np.array(o), curvature=amount)
    return transport, raw


def kernel(model, guide, mode, cov, modes):
    calc, state = _precondition(model, guide, mode, cov, modes)
    target, raw = _parabolic(calc, state, 0.42)
    return target, raw, state["offset"]


def explore(model, guide, mode, cov, modes, key, *, warmup=384, draws=768):
    """Explore four MAP basins. These draws only inform proposal geometry.

    The CPU kernel calls the native state-space adjoint. Chains are run
    serially inside each object so the caller controls outer parallelism.
    """
    import jax
    import jax.numpy as jnp
    from numpyro.infer.hmc import hmc

    if np.shape(modes) != (4, D) or min(warmup, draws) < 64:
        raise ValueError("Need the four independent modes and sufficient pilot draws")
    fun, raw, offset = kernel(model, guide, mode, cov, modes)

    def evaluate(y):
        return jax.pure_callback(
            lambda v: fun(np.asarray(v)), jax.ShapeDtypeStruct((D + 1,), jnp.float64), y
        )

    @jax.custom_vjp
    def value(y):
        return evaluate(y)[0]

    def fwd(y):
        v = evaluate(y)
        return v[0], v[1:]

    value.defvjp(fwd, lambda grad, u: (grad * u,))
    init, step = hmc(potential_fn=value, algo="NUTS")

    @jax.jit
    def run(seed, y):
        state = init(
            y,
            warmup,
            0.18,
            target_accept_prob=0.94,
            max_tree_depth=10,
            rng_key=jax.random.PRNGKey(seed),
        )

        def next_state(q, _):
            r = step(q)
            return r, (r.z, r.num_steps, r.diverging)

        return jax.lax.scan(next_state, state, None, length=warmup + draws)[1]

    cloud = []
    seeds = []
    stats = []
    with jax.experimental.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        for j, h in enumerate((0.2, 0.45, 0.6, 0.9)):
            rng = np.random.default_rng([*key, 83971, j])
            seed = int(rng.integers(2**31))
            start = offset[j] + h * rng.normal(size=D)
            if not np.isfinite(fun(start)).all() or fun(start)[0] >= 1.0e33:
                raise ArithmeticError("Invalid NUTS starting point")
            y, steps, div = map(np.asarray, run(seed, jnp.asarray(start)))
            points, _ = raw(y[warmup:])
            if not np.isfinite(points).all():
                raise FloatingPointError("Nonfinite NUTS pilot")
            cloud.append(points)
            stats.append(
                [
                    div[warmup:].sum(),
                    (steps[warmup:] >= 1023).sum(),
                    steps[warmup:].mean(),
                ]
            )
            seeds.append(seed)
    return np.concatenate(cloud), dict(
        pilot_seeds=np.array(seeds),
        pilot_diagnostics=np.asarray(stats),
        pilot_warmup=warmup,
        pilot_draws=draws,
    )
