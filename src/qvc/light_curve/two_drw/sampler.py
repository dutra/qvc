"""Four full MAP searches followed by independent curved, tempered SMC.

Pilot particles train the proposal only. A triangular transformation
approximates skew near the best mode. The final scrambles use exact
log likelihoods, log Jacobians and fixed resampling times.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp, ndtri, gammaln, gammaincinv
from scipy.stats import qmc


def search(model):
    mu, L = model.prior.center, model.prior.root
    d = len(mu)

    def f(z):
        v, g = model.value(mu + L @ z, True)
        if not np.isfinite(v) or v > 1e95:
            return 1e95, np.zeros_like(z)
        return v + 0.5 * z @ z, L.T @ g + z

    xs = np.zeros((4, d))
    if model.prior.fixed:
        xs[:] = [
            [0] * 6,
            [-0.5, -1, 0.7, 0.5, 0.5, 0.5],
            [0.5, 1.35, -0.7, -0.7, -0.7, -0.7],
            [0.2, -0.55, -1.15, 1.0, 1.0, 1.0],
        ]
    else:
        xs[:, :3] = [
            [0, 0, 0],
            [-0.7, -1.0, 0.65],
            [0.7, 1.0, -0.7],
            [0.75, -0.75, -0.25],
        ]
        xs[:, 3] = [0, -0.85, 0.85, 0.6]
        xs[:, 9] = [0, 0.8, -0.6, 1.0]
        xs[:, 24] = [0.0, -0.8, 0.8, -0.6]
        xs[:, 25] = [0.0, 0.7, -0.5, -1.0]
        # The data initialize only the four mean parameters.
        init = np.clip(
            np.log(np.maximum(model.design.reference_means, 0.01)), -3.0, 3.0
        )
        xs[:, 20:24] = np.linalg.solve(L[20:24, 20:24], init)

    def valid(z):
        if np.max(abs(z)) > 20.0:
            return 1.0e70 * (z @ z), 2.0e70 * z
        return f(z)

    solves = []
    post = []
    counts = []
    for y in xs:
        a = minimize(
            valid, y, method="BFGS", jac=True, options=dict(gtol=5.0e-5, maxiter=180)
        )
        post.append(np.r_[a.fun, np.max(abs(a.jac)), a.nit, a.status])
        cnt = a.nit
        if np.max(abs(a.jac)) > 0.001 or not np.isfinite(a.fun):
            b = minimize(
                valid,
                a.x if np.isfinite(a.fun) else y,
                method="L-BFGS-B",
                jac=True,
                bounds=[(-16.0, 16.0)] * d,
                options=dict(gtol=1.0e-5, ftol=1.0e-14, maxcor=30, maxiter=800),
            )
            cnt += b.nit
            if b.fun <= a.fun + 1.0e-7 or not np.isfinite(a.fun):
                a = b
        counts.append(cnt)
        solves.append(a)
    best = int(np.nanargmin([k.fun for k in solves]))
    s = solves[best]
    z = s.x
    h = 1.0e-4 * np.eye(d)
    F = np.stack([(f(z + u)[1] - f(z - u)[1]) / 2.0e-4 for u in h])
    v, U = np.linalg.eigh((F + F.T) * 0.5)
    if not np.isfinite(v).all():
        raise ArithmeticError("invalid Hessian")
    C = (U / np.maximum(v, 0.24)) @ U.T
    meta = dict(
        starts=xs,
        loss=[m.fun for m in solves],
        modes=[m.x for m in solves],
        ok=[m.success for m in solves],
        status=[m.status for m in solves],
        grad=[abs(m.jac).max() for m in solves],
        winner=best,
        eig=v,
        its=counts,
        initstatus=post,
    )
    return z, C, meta


def components(z, B):
    return [(z, B, 0.75, 0), (z, B * 1.04, 0.1875, 16), (z, B * 1.13, 0.0625, 6)]


def sample(gp, mu, L, comps, rnd, power):
    d = L.shape[1]
    u = qmc.Sobol(d + 2, scramble=True, seed=int(rnd)).random_base2(power)
    r = np.clip(u[:, 1:], 1e-14, 1.0 - 1e-14)
    t = ndtri(r[:, :d])
    X = np.empty_like(t)
    c = 0
    for cen, B, wt, df in comps:
        ix = (u[:, 0] >= c) & (u[:, 0] < c + wt)
        c += wt
        v = t[ix]
        if df > 0:
            v = v * np.sqrt((df / 2) / gammaincinv(df / 2, r[ix, -1:]))
        X[ix] = cen + v @ B.T
    if c != 1:
        raise ValueError("invalid mixture mass")
    logq = []
    for cen, B, wt, df in comps:
        rr = np.sum(((X - cen) @ np.linalg.inv(B).T) ** 2, 1)
        norm = np.log(wt) - np.log(B.diagonal()).sum()
        if df > 0:
            logq.append(
                norm
                + gammaln((df + d) / 2)
                - gammaln(df / 2)
                - 0.5 * d * np.log(df * np.pi)
                - 0.5 * (d + df) * np.log1p(rr / df)
            )
        else:
            logq.append(norm - 0.5 * d * np.log(2 * np.pi) - 0.5 * rr)
    ll = gp(mu + X @ L.T)
    lw = ll - logsumexp(logq, axis=0) - 0.5 * ((X**2).sum(1) + d * np.log(2 * np.pi))
    if not np.isfinite(lw).all():
        raise ArithmeticError("invalid pilot density")
    return X, lw


def adaptprop(z, B, u, w):
    q = softmax(w)
    # Bound leverage only during adaptation. The reporting integrals are fresh.
    v = np.minimum(q, np.partition(q, -36)[-36] * 4)
    v /= v.sum()
    y = v @ u
    Q = (u - y).T @ (v[:, None] * (u - y))
    frac = np.clip(80 * (v @ v), 0.015, 0.5)
    C = (1.0 - frac) * Q + frac * (B @ B.T)
    G = np.linalg.cholesky(C)
    return [
        (y, G, 0.625, 0),
        (y, G * 1.03, 0.25, 20),
        (z, B, 0.0625, 12),
        (y, G * 1.08, 0.0625, 7),
    ]


def curvature(df, H, h=0.003):
    D = len(H)
    basis = h * np.eye(D)
    idx = np.tril_indices(D)
    S = df(np.zeros(D))
    J = np.stack([df(v) for v in basis])
    raw = np.stack([df(basis[i] + basis[j]) for i, j in zip(*idx)])
    V = (raw + S - J[idx[0]] - J[idx[1]]) / h**2
    T = np.zeros((D, D, D))
    T[idx] = V
    T[idx[::-1]] = V
    T = (T + T.transpose(0, 2, 1) + T.transpose(2, 0, 1)) / 3.0
    if not np.isfinite(T).all():
        raise ArithmeticError("nonfinite third derivative")
    return T


def law(t, strength):
    # Strictly triangular shift, positive scale and a monotone scalar skew.
    # For a standard Gaussian, the first-order change in log density is
    # u dot v - div v. Cross terms and scalar skew reproduce the cubic at
    # first order. Smoothly limit large extrapolations of the proposal.
    D = len(t)
    k, i, j = np.indices(t.shape)
    co = t * ((i < k) & (j < k)) * 0.5
    v, w = np.tril_indices(D)
    mat = (co[:, v, w] * np.where(v == w, 1.0, 2.0)).T
    scl = np.tril(np.einsum("iij->ij", t), -1) * 0.5
    c = 0.184 * np.tanh(np.einsum("iii->i", t) / 6 / 0.184)
    return mat * strength, scl.T * strength, c * strength, v, w


def forward(y, z, H, coeff):
    mat, S, c, I, J = coeff
    # The forward shift and log scale for component j use components < j.
    # The marginal map has derivative 1 + 4*c*tanh(x/2) > 0 at all x.
    r = 3.6 * np.tanh(y / 3.6)
    du = (r[:, I] * r[:, J]) @ mat
    s = 0.76 * np.tanh((r @ S) / 0.76)
    u = 2.0 + 8.0 * (np.logaddexp(y * 0.5, -y * 0.5) - np.log(2.0))
    x = (y + c * u) * np.exp(s) + 4.0 * np.tanh(du / 4.0)
    lj = (
        s.sum(axis=1)
        + np.log1p(4.0 * c * np.tanh(y * 0.5)).sum(axis=1)
        + np.linalg.slogdet(H)[1]
    )
    return z + x @ H.T, lj


def bridge(model, z, C, seed):
    m, L = model.prior.center, model.prior.root
    D = len(m)
    # Order weak lag and response directions before the measured means.
    order = (
        np.arange(D)
        if model.prior.fixed
        else np.r_[3:9, 9:15, 15, 16, 24, 25, 1, 2, 0, 17:24]
    )
    P = L @ np.linalg.cholesky(C)
    G = np.linalg.cholesky(P[order] @ P[order].T)[np.argsort(order)]
    H = np.linalg.solve(L, G)

    def gradient(v):
        w = z + H @ v
        return -model.value(m + L @ w, True)[1] @ G - w @ H

    coeff = law(curvature(gradient, H), 0.84)

    def convert(t):
        if len(t) <= 2048:
            return forward(t, z, H, coeff)
        return tuple(
            np.concatenate(items)
            for items in zip(
                *[forward(t[k : k + 2048], z, H, coeff) for k in range(0, len(t), 2048)]
            )
        )

    def target(t):
        x, j = convert(t)
        return -model.value(m + x @ L.T) + 0.5 * np.sum(t * t - x * x, axis=1) + j

    prop = components(np.zeros(D), np.eye(D))
    for k in (11, 12):
        rnd = int(np.random.default_rng([*seed, k]).integers(2**32))
        u, w = sample(target, np.zeros(D), np.eye(D), prop, rnd, k)
        prop = adaptprop(np.zeros(D), np.eye(D), u, w)
    loc, B = prop[0][:2]
    return (loc, 1.05 * B), target, convert


def anneal(proposal, target, key, power):
    """Temper from the proposal to the posterior using reversible pCN moves."""
    loc, L = proposal
    n = 2**power
    rng = np.random.default_rng(key)
    u = qmc.Sobol(
        len(loc), scramble=True, seed=int(rng.integers(2**32))
    ).random_base2(power)
    y = ndtri(np.clip(u, 1.0e-14, 1.0 - 1.0e-14))
    logdet = np.log(np.diag(L)).sum()

    def evaluate(y):
        x = loc + y @ L.T
        return target(x) + 0.5 * np.sum(y * y - x * x, 1) + logdet

    r = evaluate(y)
    bounds = np.linspace(0.0, 1.0, 9) ** 1.5
    w = np.zeros(n)
    ancestors = np.arange(n)
    logz = 0.0
    for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        w += (b - a) * r
        if b == 1.0:
            break
        if j % 2 == 0:
            logz += logsumexp(w) - np.log(n)
            cdf = np.cumsum(softmax(w))
            cdf[-1] = 1.0
            ix = np.searchsorted(cdf, (np.arange(n) + rng.random(n)) / n)
            y, ancestors, r = y[ix], ancestors[ix], r[ix]
            w = np.zeros(n)
        step = min(0.97, 0.62 / np.sqrt(0.16 + b))
        u = np.sqrt(1.0 - step**2) * y + step * rng.normal(size=y.shape)
        rp = evaluate(u)
        ok = np.log(rng.random(n)) < b * (rp - r)
        y[ok] = u[ok]
        r[ok] = rp[ok]
    return loc + y @ L.T, logz + w, ancestors


def draw(model, z, C, index, seed, power):
    if not 6 <= power <= 18:
        raise ValueError("SMC power must be in [6,18]")
    prop, target, convert = bridge(
        model, z, C, [120401, seed, index, (power - 12) % 65536]
    )
    result = []
    for stream in range(2):
        key = [seed, index, stream, power, 1, 293021]
        x, w, anc = anneal(prop, target, key, power)
        u = model.prior.center + convert(x)[0] @ model.prior.root.T
        result.append((model.prior.physical(u), w, anc))
    X, W, roots = map(np.stack, zip(*result))
    if not np.isfinite(X).all() or not np.isfinite(W).all():
        raise ArithmeticError("nonfinite SMC integral")
    return X, W, roots
