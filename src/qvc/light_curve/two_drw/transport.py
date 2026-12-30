"""Importance proposal for curved and multimodal independent two-DRW light curves.

Learn conditional locations and scales from pilot points only. All transforms
are triangular in the whitened coordinates. The input points can be correlated,
or have the wrong mode proportions. Neither their frequencies nor their
energies are used as integration weights.
"""

import numpy as np
from scipy.special import logsumexp, softmax, ndtri
from scipy.stats import qmc

# Fit the four means first, then delays, line gains, continuum and noise.
_ORDER = np.r_[20:24, 3:9, 9:15, 15:20, 24:26, 0:3]
_CHUNK = 1536


def _clip(z):
    # Bound only the regressors. Gaussian innovations have unbounded support.
    return 4.5 * np.tanh(z / 4.5)


def _products(v, i, j):
    return (v[:, i] * v[:, j] - (i == j)) / np.sqrt(1 + (i == j))


def _split(x):
    """Use the clearest separated coordinate, including flux levels and lags.

    Equal proposal mass covers either solution. The full likelihood ratio,
    including the proposal density, determines the integrated probability.
    """
    best = 3.5
    axis = -1
    groups = (x,)
    for k in range(x.shape[1]):
        u = x[:, k]
        a, b = u.min(), u.max()
        if b <= a:
            continue
        for _ in range(30):
            use = u < (a + b) * 0.5
            if use.all() or not use.any():
                break
            a, b = u[use].mean(), u[~use].mean()
        if min(use.sum(), (~use).sum()) < 8 * x.shape[1]:
            continue
        scale = np.sqrt(0.5 * (u[use].var() + u[~use].var()))
        if scale > 0 and b - a > best * scale:
            best = (b - a) / scale
            groups = (x[use], x[~use])
            axis = k
    return groups, axis


class _Map:
    """Conditional location is quadratic and log scale is linear in previous features.

    If x = m + L u and u_j = a_j(u_<j) + exp(b_j(u_<j)) z_j,
    the absolute log determinant is log|L| + sum b_j.
    """

    def __init__(self, x):
        self.m = x.mean(axis=0)
        cov = np.cov(x[:, _ORDER].T)
        # Repeated SMC parents or a stuck pilot can leave whole directions
        # unmeasured. Give only those directions finite proposal support.
        # This changes h, which is divided out, never a likelihood covariance.
        eig, vectors = np.linalg.eigh(cov)
        lost = eig < 1.0e-10 * max(1.0, eig[-1])
        if lost.any():
            cov += (vectors[:, lost] * (0.25 - eig[lost])) @ vectors[:, lost].T
        self.root = np.linalg.cholesky(cov)[np.argsort(_ORDER)]
        self.precision_root = np.linalg.inv(self.root)
        self.logdet = np.linalg.slogdet(self.root)[1]
        u = (x - self.m) @ self.precision_root.T
        n, d = u.shape
        q = _clip(u)
        i, j = self.indices = np.tril_indices(d)
        products = _products(q, i, j)
        self.slope = np.zeros((d, d))
        self.loc = np.zeros((len(i), d))
        self.bias = np.zeros(d)
        for k in range(1, d):
            y = u[:, k]
            data = products[:, i < k]
            # Shrink noisy cross terms before fitting on the surviving columns.
            score = data.T @ y
            noise = np.sqrt((data.T**2) @ np.minimum(y * y, 9.0))
            score = np.sign(score) * np.maximum(0.0, abs(score) - 1.5 * noise)
            use = np.flatnonzero(score)
            if len(use):
                J = data[:, use]
                ridge = 9.0 * np.sqrt(min(n, 5000)) * np.eye(len(use))
                c = np.linalg.solve(J.T @ J + ridge, score[use])
                self.loc[use, k] = c
                y = y - J @ c
            r = np.minimum(y * y, 9.0)
            if r.mean() < 1.0e-14:
                # No empirical scale is available on a collapsed coordinate.
                continue
            v = (q[:, :k].T @ (0.5 * (r / r.mean() - 1.0))) / n
            self.slope[:k, k] = (
                np.sign(v) * np.maximum(0.0, abs(v) - 0.75 / np.sqrt(n)) * 0.78
            )
            y = y * np.exp(-0.8 * np.tanh(q[:, :k] @ self.slope[:k, k] / 0.8))
            self.bias[k] = np.log(
                max(0.2, y.std(ddof=1) * np.sqrt(1.0 + len(use) / n * 0.7))
            )
        if not np.isfinite(self.bias).all():
            raise ArithmeticError("nonfinite conditional scale")

    def inverse(self, x):
        u = (x - self.m) @ self.precision_root.T
        q = _clip(u)
        shift = _products(q, *self.indices) @ self.loc
        logs = self.bias + 0.8 * np.tanh(q @ self.slope / 0.8)
        return (u - shift) * np.exp(-logs), logs.sum(1) + self.logdet

    def forward(self, z):
        u = np.empty_like(z)
        q = np.empty_like(z)
        i, j = self.indices
        for k in range(z.shape[1]):
            coef = self.loc[:, k]
            active = coef != 0
            shift = _products(q, i[active], j[active]) @ coef[active]
            logs = self.bias[k] + 0.8 * np.tanh(q[:, :k] @ self.slope[:k, k] / 0.8)
            u[:, k] = shift + z[:, k] * np.exp(logs)
            q[:, k] = _clip(u[:, k])
        return self.m + u @ self.root.T


class Proposal:
    """Full-support mixture with an exact density and reversible refresh."""

    def __init__(self, pilot):
        x = np.asarray(pilot, dtype=float)
        if (
            x.ndim != 2
            or len(x) < 256
            or x.shape[1] != len(_ORDER)
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "need a finite pilot matrix of at least 256 points and 26 columns"
            )
        groups, self.split_axis = _split(x)
        self.maps = tuple(_Map(group) for group in groups)
        self.scale = np.array([0.935, 1.02, 1.23])
        prob = np.array([0.375, 0.50, 0.125]) / len(groups)
        self.mass = np.tile(prob, len(groups))
        self.base = np.log(prob) - x.shape[1] * (
            np.log(self.scale) + 0.5 * np.log(2 * np.pi)
        )

    def _score(self, x):
        parts = []
        for mapping in self.maps:
            z, ld = mapping.inverse(x)
            parts.append(
                self.base - 0.5 * (z * z).sum(1)[:, None] / self.scale**2 - ld[:, None]
            )
        return np.concatenate(parts, axis=1)

    def score(self, x):
        return np.concatenate(
            [self._score(x[j : j + _CHUNK]) for j in range(0, len(x), _CHUNK)]
        )

    def draw(self, indices, noise, old=None, rho=1.0):
        out = np.empty_like(noise)
        k = len(self.scale)
        for j, mapping in enumerate(self.maps):
            use = np.flatnonzero(indices // k == j)
            for off in range(0, len(use), _CHUNK):
                i = use[off : off + _CHUNK]
                z = rho * noise[i] * self.scale[indices[i] % k, None]
                if old is not None:
                    z += np.sqrt(1 - rho**2) * mapping.inverse(old[i])[0]
                out[i] = mapping.forward(z)
        return out

    def initial(self, u):
        indices = np.searchsorted(self.mass.cumsum(), u[:, 0])
        return self.draw(indices, ndtri(np.clip(u[:, 1:], 1.0e-14, 1.0 - 1.0e-14)))

    def refresh(self, x, log_mix, rng, step, beta):
        if step % 4 == 0:
            # A global independent proposal also connects distinct lag modes.
            ix = np.searchsorted(self.mass.cumsum(), rng.random(len(x)))
            return self.draw(ix, rng.normal(size=x.shape))
        cp = softmax(log_mix, axis=1).cumsum(1)[:, :-1]
        ix = (rng.random((len(x), 1)) > cp).sum(1)
        return self.draw(
            ix, rng.normal(size=x.shape), x, min(0.96, 0.5 / np.sqrt(0.12 + beta))
        )


def sample(proposal, density, key, power, steps):
    """Bridge fixed proposal h to a target f on R^26, retaining original ancestry.

    The refresh is reversible for h, so at beta the log Metropolis ratio
    is beta times the change in log(f/h). Resampling accumulates its normalizer.
    No weight truncation or adaptive stopping on the final two streams.
    """
    if not 6 <= power <= 18 or steps < 6:
        raise ValueError("invalid SMC budget")
    n = 2**power
    rng = np.random.default_rng(key)
    u = qmc.Sobol(
        len(_ORDER) + 1, scramble=True, seed=int(rng.integers(2**32))
    ).random_base2(power)
    x = proposal.initial(u)

    def ratio(v):
        base = proposal.score(v)
        value = density(v) - logsumexp(base, axis=1)
        if not np.isfinite(value).all():
            raise FloatingPointError("invalid transformed log ratio")
        return value, base

    r, b = ratio(x)
    roots = np.arange(n)
    z = 0.0
    w = np.zeros(n)
    accept = []
    ladder = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, steps + 1))
    for j, (a, t) in enumerate(zip(ladder[:-1], ladder[1:]), 1):
        w += (t - a) * r
        if j == steps:
            break
        if j in (steps // 3, 2 * steps // 3, steps - 2):
            z += logsumexp(w) - np.log(n)
            cdf = softmax(w).cumsum()
            cdf[-1] = 1.0
            sel = np.searchsorted(cdf, (np.arange(n) + rng.random(n)) / n)
            x, r, b, roots = x[sel], r[sel], b[sel], roots[sel]
            w.fill(0.0)
        other = proposal.refresh(x, b, rng, j, t)
        rn, bn = ratio(other)
        take = np.log(rng.random(n)) < t * (rn - r)
        x[take] = other[take]
        r[take] = rn[take]
        b[take] = bn[take]
        accept.append(take.mean())
    return x, z + w, roots, np.asarray(accept)
