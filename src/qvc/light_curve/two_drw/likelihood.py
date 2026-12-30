"""Exact signed-flux likelihood and its marginal for the targeting observations."""

from functools import cached_property
import numpy as np
from scipy.interpolate import RectBivariateSpline

from . import _native as native
from .priors import DEFAULT_MODEL, MAG, MEAN_CHOL, prior
from .visits import VisitNoise, VISIT_ODDS, EXTRA_NOISE


def _gaussian(delta, covariance):
    L = np.linalg.cholesky(covariance)
    residual = np.linalg.solve(L, delta[..., None])[..., 0]
    return -0.5 * (
        (residual**2).sum(-1) + delta.shape[-1] * np.log(2 * np.pi)
    ) - np.log(L.diagonal(axis1=-1, axis2=-2)).sum(-1)


class Likelihood:
    def __init__(self, design, model=DEFAULT_MODEL):
        # Revalidate indices before constructing the private native buffers.
        # A frozen Design can still hold mutable NumPy arrays.
        if not (
            np.isin(design.band, range(4)).all()
            and np.isin(design.survey, range(3)).all()
        ):
            raise ValueError("invalid survey or band index")
        self.design = design
        self.prior = p = prior(model)
        self.visits = None if p.fixed else VisitNoise(design)
        obs = design.rows
        self.band = design.fixed_bands if p.fixed else design.bands
        if p.fixed:
            # In the fixed model sigma is in magnitudes. The line input is
            # half the total fitted line fraction. Mean levels are marginalized.
            self.band = native.doubles(
                np.c_[
                    self.band[:, 0],
                    np.maximum(self.band[:, 1], 1.0e-5) / MAG,
                    0.5 * self.band[:, 2:6].sum(axis=1) / MAG,
                ]
            )
            obs = native.doubles(np.c_[obs, 0.6 * np.eye(4)[design.band]])
        obs.setflags(write=False)
        self.obs = obs
        self.mixture = bool(design.extra_variance.any())
        self.laws = [obs]
        if self.mixture:
            alt = obs.copy()
            alt[:, 2] += design.extra_variance
            self.laws.append(alt)
        if p.fixed:
            self.laws = [self._fixed_rows(x) for x in self.laws]
        W = design.contrasts
        self.targets = ids = np.flatnonzero(np.any(W != 0, axis=0))
        use = np.any(W != 0, axis=1)
        if len(ids):
            self.projection = native.doubles(
                np.c_[np.r_[np.diff(design.time[use]), 0.0], design.band[use], W[use]]
            )
            w = W[:, ids]
            self.levels = w.T @ np.eye(4)[design.band]
            self.dev = obs[:, 3] @ w
            aux = w.T @ obs[:, 6:]
            self.variance = w.T @ (w * obs[:, 2, None]) + aux @ aux.T
            self.scatter = w.T @ (w * obs[:, 4, None])
            self.extra = w.T @ (w * design.extra_variance[:, None])

    def _fixed_rows(self, obs):
        ix = self.design.band
        x, L, F = self.band[ix].T
        return (
            *(native.doubles(y) for y in (obs[:, 0], L, F, x, obs[:, 2], obs[:, 4])),
            self.design.survey.copy(),
            native.doubles(np.c_[obs[:, 3], obs[:, 6:]]),
        )

    def _matrix(self, x, gradient=False):
        a = native.doubles(x)
        if (
            a.ndim not in (1, 2)
            or a.shape[-1] != len(self.prior.center)
            or (gradient and a.ndim != 1)
            or not np.isfinite(a).all()
        ):
            raise ValueError("expected finite physical parameter vector or batch")
        return np.atleast_2d(a)

    def cost(self, x, gradient=False):
        """Negative log likelihood at physical parameters, including logdet."""
        x = self._matrix(x, gradient)

        def evaluate(table):
            if self.prior.fixed:
                return native.fixed_likelihood(table, x, gradient)
            if self.visits:
                return self.visits.evaluate(table, self.band, x, gradient)
            return native.evaluate(table, self.band, x, gradient)

        y = evaluate(self.laws[0])
        if not self.mixture:
            return y
        z = evaluate(self.laws[1])
        if not gradient:
            return -np.logaddexp(np.log(0.99) - y, np.log(0.01) - z)
        loss = -np.logaddexp(np.log(0.99) - y[0], np.log(0.01) - z[0])
        p = 0.01 * np.exp(loss - z[0])
        return loss, (1 - p) * y[1] + p * z[1]

    def value(self, u, gradient=False):
        x = self.prior.physical(u)
        v = self.cost(x, gradient)
        if gradient:
            return v[0], v[1] * self.prior.derivative(u, x)
        return v

    def log_target(self, physical):
        """Density of the observed targeting contrasts, already in cost()."""
        x = self._matrix(physical)
        if not len(self.targets):
            return np.zeros(len(x))
        v = native.project(self.projection, self.band, x, self.prior.fixed)
        j = 3 if self.prior.fixed else 17
        C = (
            v[:, self.targets, :][:, :, self.targets]
            + self.variance
            + self.scatter * np.exp(2 * x[:, j, None, None])
        )
        y = np.broadcast_to(self.dev, (len(x), len(self.targets)))
        if not self.prior.fixed:
            y = y - np.expm1(x[:, 20:24]) @ self.levels.T

        def projected(cov):
            ll = _gaussian(y, cov)
            if self.mixture:
                ll = np.logaddexp(
                    np.log(0.99) + ll, np.log(0.01) + _gaussian(y, cov + self.extra)
                )
            return ll

        if self.visits and self.visits.target_terms:
            return self.visits.targeting(projected, C)
        return projected(C)

    def visit_record(self, z):
        """Store the exact eligibility and the probability conditional on this MAP."""
        if not self.visits:
            return {}
        v = self.visits
        x = self.prior.physical(self.prior.center + self.prior.root @ z)
        return dict(
            visit_rows=v.rows,
            visit_ids=v.ids,
            visit_groups=v.group,
            visit_scores=v.score,
            visit_odds=VISIT_ODDS,
            visit_extra_sigma=EXTRA_NOISE,
            visit_p_extra_map=v.probabilities(self, self._matrix(x)),
        )

    def matches_visits(self, result):
        """Older unweighted products remain valid when no eligible rows changed."""
        if not self.visits:
            return np.size(result.get("visit_rows", [])) == 0
        v = self.visits
        return (
            np.array_equal(v.rows, result.get("visit_rows"))
            and np.array_equal(v.group, result.get("visit_groups"))
            and np.array_equal(v.ids, result.get("visit_ids"))
            and result.get("visit_odds") == VISIT_ODDS
            and result.get("visit_extra_sigma") == EXTRA_NOISE
        )

    def _exact_jeffreys(self, x):
        if self.prior.fixed:
            raise ValueError("requires the independent response kernel")
        obs = native.doubles(np.c_[self.obs, MEAN_CHOL[self.design.band]])
        obs[:, 3] = 0.0

        at = np.tile(self.prior.physical(self.prior.center), (len(x), 1))
        at[:, :2] = x
        a, b, c = native.information(obs, self.band, at).T
        det = a * c - b * b
        if np.any(det <= 0.0) or not np.isfinite(det).all():
            raise ArithmeticError("non-positive amplitude/time information determinant")
        return 0.5 * np.log(det)

    @cached_property
    def jeffreys_spline(self):
        """Guide for direct prediction. The same guide must be divided out."""
        s, t = np.linspace(-6.5, 2.0, 23), np.linspace(-1.0, 12.0, 33)
        grid = np.stack(np.meshgrid(s, t, indexing="ij"), axis=-1)
        return RectBivariateSpline(
            s, t, self._exact_jeffreys(grid.reshape(-1, 2)).reshape(len(s), len(t))
        )

    def log_jeffreys(self, params):
        """Expected information for log RMS and log T with nominal nuisance parameters.

        Validate interpolation at withheld coordinates. Only use this factor
        for the standalone prediction, never the population likelihood.
        """
        x = np.asarray(params)[..., :2].reshape(-1, 2)
        if len(x) < 800:
            return self._exact_jeffreys(x).reshape(params.shape[:-1])
        logj = self.jeffreys_spline.ev(*x.T)
        test = np.linspace(0, len(x) - 1, 72, dtype=int)
        if np.max(abs(logj[test] - self._exact_jeffreys(x[test]))) > 0.002:
            logj = self._exact_jeffreys(x)
        return logj.reshape(params.shape[:-1])
