"""Frozen population proposals for the independent model's two EIV integrals.

The guide affects numerical efficiency only. The final population remains
a parameter of the Hubble fit. No cuts are made on these diagnostics.
"""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtri, log_ndtr, ndtri_exp, softmax
from scipy.stats import qmc
from . import sampler
from .likelihood import Likelihood
from .priors import INDEPENDENT
import warnings
from .fit import diagnostics, reliable

LOG2PI = np.log(2 * np.pi)


@dataclass(frozen=True)
class Guide:
    """Normalized, unbounded trivariate Gaussian in the three EIV coordinates."""

    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self):
        for k in ("mean", "covariance"):
            x = np.array(getattr(self, k), dtype=float, copy=True)
            x.setflags(write=False)
            object.__setattr__(self, k, x)
        if (
            self.mean.shape != (3,)
            or self.covariance.shape != (3, 3)
            or not (
                np.all(np.isfinite(self.mean))
                and np.all(np.isfinite(self.covariance))
                and np.allclose(
                    self.covariance, self.covariance.T, atol=1.0e-13, rtol=1.0e-11
                )
            )
        ):
            raise ValueError("nonfinite or asymmetric population moments")
        L = np.linalg.cholesky(self.covariance)
        object.__setattr__(self, "factor", L)
        object.__setattr__(self, "precision", np.linalg.inv(self.covariance))
        object.__setattr__(self, "constant", -1.5 * LOG2PI - np.log(np.diag(L)).sum())

    @classmethod
    def envelope(cls, references, scale):
        """Moment match a mixture of pilot populations, including between-fit scatter."""
        if not references or not np.isfinite(scale) or scale < 1:
            raise ValueError("need population moments and an inflation factor >= 1")
        center = np.mean([g.mean for g in references], axis=0)
        v = np.mean(
            [
                g.covariance + np.outer(g.mean - center, g.mean - center)
                for g in references
            ],
            axis=0,
        )
        return cls(center, v * scale**2)

    def log_density(self, q):
        e = q - self.mean
        return self.constant - 0.5 * np.sum((e @ self.precision) * e, axis=-1)

    def draw(self, prior, z):
        """Proposal in q with its log density under sequential conditional truncation."""
        if prior.fixed or z.ndim != 2 or z.shape[1] != 3:
            raise ValueError("three independent-model coordinates required")
        lower, upper = (prior.bounds[:, :2] - prior.pivot[:2]) / prior.units[:2]
        noise = np.array(z, float, copy=True)
        # Integrated width is conditional on every previous normal coordinate.
        # A single global rectangle probability would give the wrong density.
        mass = np.zeros(len(z))
        for k in range(2):
            L = self.factor[k]
            loc = self.mean[k] + noise[:, :k] @ L[:k]
            lo = (lower[k] - loc) / L[k]
            hi = (upper[k] - loc) / L[k]
            reverse = lo > 0
            a = np.where(reverse, -hi, lo)
            b = np.where(reverse, -lo, hi)
            lmin, lmax = log_ndtr(a), log_ndtr(b)
            width = lmax + np.log(-np.expm1(lmin - lmax))
            lprob = np.logaddexp(lmin, log_ndtr(z[:, k]) + width)
            lsurv = np.logaddexp(log_ndtr(-b), log_ndtr(-z[:, k]) + width)
            draw = np.where(lprob <= lsurv, ndtri_exp(lprob), -ndtri_exp(lsurv))
            noise[:, k] = np.where(reverse, -draw, draw)
            mass += width
        q = self.mean + noise @ self.factor.T
        return q, self.log_density(q) - mass


class Guided:
    """Replace the interim density in the SMC target, once, at fixed guide."""

    def __init__(self, model, guide):
        if model.prior.fixed:
            raise ValueError("independent two-DRW model required")
        self.model = model
        self.design = model.design
        self.prior = model.prior
        self.guide = guide

    def value(self, u, gradient=False):
        p = self.prior
        X = p.physical(u)
        q = p.coordinates(X)
        delta = p.log_interim(X) - self.guide.log_density(q)
        answer = self.model.cost(X, gradient)
        if not gradient:
            return answer + delta
        v, g = answer
        g = g.copy()
        g[:3] += (q - self.guide.mean) @ self.guide.precision / p.units - (
            X[:3] - p.center[:3]
        ) / np.diag(p.root)[:3] ** 2
        return v + delta, g * p.derivative(u, X)


def table(q, log_weights):
    if log_weights.shape != q.shape[:-1] or q.shape[0] != 2 or q.shape[-1] != 3:
        raise ValueError("expected two equal streams")
    a = np.concatenate(
        [q, (log_weights - np.log(log_weights.size))[..., None]], axis=-1
    )
    if not np.isfinite(a).all():
        raise FloatingPointError("nonfinite node")
    return a


def _normal_nodes(key, power, dim):
    seed = int(np.random.default_rng(key).integers(2**32))
    u = qmc.Sobol(dim, scramble=True, seed=seed).random_base2(power)
    return ndtri(np.clip(u, 1.0e-14, 1.0 - 1.0e-14))


def _targeting(gp, guide, seed, index, power):
    """Integrate the measured contrasts in the same model and physical support."""
    p = gp.prior

    def run(stream):
        z = _normal_nodes([73211, index, seed, stream, power], power, len(p.center))
        q, lprop = guide.draw(p, z[:, :3])
        x = p.physical(p.center + z @ p.root.T)
        x[:, :3] = p.pivot + q * p.units
        return q, gp.log_target(x) - lprop

    return table(*map(np.stack, zip(run(0), run(1))))


def _tilted_targeting(gp, guide, seed, index, power):
    """Learn a tilt in whitened coordinates using only independent pilots.

    A standard normal component is always present. Final draws have the
    exact balance denominator, including the proposal for all nuisances.
    """
    p = gp.prior

    dim = len(p.center)
    zero, eye = np.zeros(dim), np.eye(dim)

    def transform(z):
        q, lprop = guide.draw(p, z[:, :3])
        x = p.physical(p.center + z @ p.root.T)
        x[:, :3] = p.pivot + q * p.units
        return q, x, lprop

    def kernel(z):
        q, x, lprop = transform(z)
        return gp.log_target(x) + guide.log_density(q) - lprop

    steps = 2

    def run(stream):
        proposal = [(zero, eye, 1.0, 0)]
        for j in range(steps + 1):
            pilot = j < steps
            rnd = int(
                np.random.default_rng([73142, seed, index, stream, j, power]).integers(
                    2**32
                )
            )
            z, w = sampler.sample(
                kernel, zero, eye, proposal, rnd, 12 if pilot else power
            )
            if not pilot:
                q = guide.draw(p, z[:, :3])[0]
                return q, w - guide.log_density(q)
            # Temper only to estimate a positive definite pilot covariance when
            # a handful of particles dominate. Never clip a reporting weight.
            beta = 1.0
            while beta > 0.02:
                prob = softmax(beta * w)
                ess = 1 / (prob @ prob)
                if ess >= 96:
                    break
                beta *= 0.8
            loc = prob @ z
            dev = z - loc
            cov = (dev.T * prob) @ dev
            shrink = min(0.75, 100.0 / ess)
            V = (
                (1 - shrink) * cov
                + shrink * np.diag(np.maximum(np.diag(cov), 0.1))
                + 0.002 * eye
            )
            B = np.linalg.cholesky(V)
            proposal = [
                (loc, B, 0.625, 0),
                (loc, 1.1 * B, 0.25, 12),
                (zero, eye, 0.125, 0),
            ]

    return table(*map(np.stack, zip(run(0), run(1))))


@dataclass(frozen=True)
class Check:
    """One trial population with any additional pass probabilities in log space.

    log_pass(q, side) returns one log probability per node. A light curve cut
    affects only "targeting". An independently measured cut affects both sides.
    """

    population: Guide
    log_pass: object = None

    def density(self, nodes, side):
        q = nodes[..., :3]
        value = self.population.log_density(q)
        if self.log_pass is not None:
            loga = np.asarray(self.log_pass(q, side), float)
            if loga.shape != q.shape[:-1] or not (loga <= 0).all():
                raise ValueError(
                    "expected nonpositive log pass probabilities matching the nodes"
                )
            value = value + loga
        return value


def _check_side(a, checks, side, anc=None):
    """Each row is (absolute log split, smaller effective count, peak parent mass)."""
    return np.stack([diagnostics(a[..., 3] + c.density(a, side), anc) for c in checks])


def audit(result, checks):
    """Repeat at the final fitted population, including the actual sample cuts."""
    if (
        str(result["model"]) != INDEPENDENT
        or str(result["schema"]) != "qvc.two-drw.eiv.v1"
    ):
        raise ValueError("expect population tables from the independent two-DRW fit")
    up = _check_side(result["lc_nodes"], checks, "light_curve", result["ancestor"])
    down = _check_side(result["target_nodes"], checks, "targeting")
    return up, down


def _budget(stats, side):
    gap, ess, peak = stats[:, 0].max(), stats[:, 1].min(), stats[:, 2].max()
    if side == "targeting":
        if gap > 0.045 or ess < 460 or peak > 0.016:
            return 14
        if gap > 0.02 or ess < 740 or peak > 0.008:
            return 12
        return 11
    if gap > 0.30 or ess < 20 or peak > 0.15:
        return 14
    if gap > 0.10 or ess < 150 or peak > 0.045:
        return 13
    if gap > 0.04 or ess < 350 or peak > 0.02:
        return 12
    return 11


def _up(guided, z, C, index, seed, power):
    x, w, anc = sampler.draw(guided, z, C, index, seed, power)
    q = guided.prior.coordinates(x)
    return table(q, w - guided.guide.log_density(q)), anc


def _assess(result, checks):
    up, down = audit(result, checks)
    bad = [
        name
        for name, side in [("light curve", up), ("targeting", down)]
        if not all(reliable(a) for a in side)
    ]
    result.update(lc_stats=up, target_stats=down, integration_ok=not bad)
    if bad:
        warnings.warn(
            f"{result['object_id']} unresolved {' and '.join(bad)} integration at pilot populations",
            RuntimeWarning,
        )
    return result


def integrate(design, checks, *, seed=610726, index=None, max_power=14):
    """Build the two fixed integration tables used by the Hubble fit.

    Pass one or more Check objects constructed at pilot population fits.
    The two *new* SMC paths have separate proposals and independent random
    numbers. Only the pilot determines the number of particles. The guide is
    removed even when the pilot equals the fitted population. The original
    Design, posterior for standalone diagnostics and predictions stay separate.
    """
    checks = tuple(checks)
    if not checks or not all(isinstance(c, Check) for c in checks):
        raise ValueError("supply at least one population check")
    if not 11 <= max_power <= 18:
        raise ValueError("need a reporting power between 11 and 18")
    data = design.clean()
    if index is None:
        index = int(data.object_id)
    gp = Likelihood(data, INDEPENDENT)
    refs = [c.population for c in checks]
    guide = Guide.envelope(refs, 1.10)
    target_guide = Guide.envelope(refs, 1.12)
    guided = Guided(gp, guide)
    z, C, meta = sampler.search(guided)
    best = meta["winner"]
    if (
        not np.isfinite(meta["loss"]).all()
        or meta["loss"][best] >= 1.0e69
        or not np.isfinite(meta["grad"][best])
        or meta["grad"][best] > 0.001
        or meta["eig"].min() <= 0.0
    ):
        raise ArithmeticError(f"{data.object_id}: unsuitable MAP mode for SMC")
    a, ancestry = _up(guided, z, C, index, seed, 10)
    up = _check_side(a, checks, "light_curve", ancestry)
    # A distinct pilot scramble controls both the tilt and the targeting budget.
    b = _targeting(gp, target_guide, seed, index, 10)
    down = _check_side(b, checks, "targeting")
    pw = min(max_power, _budget(up, "light_curve"))
    tw = min(max_power, _budget(down, "targeting"))
    a, ancestry = _up(guided, z, C, index, seed, pw)
    proposal = _targeting if tw == 11 else _tilted_targeting
    b = proposal(gp, target_guide, seed, index, tw)
    # If no targeting contrast was measured the marginal likelihood equals
    # one, but integration over bounded support (and any cuts) is still needed.
    result = dict(
        schema="qvc.two-drw.eiv.v1",
        object_id=data.object_id,
        model=INDEPENDENT,
        redshift=data.redshift,
        index=index,
        seed=seed,
        nobs=len(data.time),
        removed=data.removed,
        n_target=len(gp.targets),
        population_pivot=gp.prior.pivot,
        population_units=gp.prior.units,
        lc_nodes=a,
        ancestor=ancestry,
        target_nodes=b,
        source="smc",
        power=pw,
        target_power=tw,
        lc_pilot_stats=up,
        target_pilot_stats=down,
        guide_mean=guide.mean,
        guide_covariance=guide.covariance,
        target_mean=target_guide.mean,
        target_covariance=target_guide.covariance,
        **meta,
    )
    return _assess(result, checks)
