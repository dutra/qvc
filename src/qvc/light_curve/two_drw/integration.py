"""Frozen population proposals for the independent model's two EIV integrals.

The guide affects numerical efficiency only. The final population remains
a parameter of the Hubble fit. No cuts are made on these diagnostics.
"""

from dataclasses import dataclass
import numpy as np
from scipy.special import log_expit, ndtr, ndtri, log_ndtr, ndtri_exp, softmax
from scipy.stats import qmc
from . import sampler, refinement
from .likelihood import Likelihood
from .priors import INDEPENDENT, require_current_prior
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


def guide_overlap(mean, cov, guide_mean, guide_cov):
    """Bhattacharyya coefficient of normalized Gaussian distributions.

    Leading dimensions broadcast; the final two covariance axes describe
    the same coordinates as the final mean axis.
    """
    mean, cov, guide_mean, guide_cov = map(
        lambda a: np.asarray(a, dtype=float), (mean, cov, guide_mean, guide_cov)
    )
    delta = mean - guide_mean
    mid = (cov + guide_cov) / 2
    logdet = lambda a: 2 * np.log(
        np.diagonal(np.linalg.cholesky(a), axis1=-2, axis2=-1)
    ).sum(axis=-1)
    offset = np.linalg.solve(np.linalg.cholesky(mid), delta[..., None])[..., 0]
    log_affinity = (.25 * (logdet(cov) + logdet(guide_cov))
                    - .5 * logdet(mid) - .125 * np.sum(offset**2, axis=-1))
    return np.exp(np.minimum(log_affinity, 0.))


def defensive_guide(refs, scale=1.10):
    """Widen the LC envelope to bound each training-population density ratio.

    The full-space bound is conservative for the bounded physical domain.
    A missed target warns and retains the best finite tested candidate.
    """
    refs = tuple(refs)
    guide = Guide.envelope(refs, scale)
    L = guide.factor
    W = np.linalg.inv(L)
    means = (np.stack([r.mean for r in refs]) - guide.mean) @ W.T
    covs = W @ np.stack([r.covariance for r in refs]) @ W.T
    covs = (covs + covs.swapaxes(-1, -2)) / 2
    logdet = np.linalg.slogdet(covs)[1]
    base = np.eye(3)
    target = np.log(16.)

    def bound(covariance):
        gap = covariance - covs
        values = np.linalg.eigvalsh(gap)
        if np.any(values[..., 0] <= 1e-10):
            return np.inf
        offset = np.linalg.solve(gap, means[..., None])[..., 0]
        d2 = np.sum(means * offset, axis=-1)
        return float(np.max(.5 * (np.linalg.slogdet(covariance)[1] - logdet + d2)))

    if bound(base) <= target:
        return guide

    # A PSD positive-part addition preserves every previous domination.
    for cov in covs:
        vals, U = np.linalg.eigh(cov - base)
        base += (U * np.maximum(vals, 0.)) @ U.T

    best_score = np.inf
    best = None
    # A finite, conservative search over small matrices in envelope units.
    # Broadening need not monotonically improve the determinant penalty.
    for factor in np.geomspace(1.0001, 32., 65):
        candidate = factor * base
        score = bound(candidate)
        if score < best_score:
            best_score, best = score, candidate
        if score <= target:
            break
    if best is None:
        raise ArithmeticError("Unable to construct a finite LC guide coverage bound")
    if best_score > target:
        warnings.warn(
            f"LC guide training-anchor log density-ratio bound {best_score:.3g} "
            f"exceeds log(16)={target:.3g}; retaining finite candidate",
            RuntimeWarning, stacklevel=2,
        )
    covariance = L @ best @ L.T
    return Guide(guide.mean, (covariance + covariance.T) / 2)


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


def _cover_targeting(gp, guide, seed, index, local, *, tilted):
    """Protect the denominator when an optimizer leaves the local proposal.

    Both integrations include the same targeting likelihood, support and
    nuisance prior. Split the integrand, not the population. For every q the
    two fractions sum to one, irrespective of the local nuisance tilt. Each
    table already divides by its own number of draws. Use the *unscaled*
    tables here, before removing any constant for storage.
    """
    p = gp.prior
    lo, hi = (p.bounds[:, :2] - p.pivot[:2]) / p.units[:2]
    # Uniform log amplitude and log time over the entire physical rectangle.
    # A wider-than-population Gaussian keeps full support in colour.
    sd = 1.65
    constant = -np.log(hi - lo).sum() - 0.5 * LOG2PI - np.log(sd)
    size = local.shape[1]
    power = min(12, size.bit_length() - 2)

    def log_broad(q):
        return constant - 0.5 * (q[..., 2] / sd) ** 2

    def run(stream):
        z = _normal_nodes([29714, index, seed, stream, power], power, len(p.center))
        x = p.physical(p.center + z @ p.root.T)
        q = z[:, :3].copy()
        q[:, :2] = lo + (hi - lo) * ndtr(q[:, :2])
        q[:, 2] *= sd
        x[:, :3] = p.pivot + q * p.units
        return q, gp.log_target(x) - log_broad(q)

    broad = table(*map(np.stack, zip(run(0), run(1))))
    combined = np.concatenate([local, broad], axis=1)
    q = combined[..., :3]
    # The untruncated guide here only sets the partition. The local table
    # still uses the exact sequentially truncated density for its proposal.
    # With an adaptive tilt only one eighth of the local net uses the
    # nuisance prior. In that case let the broad, untilted stratum take
    # over farther into the tails to avoid isolated large central weights.
    odds = (broad.shape[1] / size) * (0.125 if tilted else 1.0)
    ratio = guide.log_density(q) - log_broad(q) - np.log(odds)
    combined[:, :size, 3] += log_expit(ratio[:, :size])
    combined[:, size:, 3] += log_expit(-ratio[:, size:])
    return combined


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
    # Set by the final population audit for unsafe guide or stream coverage.
    refresh_lc: bool = False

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


def _search(guided):
    z, C, meta = sampler.search(guided)
    best = meta["winner"]
    if (
        not np.isfinite(meta["loss"]).all()
        or meta["loss"][best] >= 1.0e69
        or not np.isfinite(meta["grad"][best])
        or meta["grad"][best] > 0.001
        or meta["eig"].min() <= 0.0
    ):
        raise ArithmeticError(f"{guided.design.object_id}: unsuitable MAP mode for SMC")
    return z, C, meta


def _up(guided, z, C, index, seed, power):
    x, w, anc = sampler.draw(guided, z, C, index, seed, power)
    q = guided.prior.coordinates(x)
    return table(q, w - guided.guide.log_density(q)), anc


def _difficulty(stats):
    stats = np.asarray(stats, dtype=float)
    if not stats.size or stats.shape[-1:] != (3,) or not np.isfinite(stats).all():
        raise ValueError("Need the split, effective parents, and peak mass")
    gap, ess, peak = stats.reshape(-1, 3).T
    if (
        np.any(gap < 0)
        or np.any(ess <= 0)
        or np.any((peak <= 0) | (peak > 1.0 + 1.0e-10))
    ):
        raise ValueError("Invalid integration diagnostics")
    return float(max(gap.max() / 0.10, 150.0 / ess.min(), peak.max() / 0.045))


def _validate_previous(gp, previous, seed, schema):
    require_current_prior(previous, gp.prior)
    if not (
        str(previous["schema"]) == schema
        and str(previous["model"]) == INDEPENDENT
        and int(previous["object_id"]) == gp.design.object_id
        and str(previous.get("design_digest", "")) == gp.design.fingerprint()
        and gp.matches_visits(previous)
        and len(gp.design.time) == int(previous["nobs"])
        and np.isclose(gp.design.redshift, previous["redshift"], rtol=0.0, atol=1.0e-9)
    ):
        raise ValueError("Previous integration is not for this design")
    if seed in np.atleast_1d(previous.get("seeds_used", previous["seed"])):
        raise ValueError("Use a fresh seed for a precision replay")


def _explore(guided, z, C, meta, index, seed):
    from .exploration import explore

    return explore(guided.model, guided.guide, z, C, meta["modes"], [seed, index])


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


def _report_targeting(gp, guide, seed, index, power):
    local = _targeting if power == 11 else _tilted_targeting
    a = local(gp, guide, seed, index, power)
    b = _cover_targeting(gp, guide, seed, index, a, tilted=power != 11)
    return dict(
        target_nodes=b,
        target_power=power,
        target_broad_per_stream=b.shape[1] - a.shape[1],
        target_mean=guide.mean,
        target_covariance=guide.covariance,
        target_seed=seed,
        target_index=index,
    )


def integrate(design, checks, *, seed=610726, index=None, max_power=15, previous=None):
    """Build the two fixed integration tables used by the Hubble fit.

    Pass one or more Check objects constructed at pilot population fits.
    The two *new* SMC paths have separate proposals and independent random
    numbers. Only the pilot determines the number of particles. The guide is
    removed even when the pilot equals the fitted population. The original
    Design, posterior for standalone diagnostics and predictions stay separate.

    For previously flagged objects, pass the previous EIV table and final
    checks. If only targeting fails, replace those nodes and preserve the
    verified light-curve integral exactly. Otherwise four NUTS pilots learn
    a nonlinear proposal for two new reporting streams. Refit all samples.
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
    if previous is not None:
        _validate_previous(gp, previous, seed, "qvc.two-drw.eiv.v1")
    refs = [c.population for c in checks]
    target_guide = Guide.envelope(refs, 1.12)
    if previous is not None:
        old_up, old_down = audit(previous, checks)
        # The two expectations have independent numerical designs. A rare
        # targeting contrast does not require another light-curve fit.
        if (not any(c.refresh_lc for c in checks)
                and all(map(reliable, old_up)) and not all(map(reliable, old_down))):
            tw = min(
                max_power,
                max(_budget(old_down, "targeting"), int(previous["target_power"]) + 1),
            )
            refreshed = dict(previous)
            refreshed.update(
                previous_seed=previous["seed"],
                previous_lc_stats=old_up,
                previous_target_stats=old_down,
                target_pilot_stats=old_down,
                seed=seed,
                lc_seed=previous.get("lc_seed", previous["seed"]),
                seeds_used=np.r_[previous.get("seeds_used", previous["seed"]), seed],
                **_report_targeting(gp, target_guide, seed, index, tw),
            )
            return _assess(refreshed, checks)
    guide = defensive_guide(refs)
    guided = Guided(gp, guide)
    z, C, meta = _search(guided)
    a, ancestry = _up(guided, z, C, index, seed, 10)
    up = _check_side(a, checks, "light_curve", ancestry)
    # A distinct pilot scramble controls both the tilt and the targeting budget.
    b = _targeting(gp, target_guide, seed, index, 10)
    down = _check_side(b, checks, "targeting")
    pw = min(max_power, _budget(up, "light_curve"))
    tw = min(max_power, _budget(down, "targeting"))
    if previous is None:
        a, ancestry = _up(guided, z, C, index, seed, pw)
    else:
        difficulty = _difficulty(old_up)
        meta.update(
            previous_seed=previous["seed"],
            seeds_used=np.r_[previous.get("seeds_used", previous["seed"]), seed],
            previous_lc_stats=old_up,
            previous_target_stats=old_down,
        )
        tw = min(
            max_power,
            max(tw, _budget(old_down, "targeting"), int(previous["target_power"])),
        )
        if not all(reliable(row) for row in old_down):
            tw = min(max_power, max(tw, int(previous["target_power"]) + 1))
        cloud, notice = _explore(guided, z, C, meta, index, seed)
        wanted, steps = (
            (15, 24)
            if difficulty >= 10.0
            else (14, 20) if difficulty >= 2.0 else (13, 16)
        )
        if "pilot_seeds" in previous:
            wanted = max(wanted, int(previous["power"]) + 1)
        if len(refinement.transport._split(cloud)[0]) > 1:
            wanted, steps = max(wanted, 15), max(steps, 24)
        pw = min(max_power, wanted)
        x, w, ancestry, details = refinement.draw(
            gp, guide, cloud, index, seed, pw, steps
        )
        q = gp.prior.coordinates(x)
        a = table(q, w - guide.log_density(q))
        meta.update(**notice, **details)
    # If no targeting contrast was measured the marginal likelihood equals
    # one, but integration over bounded support (and any cuts) is still needed.
    result = dict(
        schema="qvc.two-drw.eiv.v1",
        object_id=data.object_id,
        model=INDEPENDENT,
        redshift=data.redshift,
        design_digest=data.fingerprint(),
        prior_digest=gp.prior.fingerprint(),
        **gp.visit_record(z),
        index=index,
        seed=seed,
        nobs=len(data.time),
        removed=data.removed,
        n_target=len(gp.targets),
        population_pivot=gp.prior.pivot,
        population_units=gp.prior.units,
        lc_nodes=a,
        ancestor=ancestry,
        source="smc",
        power=pw,
        lc_seed=seed,
        lc_pilot_stats=up,
        target_pilot_stats=down,
        guide_mean=guide.mean,
        guide_covariance=guide.covariance,
        **_report_targeting(gp, target_guide, seed, index, tw),
        **meta,
    )
    return _assess(result, checks)


class _PredictionGuide:
    """Proposal for the light curve alone, with no luminosity information.

    The spline makes the bridge efficient. Its own value is subtracted in
    full, even when the final Jeffreys evaluation requires a direct recurrence.
    """

    def __init__(self, model, time_center, time_width):
        self.prior = model.prior
        self.spline = model.jeffreys_spline
        self.t0 = time_center
        self.width = time_width

    def log_density(self, q):
        x = q[..., :2] * self.prior.units[:2] + self.prior.pivot[:2]
        return (
            self.spline.ev(x[..., 0], x[..., 1])
            - 0.5 * ((q[..., 1] - self.t0) / self.width) ** 2
            - 0.5 * (q[..., 2] / 1.05) ** 2
        )


def refine_prediction(design, previous, stats, *, seed, index=None):
    """New LC-only prediction table for a failed standalone precision check.

    stats contains (split, parent ESS, peak) for the relevant distance
    estimators. Only precision diagnostics determine the computational
    budget. No fitted distance, absolute magnitude or Hubble residual enters
    this object fit. Audit the returned table with prediction_audit.
    """
    from .fit import summarize
    from qvc.hubble.conditional_population import (
        TAU_PIVOT,
        TAU_POPULATION_DAYS,
        TAU_POPULATION_DEX,
    )

    data = design.clean()
    gp = Likelihood(data, INDEPENDENT)
    p = gp.prior
    _validate_previous(gp, previous, seed, "qvc.two-drw.v1")
    if index is None:
        index = int(previous["index"])
    t0 = np.log10(TAU_POPULATION_DAYS / TAU_PIVOT)
    proxy = Guide(
        np.array([0.0, t0, 0.0]), np.diag(np.square([0.53, TAU_POPULATION_DEX, 1.05]))
    )
    guided = Guided(gp, proxy)
    z, C, meta = _search(guided)
    level = _difficulty(stats)
    if level >= 3.0 or "refinement_level" in previous:
        cloud, extra = _explore(guided, z, C, meta, index, seed)
        meta.update(extra)
        power, steps = (15, 26) if level >= 6.0 else (14, 21)
        if "pilot_seeds" in previous:
            power = min(18, max(power, int(previous["power"]) + 1))
    else:
        standard, mass, root = sampler.draw_standard(guided, z, C, index, seed, 11)
        pilot = diagnostics(mass, root)
        cloud = refinement.pilot_points(p, standard, mass, [seed, index, 48016])
        meta.update(shape_stats=pilot)
        level = max(level, _difficulty(pilot))
        power, steps = (
            (14, 21) if level >= 3.0 else (13, 17) if level >= 1.25 else (12, 15)
        )
    bridge = _PredictionGuide(gp, t0, TAU_POPULATION_DEX)
    x, w, roots, extra = refinement.draw(gp, bridge, cloud, index, seed, power, steps)
    # summarize expects weights including the interim law, which it removes
    # before storing the data likelihood or applying a direct distance prior.
    w = w - bridge.log_density(p.coordinates(x)) + p.log_interim(x)
    summary = summarize(gp, x, w, roots)
    ok = all(reliable(summary[k]) for k in ("interim_stats", "direct_stats"))
    if not ok:
        warnings.warn(
            f"{data.object_id} has unresolved standalone integration diagnostics",
            RuntimeWarning,
        )
    return dict(
        schema="qvc.two-drw.v1",
        object_id=data.object_id,
        redshift=data.redshift,
        design_digest=data.fingerprint(),
        prior_digest=gp.prior.fingerprint(),
        **gp.visit_record(z),
        reference_angstrom=2500.0,
        time_unit="rest day",
        sigma_unit="fractional flux",
        model=INDEPENDENT,
        seed=seed,
        index=index,
        power=power,
        nobs=len(data.time),
        removed=data.removed,
        n_target=len(gp.targets),
        target_nodes=previous["target_nodes"],
        target_seed=previous.get("target_seed", previous["seed"]),
        population_pivot=p.pivot,
        population_units=p.units,
        previous_seed=previous["seed"],
        seeds_used=np.r_[previous.get("seeds_used", previous["seed"]), seed],
        refinement_level=level,
        integration_ok=ok,
        **meta,
        **extra,
        **summary,
    )
