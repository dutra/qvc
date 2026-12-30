"""Conditional EIV for a light curve with a known targeting measurement.

Here x is the three-dimensional variability vector, j the log noise scale
and y the imaging contrast. The full light-curve likelihood must include
the targeting measurement exactly once. The conditional likelihood is

    integral p(LC,y | x,j) p(j) p(x) dx dj
    -------------------------------------
    integral p(y | x,j) p(j) p(x) dx dj

Both integrals use the same finite physical support. The population's
truncation constant cancels. This is distinct from flux-limit completeness
or the luminosity-function quadrature used with summary statistics.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, ndtri, softmax
from scipy.linalg import solve_triangular
from scipy.stats import qmc, truncnorm


def _log_normal(values, mean, covariance):
    """Evaluate in whitened coordinates, including very unequal variances."""
    lower = np.linalg.cholesky(covariance)
    delta = solve_triangular(lower, (values - mean).T, lower=True)
    return (-0.5 * (delta**2).sum(axis=0) - np.log(np.diag(lower)).sum()
            - 0.5 * len(mean) * np.log(2 * np.pi))


@dataclass(frozen=True)
class Nodes:
    """Fixed integration table in the three population coordinates.

    For light curves use log p(LC,y | x,j) + log p(j) - log q(x,j) - log N
    on the common support, with N counting even rejected draws. Marginalize
    any other nuisance parameters or include their prior and proposal here.
    A posterior used as a proposal must have its interim prior removed.
    """

    x: np.ndarray
    log_weight: np.ndarray

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        w = np.asarray(self.log_weight, dtype=float)
        if (x.shape != (w.size, 3) or w.ndim != 1
                or not np.isfinite(x).all() or np.isnan(w).any() or np.isposinf(w).any()):
            raise ValueError("Expected finite (n, 3) nodes and n valid log weights")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "log_weight", w)

    def evaluate(self, mean, covariance):
        """Return log integral and effective point count at a population trial."""
        mean, covariance = _population(mean, covariance)
        log_mass = self.log_weight + _log_normal(self.x, mean, covariance)
        if not np.isfinite(log_mass).any():
            raise ValueError("No finite importance mass on the integration grid")
        weights = softmax(log_mass)
        return logsumexp(log_mass), 1.0 / (weights @ weights)


def conditional_loglike(lc, targeting, mean, covariance):
    """Evaluate a fixed pair of tables, returning log likelihood and both ESS."""
    numerator, lc_ess = lc.evaluate(mean, covariance)
    denominator, target_ess = targeting.evaluate(mean, covariance)
    return numerator - denominator, lc_ess, target_ess


def _population(mean, covariance):
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if (mean.shape != (3,) or covariance.shape != (3, 3)
            or not np.isfinite(mean).all() or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T)):
        raise ValueError("Expected a finite 3-vector and symmetric 3x3 covariance")
    np.linalg.cholesky(covariance)
    return mean, covariance


def targeting_nodes(log_imaging, mean, covariance, bounds, *, seed, power=12):
    """Prepare adaptive targeting integration once, outside the population fit.

    log_imaging accepts an (n,4) array of [x0, x1, x2, log noise] in the
    coordinates of the supplied Gaussian population and returns n log
    densities of the target measurement. It must exclude any priors.
    The log noise prior is N(-1.75, 0.77²) restricted to the supplied box.
    The first three rows of bounds specify the physical variability domain.
    The reference population guides the proposal only. Use independent seeds
    for simulation and inference. Increasing power increases only final draws.

    Inspect the returned table's effective count at the fitted population.
    If spectral inputs or the population move far from the reference, rebuild
    around the new reference and repeat the whole fit with frozen nodes.
    Check a second scramble as high effective counts can miss remote modes.
    """
    mean, covariance = _population(mean, covariance)
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (4, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Expected four finite intervals")
    precision = np.linalg.inv(covariance)
    # Limit the proposal width along the colour coordinate when its
    # observational uncertainty greatly exceeds the physical domain.
    pilot_cov = np.linalg.inv(precision + np.diag([0., 0., 1. / 9.]))
    centre = np.r_[pilot_cov @ precision @ mean, -0.5]
    broad = np.zeros((4, 4))
    broad[:3, :3] = 1.45 * pilot_cov
    broad[3, 3] = 2.4**2
    noise = truncnorm(*((bounds[3] + 1.75) / 0.77), loc=-1.75, scale=0.77)
    seeds = np.random.SeedSequence(seed).generate_state(3)
    components = [(centre, broad)]

    def draw(k, scramble):
        uniform = qmc.Sobol(5, scramble=True, seed=int(scramble)).random_base2(k)
        which = (uniform[:, 0] * len(components)).astype(int)
        values = np.empty((len(uniform), 4))
        for index, (mu, cov) in enumerate(components):
            use = which == index
            values[use] = mu + ndtri(uniform[use, 1:]) @ np.linalg.cholesky(cov).T
        inside = ((values >= bounds[:, 0]) & (values <= bounds[:, 1])).all(axis=1)
        v = values[inside]
        if not len(v):
            raise ValueError("No targeting samples in the physical domain")
        # Evaluate the whole proposal mixture, including the broad component.
        log_q = logsumexp(
            [_log_normal(v, mu, cov) for mu, cov in components], axis=0
        ) - np.log(len(components))
        imaging = np.asarray(log_imaging(v), dtype=float)
        if imaging.shape != (len(v),) or not np.all(np.isfinite(imaging) | np.isneginf(imaging)):
            raise ValueError("Invalid targeting log densities")
        weight = imaging + noise.logpdf(v[:, 3]) - log_q
        if not np.isfinite(weight).any():
            raise ValueError("No finite targeting likelihood within the physical domain")
        # Rejected proposals contribute zero. Do not divide by the accepted count.
        return v, weight - np.log(len(uniform))

    for scramble in seeds[:2]:
        v, log_weight = draw(11, scramble)
        weights = softmax(log_weight + _log_normal(v[:, :3], mean, covariance))
        mu = weights @ v
        delta = v - mu
        cov = (delta.T * weights) @ delta + 0.002 * broad
        components = [(centre, broad), (mu, 1.2 * cov), (mu, 1.2 * cov), (mu, 4 * cov)]
    v, log_weight = draw(power, seeds[2])
    return Nodes(v[:, :3], log_weight)


def pack_targeting(nodes, capacity):
    """Pack one conditional targeting table for the single-population HD fit.

    The compiled evaluator expects three coordinate rows followed by the
    support and targeting weights. The support term cancels for a single
    population, so use the same positive weights for both. Zero padding
    contributes no mass. Add the returned shift to the log denominator
    when comparing absolute likelihoods across separately built tables.
    """
    if len(nodes.x) > capacity:
        raise ValueError("Targeting table exceeds evaluator capacity")
    if not np.isfinite(nodes.log_weight).any():
        raise ValueError("No finite targeting mass")
    shift = nodes.log_weight.max()
    table = np.zeros((5, capacity))
    n = len(nodes.x)
    table[:3, :n] = nodes.x.T
    table[3:, :n] = np.exp(nodes.log_weight - shift)
    return table, shift
