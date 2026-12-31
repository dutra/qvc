"""Refine a weak two-DRW integral by learning its shape, never its weights.

Coordinate 2 is the standardized colour exponent. The other 23 latent standard
normals induce the original BLR, disk and nuisance priors. In particular they
do not require a second prior term in physical coordinates.
"""

import numpy as np
from scipy.special import expit, log_expit, logit, softmax
from . import transport


def physical(prior, z):
    """Logits for the two bounded population axes, normals for the rest."""
    if prior.fixed:
        raise ValueError("only for the independent response model")
    lo, hi = prior.bounds[:, :2]
    x = prior.physical(prior.center + z @ prior.root.T)
    x[..., :2] = lo + (hi - lo) * expit(z[..., :2])
    return x


def log_density(model, guide, z):
    """Unnormalized target in pilot coordinates, including the change of variables."""
    p = model.prior
    x = physical(p, z)
    q = p.coordinates(x)
    lo, hi = p.bounds[:, :2]
    u = z[:, :2]
    jac = (log_expit(u) + log_expit(-u) + np.log((hi - lo) / p.units[:2])).sum(1)
    nuisance = z[:, 3:]
    return (
        -model.cost(x)
        + guide.log_density(q)
        + jac
        - 0.5 * ((nuisance**2).sum(1) + nuisance.shape[1] * np.log(2 * np.pi))
    )


def pilot_points(prior, standard, log_mass, seed):
    """Convert importance pilots into a cloud for regression only.

    The input precedes the transformation to physical parameters. Normalize
    each pilot stream separately to avoid suppressing a less explored mode.
    """
    if (
        prior.fixed
        or standard.ndim != 3
        or standard.shape[:2] != log_mass.shape
        or standard.shape[2] != 26
    ):
        raise ValueError("Incompatible independent model pilots")
    lo, hi = prior.bounds[:, :2]
    raw = standard.copy()
    x = prior.physical(prior.center + standard @ prior.root.T)
    raw[..., :2] = logit(np.clip((x[..., :2] - lo) / (hi - lo), 1e-12, 1.0 - 1e-12))
    rng = np.random.default_rng(seed)
    cloud = []
    for v, mass in zip(raw, log_mass):
        nc = min(len(v), 4096)
        cdf = softmax(mass).cumsum()
        cdf[-1] = 1.0
        cloud.append(v[np.searchsorted(cdf, (np.arange(nc) + rng.random(nc)) / nc)])
    return np.concatenate(cloud)


def draw(model, guide, pilot, index, seed, power, steps):
    """Two independent reporting runs given a frozen proposal.

    The pilot may come from a different chain, algorithm or population.
    The learned distribution is used for proposals only. The returned
    log weights are for the likelihood with the guide still attached.
    """
    proposal = transport.Proposal(pilot)
    saved = []

    def target(z):
        return log_density(model, guide, z)

    for stream in range(2):
        x, w, roots, rate = transport.sample(
            proposal, target, [seed, index, stream, 6621], power, steps
        )
        saved.append((physical(model.prior, x), w, roots, rate))
    x, w, anc, acc = map(np.stack, zip(*saved))
    if not np.isfinite(w).all() or not np.isfinite(x).all():
        raise ArithmeticError("nonfinite refined SMC table")
    return x, w, anc, dict(steps=steps, split_axis=proposal.split_axis, acceptance=acc)
