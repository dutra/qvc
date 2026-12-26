"""Expected bias Delta of the plotted distance, for Hubble diagrams only.

The plotted residual is m2500 - mu - M0 - alpha s_hat - beta t_hat, where s_hat
and t_hat are light-curve posterior means from
``conditional_population.light_curve_summary``. Delta is its expected value at
the fitted population, given magnitude, redshift, optical targeting and any
quality cuts. Subtract Delta from the plotted distance, or draw mu + Delta.

Delta never enters the likelihood, so it cannot change the fitted Omega_m.

The magnitude, targeting and cut terms are averages over the selection nodes.
The light-curve term assumes a Gaussian light-curve likelihood with the
covariance of each AGN. That is an approximation.
"""
import numpy as np
from scipy.special import softmax

from qvc.hubble.conditional_population import (
    SUMMARY_PRIORS, TAU_PIVOT, TAU_POPULATION_DAYS, TAU_POPULATION_DEX, population_moments)


def _population_mean(mean, cov, table, mass_row):
    r = np.linalg.solve(np.linalg.cholesky(cov), table[:, :3] - mean[:, :, None])
    with np.errstate(divide="ignore"):
        w = softmax(np.log(table[:, mass_row]) - .5 * (r**2).sum(1), axis=1)
    return np.einsum("nk,njk->nj", w, table[:, :3])


def expected_bias(p, spectra, light_curve, log_jeffreys, targeting, cut_targeting=None,
                  prior="jeffreys_tau_population", chunk=64):
    """Delta per AGN in magnitudes and its four parts.

    ``targeting`` is the table without quality cuts and ``cut_targeting`` the
    one from ``quality_cuts.correct_tables``. ``light_curve`` must be the table
    without cuts. ``prior`` must be the one used for the plotted distance.
    """
    if prior not in SUMMARY_PRIORS:
        raise ValueError(f"prior must be one of {SUMMARY_PRIORS}")
    light_curve, log_jeffreys = np.asarray(light_curve, float), np.asarray(log_jeffreys, float)
    mean, cov, modulus, _ = population_moments(p, spectra.arrays())
    a = np.array([p[2], p[3], 0.])
    tau = prior == "jeffreys_tau_population"
    precision = np.array([0., tau / TAU_POPULATION_DEX**2, np.exp(-2 * p[9])])
    center = np.array([0., np.log10(TAU_POPULATION_DAYS / TAU_PIVOT), p[8]])
    n = len(mean)
    targeted, passed, pull = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
    for start in range(0, n, chunk):
        k = slice(start, start + chunk)
        targeted[k] = _population_mean(mean[k], cov[k], np.asarray(targeting[k], float), 4)
        passed[k] = targeted[k] if cut_targeting is None else _population_mean(
            mean[k], cov[k], np.asarray(cut_targeting[k], float), 4)
        q, lj = light_curve[k, :3], log_jeffreys[k]
        with np.errstate(divide="ignore"):
            lw = np.log(light_curve[k, 3]) + lj - .5 * np.einsum(
                "j,njk->nk", precision, (q - center[:, None])**2)
        w = softmax(lw, axis=1)
        e = q - np.einsum("nk,njk->nj", w, q)[:, :, None]
        V = np.einsum("nk,nak,nbk->nab", w, e, e)
        tilt = np.einsum("nk,nak,nk->na", w, e, lj - (w * lj).sum(1)[:, None])
        # Shift of the posterior mean caused by the reference priors.
        pull[k] = np.einsum("nab,nb->na", V, precision * (center - passed[k])) + tilt
    parts = dict(magnitude=spectra.m2500 - modulus - p[1] - mean @ a,
                 targeting=-(targeted - mean) @ a, cuts=-(passed - targeted) @ a,
                 light_curve=-pull @ a)
    return dict(total=sum(parts.values()), **parts)
