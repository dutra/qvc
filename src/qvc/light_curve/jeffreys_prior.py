"""Jeffreys prior for the light-curve amplitude and timescale.

The flux likelihood is Gaussian with covariance K = S + N, where S is the
variability covariance and N holds the measurement noise, the extra noise
terms and the marginalized band means. For theta = (ln sigma, ln tau) the
Fisher information is

    I_ab = tr(K^-1 dS/dtheta_a K^-1 dS/dtheta_b) / 2

and the prior density in these coordinates is sqrt(det I). It depends on the
observing times, bands, noise and flux fractions, never on the measured
variability, the magnitude or the cosmology. The variability model is supplied
by the caller through its covariance matrices.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import cho_factor, cho_solve

LN_SIGMA_GRID = np.linspace(-4.8, 0.9, 11)
LN_TAU_GRID = np.linspace(0.0, 9.2, 16)


def log_jeffreys(covariance, d_ln_sigma, d_ln_tau):
    """Return ln sqrt(det I), including its constant, from dense matrices."""
    factor = cho_factor(np.asarray(covariance, dtype=float), lower=True)
    a, b = (cho_solve(factor, np.asarray(d, dtype=float)) for d in (d_ln_sigma, d_ln_tau))
    info = 0.5 * np.array([[np.sum(x * y.T) for y in (a, b)] for x in (a, b)])
    sign, logdet = np.linalg.slogdet(info)
    if not sign > 0 or not np.isfinite(logdet):
        raise ValueError("Amplitude and timescale are not jointly measurable")
    return 0.5 * logdet


def jeffreys_spline(signal, noise, ln_sigma=LN_SIGMA_GRID, ln_tau=LN_TAU_GRID, step=1e-3):
    """Tabulate ln sqrt(det I) for one AGN and return its bicubic spline.

    ``signal(ln_tau)`` gives the variability covariance at sigma = 1 and must
    scale as sigma^2. ``noise`` is the fixed remaining covariance.
    """
    noise = np.asarray(noise, dtype=float)
    table = np.empty((len(ln_sigma), len(ln_tau)))
    for j, t in enumerate(ln_tau):
        unit, high, low = signal(t), signal(t + step), signal(t - step)
        slope = (high - low) / (2 * step)
        for i, s in enumerate(ln_sigma):
            scale = np.exp(2 * s)
            table[i, j] = log_jeffreys(scale * unit + noise, 2 * scale * unit, scale * slope)
    return RectBivariateSpline(ln_sigma, ln_tau, table)
