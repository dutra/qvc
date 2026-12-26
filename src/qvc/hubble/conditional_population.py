"""Hubble fit that integrates over each light curve and corrects for targeting.

For AGN i with latent variability q = (log10 amplitude relative to its
2500 Angstrom pivot, log10 rest-frame time relative to 200 d, standardized
colour exponent) the likelihood is

    integral p(light curve, target contrast | q) p(q | m, z, population) dq
    ----------------------------------------------------------------------
    integral p(target contrast | q) p(q | m, z, population) dq

The denominator is the selection correction. It changes with the population and
the cosmology, so both integrals are evaluated at every step of the fit. Build
the denominator with ``conditional_eiv.targeting_nodes`` and ``pack_targeting``.
Nodes carry base masses with every interim prior on q removed.

The amplitude and timescale priors in ``light_curve_summary`` apply only to the
standalone light-curve prediction used for residuals and RMS. They do not enter
this likelihood, so they cannot change the fitted Omega_m.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

jax.config.update("jax_enable_x64", True)

NAMES = ("Om0", "M0", "alpha", "beta", "ln_scatter_sigma", "t0", "t_lum",
         "ln_scatter_tau", "mean_color", "ln_scatter_color", "rho_sigma_eta")
BOUNDS = np.array([(.01, .99), (-26., -18.), (5., 20.), (-8., 2.), (np.log(.03), np.log(.5)),
                   (-1., 1.), (-.2, .2), (np.log(.1), 0.), (-1.5, 1.5), (-.89, .38),
                   (-.99, .99)])
SCALE = np.array([.105, .35, .8, .27, .105, .045, .024, .08, .25, .125, .2])
H0 = 70.0  # fixed; M0 absorbs any other choice
SIGMA_PIVOT, TAU_PIVOT = 0.2, 200.0
TAU_POPULATION_DAYS, TAU_POPULATION_DEX = 940.0, 0.55
SUMMARY_PRIORS = ("jeffreys", "jeffreys_tau_population")
_GX, _GW = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class SpectralInputs:
    """Spectral measurements, one row per AGN.

    ``covariance`` holds the errors of (dereddened m2500, A2500, and the shifts
    they induce in the three coordinates of q). ``lf_mean`` and ``lf_variance``
    are the shift in units of the attenuated-magnitude variance and the variance
    ratio produced by the luminosity function.
    """

    z: np.ndarray
    m2500: np.ndarray
    covariance: np.ndarray
    lf_mean: np.ndarray
    lf_variance: np.ndarray

    def __post_init__(self):
        n = len(self.z)
        for name, shape in (("z", (n,)), ("m2500", (n,)), ("covariance", (n, 5, 5)),
                            ("lf_mean", (n,)), ("lf_variance", (n,))):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
            object.__setattr__(self, name, value)

    def take(self, rows):
        return SpectralInputs(self.z[rows], self.m2500[rows], self.covariance[rows],
                              self.lf_mean[rows], self.lf_variance[rows])

    def arrays(self):
        return self.z, self.m2500, self.covariance, self.lf_mean, self.lf_variance


def distance(z, om, xp=np):
    """Flat LCDM distance modulus and lensing variance."""
    def comoving(u):
        x = 1. + .5 * u[:, None] * (1. + xp.asarray(_GX))
        return .5 * u * xp.sum(xp.asarray(_GW) / xp.sqrt(1. + om * (x**3 - 1.)), axis=1)
    r = comoving(z)
    modulus = 25. + 5. * xp.log10(299792.458 / H0 * (1. + z) * r)
    return modulus, .0036 * (r / comoving(xp.ones(1))[0])**3


def population_moments(p, arrays, xp=np):
    """Moments of q given the spectrum, the population and Omega_m.

    rho_sigma_eta correlates the amplitude residual at fixed magnitude and
    timescale with the colour exponent. The colour scatter is marginal.
    """
    om, M0, alpha, beta, ln_ss, t0, t_lum, ln_st, mu, ln_su, rho = p
    if xp is np and not -1. < rho < 1.:
        raise ValueError("rho_sigma_eta must lie strictly between -1 and 1")
    z, m, cov, lf_mean, lf_variance = arrays
    modulus, lens = distance(z, om, xp)
    M = m - modulus
    et = t0 + t_lum * (M + 24.)
    mean = xp.stack([(M - M0 - beta * et) / alpha, et, mu + xp.zeros_like(et)], axis=1)
    zero = 0. * alpha
    one = 1. + zero
    J = xp.array([[(1. - beta * t_lum) / alpha, zero, one, zero, zero],
                  [t_lum, zero, zero, one, zero], [zero, zero, zero, zero, one]])
    e = xp.array([1., 0., 0., 0., 0.])
    V = cov + lens[:, None, None] * xp.outer(e, e)
    # The luminosity function acts on the attenuated magnitude m2500 + A2500.
    h = V[:, :, 0] + V[:, :, 1]
    V = V + ((lf_variance - 1.) / (h[:, 0] + h[:, 1]))[:, None, None] * h[:, :, None] * h[:, None, :]
    # Independent innovations in amplitude, timescale and colour. Share
    # only the first innovation with colour, before adding measurement noise.
    ss, st, su = xp.exp(xp.array([ln_ss, ln_st, ln_su]))
    L = xp.array([[ss, -beta * st / alpha, zero],
                  [zero, st, zero],
                  [rho * su, zero, su * xp.sqrt(1. - rho**2)]])
    Q = L @ L.T
    return mean + (h @ J.T) * lf_mean[:, None], Q + (J @ V) @ J.T, modulus, lens


def _log_integral(mean, cov, nodes, log_mass):
    # The determinant is common to both integrals and cancels in their ratio.
    d = jax.scipy.linalg.solve_triangular(jnp.linalg.cholesky(cov), nodes - mean[:, None], lower=True)
    value = log_mass - .5 * jnp.sum(d * d, axis=0)
    return jax.scipy.special.logsumexp(value), jnp.exp(-jax.scipy.special.logsumexp(
        2. * (value - jax.scipy.special.logsumexp(value))))


@jax.jit
def _terms(p, arrays, light_curve, targeting):
    mean, cov, *_ = population_moments(p, arrays, jnp)
    top, top_ess = jax.vmap(_log_integral)(mean, cov, *light_curve)
    bottom, bottom_ess = jax.vmap(_log_integral)(mean, cov, *targeting)
    return top - bottom, top_ess, bottom_ess


_value_and_grad = jax.jit(jax.value_and_grad(lambda p, *a: -jnp.sum(_terms(p, *a)[0])))


def _split(table, mass_row, n):
    table = np.asarray(table, dtype=float)
    if table.ndim != 3 or table.shape[0] != n or table.shape[1] <= mass_row:
        raise ValueError("Integration table does not match the sample")
    mass = table[:, mass_row]
    if not np.isfinite(table).all() or (mass < 0).any() or not (mass.max(1) > 0).all():
        raise ValueError("Every AGN needs finite nodes and positive integration mass")
    with np.errstate(divide="ignore"):
        return jnp.asarray(table[:, :3]), jnp.asarray(np.log(mass))


class ConditionalPopulationFit:
    """Fit Omega_m and the population to fixed integration tables.

    ``light_curve`` has shape (AGN, 4, nodes): the three coordinates of q and
    the base mass. ``targeting`` has shape (AGN, 5, nodes) from
    ``pack_targeting``. AGNs without a recorded contrast get unit targeting
    likelihood, so their denominator only normalizes the physical support.
    """

    def __init__(self, spectra, light_curve, targeting, chunk=256):
        self.spectra, n = spectra, len(spectra.z)
        self.blocks = []
        for start in range(0, n, chunk):
            k = slice(start, start + chunk)
            m = len(spectra.z[k])
            self.blocks.append((spectra.take(k).arrays(), _split(light_curve[k], 3, m),
                                _split(targeting[k], 4, m)))

    def loss(self, p):
        """Negative log likelihood and its gradient."""
        parts = [_value_and_grad(jnp.asarray(p, dtype=float), *b) for b in self.blocks]
        return float(sum(v for v, _ in parts)), np.sum([np.asarray(g) for _, g in parts], axis=0)

    def per_object(self, p):
        """Log likelihood and effective node counts (light curve, targeting)."""
        parts = [_terms(jnp.asarray(p, dtype=float), *b) for b in self.blocks]
        return tuple(np.concatenate([np.asarray(x[i]) for x in parts]) for i in range(3))

    def fit(self, starts, tolerance=1e-3):
        """Optimize from at least four distinct starts and keep every record."""
        starts = np.asarray(starts, dtype=float)
        if starts.ndim != 2 or starts.shape[1] != len(NAMES):
            raise ValueError(f"Each start requires {len(NAMES)} parameters in NAMES order including rho_sigma_eta")
        if len(np.unique(starts, axis=0)) < 4:
            raise ValueError("Give at least four distinct starting points")

        def scaled(y):
            value, grad = self.loss(y * SCALE)
            return value, grad * SCALE

        if not np.isfinite(starts).all():
            raise ValueError("Starting points must be finite")
        actual = np.clip(starts, BOUNDS[:, 0], BOUNDS[:, 1])
        if len(np.unique(actual, axis=0)) < 4:
            raise ValueError("Need four distinct starts after applying the parameter bounds")
        records = []
        for x in actual:
            r = minimize(scaled, x / SCALE, jac=True, method="L-BFGS-B", bounds=BOUNDS / SCALE[:, None],
                         options=dict(maxcor=60, ftol=2e-15, gtol=3e-6, maxls=55, maxiter=1250))
            # L-BFGS-B may declare convergence on function change alone.
            # At an active bound the outward gradient is not an error.
            lb, ub = (BOUNDS / SCALE[:, None]).T
            pg = np.max(np.abs(r.x - np.clip(r.x - r.jac, lb, ub)))
            valid = np.isfinite(r.fun) and np.isfinite(pg)
            records.append(dict(start=x, p=r.x * SCALE, loss=float(r.fun) if valid else np.inf,
                                converged=bool(r.success and valid and pg <= 1e-3),
                                projected_gradient=float(pg), iterations=int(r.nit), message=str(r.message)))
        if not any(np.isfinite(r["loss"]) for r in records):
            raise ArithmeticError("No finite Hubble solution")
        best = int(np.argmin([r["loss"] for r in records]))
        agree = sum(r["converged"] and r["loss"] - records[best]["loss"] < tolerance for r in records)
        return dict(p=records[best]["p"], loss=records[best]["loss"], best=best, agree=agree, starts=records)


def prediction_log_prior(p, t, u, log_jeffreys, prior="jeffreys_tau_population"):
    """Log density to apply to the likelihood-only nodes for a direct distance.

    t is log10(T/200 days) and u is the standardized colour exponent.
    Use the marginal colour prior. Conditioning on the amplitude residual
    would feed the observed magnitude back into the direct distance.
    The additive constant cancels in both stream ratios and posterior means.
    """
    if prior not in SUMMARY_PRIORS:
        raise ValueError(f"prior must be one of {SUMMARY_PRIORS}")
    lw = -.5 * ((u - p[8]) * np.exp(-p[9]))**2 + np.asarray(log_jeffreys, dtype=float)
    if prior == "jeffreys_tau_population":
        lw = lw - .5 * ((t - np.log10(TAU_POPULATION_DAYS / TAU_PIVOT)) / TAU_POPULATION_DEX)**2
    return lw


def light_curve_summary(p, light_curve, log_jeffreys, prior="jeffreys_tau_population"):
    """Posterior means of q and of alpha s + beta t from the light curve alone.

    ``log_jeffreys`` is ln sqrt(det I) at each node (see
    ``qvc.light_curve.jeffreys_prior``). ``jeffreys`` uses that prior by itself.
    ``jeffreys_tau_population`` multiplies it by a lognormal timescale
    distribution centered on 940 d with a scatter of 0.55 dex. No magnitude or
    distance enters either choice.
    """
    table = np.asarray(light_curve, dtype=float)
    alpha, beta = p[2:4]
    s, t, u, mass = np.moveaxis(table, 1, 0)
    with np.errstate(divide="ignore"):
        lw = np.log(mass) + prediction_log_prior(p, t, u, log_jeffreys, prior)
    w = softmax(lw, axis=1)
    term = alpha * s + beta * t
    mean = (w * term).sum(1)
    return dict(log_sigma=(w * s).sum(1), log_tau=(w * t).sum(1), color=(w * u).sum(1), term=mean,
                variance=(w * (term - mean[:, None])**2).sum(1), ess=1. / (w * w).sum(1))


def prediction_residual(p, spectra, summary):
    """Hubble residual of the light-curve prediction and its total variance."""
    modulus, lens = distance(spectra.z, p[0])
    h = np.array([1., 0., p[2], p[3], 0.])
    variance = h @ spectra.covariance @ h + summary["variance"] + (p[2] * np.exp(p[4]))**2 + lens
    return spectra.m2500 - modulus - p[1] - summary["term"], variance
