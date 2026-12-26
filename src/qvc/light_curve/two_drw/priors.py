"""Interim coordinates, their Jacobian and rest-frame continuum summaries."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri

INDEPENDENT = "two_drw_independent"
FIXED = "two_drw_fixed"
DEFAULT_MODEL = INDEPENDENT
MODELS = (INDEPENDENT, FIXED)
LN10 = np.log(10.0)
MAG = 2.5 / LN10
LAGS = np.array([165.0, 105.0, 85.0, 95.0, 135.0, 50.0])
RESPONSE = np.array([0.45, 0.70, 0.55, 0.65, 0.35, 0.70])
MAX_RESPONSE = 2.5
MEAN_CHOL = np.linalg.cholesky(np.eye(4) * 0.14**2 + 0.20**2)


@dataclass(frozen=True)
class Prior:
    """x = center + root @ z, where z is standard normal.

    physical(x) replaces selected Gaussian marginals by truncated ones
    and maps six unit normals to log responsivities. The resulting measure
    applies to the LC interim fit only, never directly to the EIV population.
    """

    name: str
    center: np.ndarray
    root: np.ndarray
    bounded: np.ndarray
    bounds: np.ndarray

    def __post_init__(self):
        idx = self.bounded
        bounds = (self.bounds - self.center[idx]) / self.root.diagonal()[idx]
        a, b = ndtr(bounds)
        object.__setattr__(self, "cdf_lower", a)
        object.__setattr__(self, "cdf_width", b - a)

    @property
    def fixed(self):
        return self.name == FIXED

    @property
    def pivot(self):
        return np.r_[
            np.log(0.2 if self.fixed else 0.2 / MAG), np.log(200.0), self.center[2]
        ]

    @property
    def units(self):
        return np.r_[LN10, LN10, self.root[2, 2]]

    def physical(self, x):
        y = np.array(x, order="C", dtype=float, copy=True)
        idx = self.bounded
        mid = self.center[idx]
        sd = self.root.diagonal()[idx]
        y[..., idx] = mid + sd * ndtri(
            self.cdf_lower + self.cdf_width * ndtr((y[..., idx] - mid) / sd)
        )
        if not self.fixed:
            u = logit(RESPONSE / MAX_RESPONSE) + 1.25 * y[..., 9:15]
            y[..., 9:15] = np.log(MAX_RESPONSE) - np.logaddexp(0.0, -u)
        return y

    def derivative(self, x, physical):
        idx = self.bounded
        mu = self.center[idx]
        sd = self.root.diagonal()[idx]
        out = np.ones_like(x)
        out[..., idx] = self.cdf_width * np.exp(
            0.5
            * (((physical[..., idx] - mu) / sd) ** 2 - ((x[..., idx] - mu) / sd) ** 2)
        )
        if not self.fixed:
            out[..., 9:15] = 1.25 * (1.0 - np.exp(physical[..., 9:15]) / MAX_RESPONSE)
        return out

    def coordinates(self, p):
        return (p[..., :3] - self.pivot) / self.units

    def log_interim(self, p):
        """Normalized marginal density in EIV coordinates, including the units."""
        sd = self.root.diagonal()[:3]
        norm = np.ones(3)
        norm[: 3 if self.fixed else 2] = self.cdf_width[: 3 if self.fixed else 2]
        v = (p[..., :3] - self.center[:3]) / sd
        return (
            -0.5 * np.sum(v * v, axis=-1)
            - np.log(np.sqrt(2 * np.pi) * sd * norm / self.units).sum()
        )


def prior(name=DEFAULT_MODEL):
    if name == FIXED:
        # The fixed echo has no unidentified seventh coordinate.
        z = np.r_[np.log(0.2), np.log(200.0), -0.48, [-1.75] * 3]
        sd = np.r_[0.92, 1.26, 0.25, [0.77] * 3]
        bounds = np.array([[-4.8, 0.9], [0.0, 9.2], [-1.9, 0.5]] + [[-4.0, 3.5]] * 3).T
        return Prior(name, z, np.diag(sd), np.arange(6), bounds)
    if name != INDEPENDENT:
        raise ValueError(f"unknown two-DRW model {name}")
    z = np.r_[
        np.log(0.2 / MAG),
        np.log(630.0),
        -0.5,
        np.log(LAGS),
        np.zeros(6),
        0.0,
        np.log(5.0),
        [-1.75] * 3,
        np.zeros(4),
        np.log(2.0),
        0.6,
    ]
    root = np.diag(
        np.r_[
            0.56 * LN10,
            0.76 * LN10,
            0.22,
            [0.5 * LN10] * 6,
            np.ones(6),
            0.60,
            0.50,
            [0.77] * 3,
            np.ones(4),
            0.15 * LN10,
            0.15,
        ]
    )
    root[20:24, 20:24] = MEAN_CHOL
    bounds = np.log([[0.005, 3.0] + [1.0] * 6, [0.8, 10000.0] + [3000.0] * 6])
    return Prior(name, z, root, np.r_[0, 1, 3:9], bounds)


def continuum(p, name=DEFAULT_MODEL):
    """Rest-frame, 2500 Angstrom quantities. RMS and SF are fractional flux."""
    if name not in MODELS:
        raise ValueError(name)
    fixed = name == FIXED
    sig = np.exp(p[..., 0]) / (MAG if fixed else 1.0)
    T = np.exp(p[..., 1])
    f, r, d = (
        (0.55, 9.0, 2.0)
        if fixed
        else (expit(p[..., 15]), 1.0 + np.exp(p[..., 16]), np.exp(p[..., 24]))
    )
    t = T / (1.0 + f * (r - 1.0))
    s = t * r
    a = (1.0 - f) * t / (t + d)
    b = f if fixed else f * s / (s + d)

    def decorrelation(tau, dt):
        eq = abs(tau - d) < 1.0e-7 * tau
        x = dt / tau
        return np.where(
            eq,
            -np.expm1(-x) - np.exp(-x) * x,
            (d * np.expm1(-dt / d) - tau * np.expm1(-x)) / np.where(eq, 1.0, tau - d),
        )

    sf2 = (
        a * decorrelation(t, 100.0)
        + b * (-np.expm1(-100.0 / s) if fixed else decorrelation(s, 100.0))
    ) / (a + b)
    return dict(
        sigma=sig,
        T=T,
        tau_fast=t,
        tau_slow=s,
        tau_uv=T / (a + b),
        eta_sigma=p[..., 2],
        sf100=sig * np.sqrt(2.0 * np.maximum(sf2, 0.0)),
    )
