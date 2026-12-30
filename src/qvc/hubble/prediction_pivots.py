"""Physical-amplitude and timescale reporting coordinates for conditional HD.

The optimizer and EIV integration tables always use s=log10(sigma/0.2)
and t=log10(T/200 d), with sigma the magnitude-equivalent RMS (MAG times
fractional-flux RMS). The reporting coordinate translations below preserve
the luminosity relation, all population densities, and all fitted distances.
"""
import numpy as np

from .conditional_population import SIGMA_PIVOT, TAU_PIVOT, NAMES
from qvc.light_curve.two_drw.priors import MAG


NATIVE_PIVOTS = np.array([SIGMA_PIVOT, TAU_PIVOT])


def pivot_coordinates(p, pivots):
    """Translate the fitted population to magnitude-equivalent RMS and rest-day pivots.

    Let (ds, dt) = log10(pivots/native_pivots). In the translated chart
    s' = s-ds, t' = t-dt, M0' = M0+alpha*ds+beta*dt, t0' = t0-dt.
    All slopes, scatter and colour parameters are invariant. The population
    bounds and optimization are defined only in the immutable native chart.
    """
    pivots = np.asarray(pivots, dtype=float)
    if pivots.shape != (2,) or not np.isfinite(pivots).all() or (pivots <= 0).any():
        raise ValueError("Reporting pivots must be positive physical sigma (mag-equivalent RMS) and T (rest days)")
    p = np.asarray(p, dtype=float)
    if p.shape != (len(NAMES),) or not np.isfinite(p).all():
        raise ValueError("Expected a finite native population vector in NAMES order")
    shift = np.log10(pivots / NATIVE_PIVOTS)
    centered = p.copy()
    centered[1] += p[2:4] @ shift
    centered[5] -= shift[1]
    return centered, shift


def report_prediction(p, physical_means, log_means, stream_terms, *,
                      reference_pivots=None):
    """Use equal means of each retained AGN's physical posterior expectations.

    The first column is magnitude-equivalent RMS (MAG times fractional flux)
    and the second is rest-frame days. The inputs are posterior means from the
    existing direct-prediction weights
    including the selected measurement prior. They must not be quality-weighted
    or restricted by integration-warning flags.
    """
    physical_means = np.asarray(physical_means, dtype=float)
    log_means = np.asarray(log_means, dtype=float)
    if (physical_means.ndim != 2 or physical_means.shape[1] != 2
            or not len(physical_means) or log_means.shape != physical_means.shape
            or not np.isfinite(physical_means).all() or (physical_means <= 0).any()
            or not np.isfinite(log_means).all()):
        raise ValueError("Need positive finite physical means and aligned log predictors")
    sample_pivots = physical_means.mean(axis=0)
    pivots = sample_pivots if reference_pivots is None else np.asarray(reference_pivots, float)
    centered, shift = pivot_coordinates(p, pivots)
    log_centered = log_means - shift
    predictor = log_centered @ centered[2:4]
    offset = centered[2:4] @ shift
    return dict(
        pivots=pivots.copy(),
        pivot_units=("mag-equivalent RMS", "rest day"),
        sample_mean_pivots=sample_pivots,
        native_pivots=NATIVE_PIVOTS.copy(),
        reference_pivots=reference_pivots is not None,
        pivot_log_shift=shift,
        p_centered=centered,
        M0_centered=float(centered[1]),
        t0_centered=float(centered[5]),
        mean_sigma=physical_means[:, 0].copy(),
        mean_sigma_fractional=physical_means[:, 0] / MAG,
        mean_sigma_unit="mag-equivalent RMS",
        mean_sigma_fractional_unit="fractional flux RMS",
        mean_tau=physical_means[:, 1].copy(),
        mean_tau_unit="rest day",
        log_sigma=log_means[:, 0].copy(),
        log_tau=log_means[:, 1].copy(),
        centered_log_sigma=log_centered[:, 0],
        centered_log_tau=log_centered[:, 1],
        centered_term=predictor,
        centered_stream_terms=np.asarray(stream_terms) - offset,
    )
