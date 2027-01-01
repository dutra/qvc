"""Robust display limits for offset light curves and their residuals."""

import numpy as np


def _central_span(x):
    """Central 98% without interpolating onto an isolated extreme measurement."""
    x = np.asarray(x, dtype=float)
    values = np.sort(x[np.isfinite(x)])
    if not values.size:
        return np.inf, -np.inf
    ntrim = max(int(values.size * 0.01), int(values.size >= 10))
    return values[ntrim], values[-1 - ntrim]


def mag_limits(observed, predictions, ref_mag, *, snr):
    """Return bright and faint limits in offset magnitudes.

    Give each fit and the observations their own span so a dense prediction
    grid cannot hide a genuine state change in a sparsely sampled light curve.
    """
    observed = np.asarray(observed)
    strong = np.isfinite(observed) & (np.asarray(snr) >= 3.0)
    display = observed[strong] if strong.sum() >= 10 else observed
    # Bound the panel by measured points and fitted centres. A latent reference
    # level may sit well outside the observed range of a long-timescale fit.
    low, high = _central_span(display)
    # Include isolated detections within the usual magnitude window. More
    # extreme excursions still get the existing edge markers.
    visible = display[(display >= ref_mag - 3.6) & (display <= ref_mag + 2.95)]
    if visible.size:
        low, high = min(low, visible.min()), max(high, visible.max())
    for prediction in predictions:
        values = np.asarray(prediction)
        values = values[np.isfinite(values)]
        if values.size:
            low, high = min(low, values.min()), max(high, values.max())
    if not np.isfinite([low, high]).all():
        low, high = ref_mag - 0.5, ref_mag + 0.25
    pad = max(0.10, 0.06 * (high - low))
    return low - pad, high + pad


def edge_positions(m, low, high):
    """Place off-scale markers just inside the frame, leaving other points intact."""
    inset = 0.044 * (high - low)
    m = np.where(np.isfinite(m), m, np.inf)
    return np.where(m < low, low + inset, np.where(m > high, high - inset, m))


def residual_limit(residuals):
    """Return a shared symmetric residual limit for the displayed fits."""
    return max(0.08, 1.20 * max(_central_span(np.abs(y))[1] for y in residuals))
