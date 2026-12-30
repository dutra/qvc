"""Two-DRW light-curve displays at fixed fitted parameters."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import softmax


def calibration_offset(design, log_weights, factors):
    """Return the conditional survey and seeing offsets in design flux units.

    Use the same visit/noise mixture as the intrinsic prediction. Each
    factor is (L, r), with L the lower Cholesky of the *full* observation
    covariance and r the residual whitened by L. Log weights include both
    mixture probabilities and observation likelihoods.

    Scale these offsets exactly as the raw flux before passing both to curves.
    Leave quoted flux errors and intrinsic predictions unchanged. These
    in-sample points are for display only, not independent residuals.
    """
    flux = np.asarray(design.flux, dtype=float)
    z = np.asarray(design.calibration, dtype=float)
    if flux.ndim != 1 or z.ndim != 2 or z.shape[0] != flux.size:
        raise ValueError("Calibration rows must match the observation vector")
    logs = np.asarray(log_weights, dtype=float)
    if logs.shape != (len(factors),) or not logs.size or not np.isfinite(logs.max()):
        raise ValueError("Expected one log weight per factor and finite total weight")

    # For each component, E[Z b | y] = Z Z.T (L L.T)^-1 (y - mean).
    # Average the precision-weighted residuals before the low-rank product.
    alpha = np.zeros_like(flux)
    for weight, (lower, residual) in zip(softmax(logs), factors):
        if (
            np.shape(lower) != (flux.size, flux.size)
            or np.shape(residual) != flux.shape
        ):
            raise ValueError("Mixture factor does not match the observations")
        alpha += weight * solve_triangular(lower, residual, lower=True, trans="T")
    return z @ (z.T @ alpha)


def calibration_adjusted_flux(design, log_weights, factors):
    """Return display fluxes for numerical checks. Pass raw flux to curves."""
    return np.asarray(design.flux) - calibration_offset(design, log_weights, factors)


def mag(f):
    return 22.5 - 2.5 * np.log10(np.where(f > 0, f, np.nan))


CALIBRATED_HEADING = "MAP survey and seeing offsets subtracted · same flux errors"


def curves(a, d, small=False):
    """Draw intrinsic predictions with points corrected on the linear flux scale.

    The card provides original y, errors e, and the conditional calibration_offset
    in identical flux units. Use CALIBRATED_HEADING above this panel. The return
    value counts nonpositive display fluxes. No input is altered.
    """
    from qvc.light_curve.band_colors import BAND_COLORS
    from qvc.light_curve.plot_limits import mag_limits, edge_positions
    from matplotlib.ticker import MaxNLocator, AutoMinorLocator

    if "calibration_offset" not in d:
        raise KeyError(
            "Missing calibration_offset. Regenerate card inputs from the saved "
            "fit with calibration_offset(design, log_weights, factors)."
        )
    raw = np.asarray(d["y"], dtype=float)
    offset = np.asarray(d["calibration_offset"], dtype=float)
    if offset.shape != raw.shape or not np.all(np.isfinite(offset)):
        raise ValueError("Expected one finite calibration offset per observed flux")
    flux = raw - offset
    t, gx = d["t"], d["grid"]
    off = mag(d["mu"][2]) - mag(d["mu"]) + 0.25 * np.arange(-2, 2)
    pred = mag(d["pred"]) + off[:, None]
    assert np.any(np.isfinite(pred), axis=1).all()
    if "bounds" in d:
        low, high = d["bounds"]
    else:
        observed = mag(flux) + off[d["b"]]
        low, high = mag_limits(
            observed[d["keep"]], [pred], mag(d["mu"][2]), snr=(flux / d["e"])[d["keep"]]
        )
    a.set_ylim(high, low)
    a.yaxis.set_major_locator(MaxNLocator(5 if small else 8, steps=[1, 2, 2.5, 5, 10]))
    a.yaxis.set_minor_locator(AutoMinorLocator())
    for j, b in enumerate("ugri"):
        col = BAND_COLORS[b]
        sel = (d["b"] == j) & d["keep"]
        mean = d["pred"][j]
        sd = d["sd"][j]
        f = flux[sel]
        e = d["e"][sel]
        ts = t[sel]
        observed = mag(f) + off[j]

        def clip(y):
            return np.clip(np.where(np.isfinite(y), y, high), low, high)

        a.fill_between(
            gx,
            clip(mag(mean + sd) + off[j]),
            clip(mag(mean - sd) + off[j]),
            color=col,
            lw=0,
            alpha=0.14,
        )
        a.plot(gx, pred[j], lw=1.26 if small else 1.85, c=col, zorder=4)
        inside = (observed >= low) & (observed <= high)
        a.vlines(
            ts[inside],
            clip(mag(f + e) + off[j])[inside],
            clip(mag(f - e) + off[j])[inside],
            color=col,
            alpha=0.26 if small else 0.45,
            lw=0.65 if small else 0.9,
        )
        a.scatter(
            ts[inside],
            observed[inside],
            s=9 if small else 17,
            edgecolors="white",
            linewidth=0.26,
            c=col,
            alpha=0.89,
            zorder=5,
        )
        positions = edge_positions(observed, low, high)
        for idx, mk in [(observed < low, "^"), (observed > high, "v"), (f <= 0, "x")]:
            if not np.any(idx):
                continue
            a.scatter(
                ts[idx],
                positions[idx],
                marker=mk,
                color=col if mk != "x" else "#171620",
                s=(40 if small else 47) if mk == "x" else (32 if small else 40),
                lw=1.7 if mk == "x" else 0.4,
                zorder=8 if mk == "x" else 6,
                clip_on=False,
            )
        assert inside.sum() + (observed < low).sum() + (observed > high).sum() + (
            f <= 0
        ).sum() == len(ts)
    return int((flux <= 0).sum())
