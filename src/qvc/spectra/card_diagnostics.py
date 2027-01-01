"""Diagnostics of the actual standardized residuals on a QVC card."""

import numpy as np


def plotted_chi2(residual):
    """Return chi-square per plotted measurement and its count, ignoring masked points."""
    values = np.ma.masked_invalid(np.ma.asarray(residual, dtype=float)).compressed()
    if not values.size:
        return np.nan, 0
    return float(np.mean(values**2)), values.size


def panel_chi2(spectrum_axis, sed_axis):
    """Read the two residual artists, excluding zero lines and error-bar caps."""
    (spectrum,) = [
        line
        for line in spectrum_axis.lines
        if line.get_transform() == spectrum_axis.transData
    ]
    (sed,) = [
        container.lines[0]
        for container in sed_axis.containers
        if hasattr(container, "has_yerr")
    ]
    return plotted_chi2(spectrum.get_ydata()), plotted_chi2(sed.get_ydata())


def sdss_name(path, plate, mjd, fiber):
    """Read a unique DR16Q SDSS name for this exact exposure and fiber."""
    from astropy.io import fits

    with fits.open(path, memmap=True) as hdul:
        catalog = hdul[1].data
        keep = (
            (catalog["PLATE"] == plate)
            & (catalog["MJD"] == mjd)
            & (catalog["FIBERID"] == fiber)
        )
        names = {str(row["SDSS_NAME"]).strip() for row in catalog[keep]}
    if len(names) != 1:
        return ""
    return "SDSS J" + names.pop().removeprefix("J")


def component_legend(fig, ax, left, width):
    """Keep each plotted component in the legend, including custom continua."""
    names = {
        "data": "Fiber data",
        "total model": "Fiber model",
        "psf photometry": "PSF data",
        "psf model": "PSF model",
        "power law": "Power law",
        "balmer continuum": "Balmer",
        "fe ii": "Fe II",
        "total lines": "Lines",
        "host galaxy": "Host",
        "jaxsedfit torus": "Torus",
        "broad lines": "Broad lines",
        "narrow lines": "Narrow lines",
        "observed spectrum": "Spectrum",
        "observed photometry": "Data",
        "model photometry": "Model",
        "nebular emission": "Nebular",
        "balmer cont.": "Balmer",
    }
    handles, labels = ax.get_legend_handles_labels()
    items = {
        names.get(label.lower(), label): handle
        for label, handle in zip(labels, handles)
    }
    if items:
        fig.legend(
            list(items.values()),
            list(items),
            ncol=(len(items) + 1) // 2,
            mode="expand",
            frameon=False,
            fontsize=8.6 if width > 0.4 else 7.8,
            handlelength=1.25,
            handletextpad=0.35,
            borderaxespad=0,
            labelspacing=0.28,
            columnspacing=0.55,
            loc="center left",
            bbox_to_anchor=(left, 0.506, width, 0),
        )


def spectrum_limits(ax):
    """Set limits from the spectrum and flag off-scale PSF predictions without editing them."""
    lines = {line.get_label().lower(): line for line in ax.lines}
    if "off-scale psf" in lines or any(
        c.get_label() == "_offscale_spectrum" for c in ax.collections
    ):
        return
    wave, data = map(np.asarray, lines["data"].get_data())
    valid = np.isfinite(data) & np.isfinite(wave)
    if not valid.any():
        return
    wave, data = wave[valid], data[valid]
    model = np.asarray(lines["total model"].get_ydata())[valid]
    flux = np.concatenate([data, model[np.isfinite(model)]])
    low, high = np.percentile(flux, [0.5, 99.5])
    low = min(low, 0.0)
    span = high - low
    if not span > 0:
        return
    bottom, top = low - 0.10 * span, high + 0.15 * span
    ax.set_ylim(bottom, top)
    padding = 0.01 * np.ptp(wave)
    left, right = wave.min() - padding, wave.max() + padding
    ax.set_xlim(left, right)
    for text in ax.texts:
        if text.get_rotation() == 90 and text.get_transform() == ax.transData:
            if not left <= text.get_position()[0] <= right:
                text.set_visible(False)
            text.set_y(top - 0.025 * span)
            text.set_x(max(left + 0.015 * (right - left), text.get_position()[0]))
    for mask, edge, symbol in [
        (data > top, top - 0.04 * span, "^"),
        (data < bottom, bottom + 0.04 * span, "v"),
    ]:
        if mask.any():
            ax.scatter(
                wave[mask],
                np.full(mask.sum(), edge),
                color="#333333",
                marker=symbol,
                s=12,
                linewidths=0,
                zorder=8,
                label="_offscale_spectrum",
            )
    if "psf model" in lines:
        model = lines["psf model"]
        x, y = map(np.asarray, model.get_data())
        for mask, value, marker in [
            (y > top, top - 0.04 * span, "^"),
            (y < bottom, bottom + 0.04 * span, "v"),
        ]:
            if mask.any():
                ax.plot(
                    x[mask],
                    np.full(mask.sum(), value),
                    marker,
                    color=model.get_color(),
                    ms=7,
                    mec="white",
                    mew=0.65,
                    zorder=11,
                    label="Off-scale PSF",
                )


def residual_limits(ax, artist):
    """Zoom on the residual core, showing all off-scale samples at their wavelengths."""
    if any(c.get_label() == "_offscale_residual" for c in ax.collections):
        return
    wave = np.asarray(artist.get_xdata())
    residual = np.ma.masked_invalid(
        np.ma.asarray(artist.get_ydata(), dtype=float)
    ).filled(np.nan)
    if not np.isfinite(residual).any():
        return
    # Median absolute deviation about the expected zero, in Gaussian sigma units.
    limit = max(3.0, 3.0 * 1.4826 * np.nanmedian(np.abs(residual)))
    ax.set_ylim(-limit, limit)
    for sign, marker in ((1, "^"), (-1, "v")):
        outside = sign * residual > limit
        if outside.any():
            ax.scatter(
                wave[outside],
                np.full(outside.sum(), sign * 0.90 * limit),
                color="#b0293f",
                marker=marker,
                s=16,
                label="_offscale_residual",
                linewidths=0,
                zorder=8,
            )
