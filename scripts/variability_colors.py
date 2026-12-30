"""Paper color diagnostics for matched-night fractional variability.

The fit is an individual quasar measurement. The wavelength cells summarize
the data for display. Neither smoothing nor passband shading changes the fit.
"""

import itertools
import warnings
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.ticker import AutoMinorLocator, FixedLocator, MaxNLocator, NullFormatter

if __package__:
    from .plot_continuum_rms_vs_wavelength import BANDS, PIVOT
else:
    from plot_continuum_rms_vs_wavelength import BANDS, PIVOT

black, blue, red, teal, gold = "#222b38", "#17579a", "#c22040", "#0e746e", "#a5640a"
ink, muted = "#112e45", "#536d82"
numcol, rcol = "#047d70", "#c44332"
BAND_ORDER = ("u", "g", "i")
RATIO_LIMITS = [(0.80, 2.0), (0.69, 1.91), (0.50, 1.26)]
MIN_QUASARS = 24
MIN_PLATES = 8
# Nominal line centers and absorption edges, in rest-frame Angstroms.
FEATURES = [
    ("Lyman limit", 912.0),
    (r"Ly$\alpha$", 1215.67),
    ("Si IV + O IV]", 1400.0),
    ("C IV", 1549.0),
    ("C III]", 1908.73),
    ("Mg II", 2798.0),
    ("Balmer edge", 3646.0),
    (r"H$\gamma$", 4340.47),
    (r"H$\beta$", 4861.33),
    ("[O III]", 5006.84),
    (r"H$\alpha$", 6562.8),
]


def filter_curves():
    """Load photon throughput from the installed package without initializing JAX."""
    spec = find_spec("jaxsedfit")
    if spec is None or not spec.origin:
        raise FileNotFoundError("Install jaxsedfit for the SDSS transmission curves")
    root = Path(spec.origin).parent / "resources" / "filters" / "sloan" / "sdss"
    curves = {}
    for b in BANDS:
        x, y = np.loadtxt(root / f"SLOAN_SDSS.{b}.dat").T
        if not (np.isfinite([x, y]).all() and np.all(np.diff(x) > 0) and y.min() >= 0 and y.max() > 0):
            raise ValueError(f"Invalid SDSS {b} transmission curve")
        curves[b] = x, y / y.max()
    return curves


def open_medians(ax, x, y, lo, hi, color, marker, ms):
    """Cover the center of each interval with an opaque white symbol."""
    ax.errorbar(
        x,
        (lo + hi) / 2,
        yerr=(hi - lo) / 2,
        fmt="none",
        ecolor=color,
        capsize=3,
        capthick=1.4,
        elinewidth=1.55,
        zorder=12,
    )
    ax.plot(
        x,
        y,
        ls="none",
        marker=marker,
        mfc="white",
        mec=color,
        mew=1.8,
        ms=ms,
        zorder=15,
        alpha=1.0,
    )


def stroke(ax, x, y, color, ls, width=3.4):
    lw = width if ls == "-" else width * 0.87
    (line,) = ax.plot(x, y, ls=ls, c=color, lw=lw, zorder=5 if ls == "-" else 6)
    if ls == "--":
        line.set_dashes([3.35, 2.88])
    line.set_path_effects([withStroke(linewidth=lw * 1.61, foreground="white")])


def color_pairs(points):
    """Only pair bands of the same object. The common driver amplitude cancels."""
    keys = ["oid", "plate", "z"]
    r = points[points.band == "r"]
    v = points[points.band.isin(BAND_ORDER)].merge(r, on=keys, suffixes=("", "_r"), validate="m:1")
    data = v.total / v.total_r
    model = v.model / v.model_r
    return v[keys + ["band", "rf"]].assign(data=data, predicted=model, residual=100 * (data / model - 1))


def binned(q, x, y, edges, draws=1600):
    """For each cell draw plates with replacement and retain whole clusters."""
    rng = np.random.default_rng(3872213 + len(x))
    rows = []
    for l, r in itertools.pairwise(edges):
        mask = (x >= l) & (x < r)
        p, ip = np.unique(q.plate.to_numpy()[mask], return_inverse=True)
        if mask.sum() < MIN_QUASARS or len(p) < MIN_PLATES:
            continue
        yy = y[mask]
        order = np.argsort(yy)
        yy = yy[order]
        # Compare exact ranks under repeated plates. Bound peak memory for
        # the full survey, even when a wavelength cell contains many objects.
        chunk = max(1, 1_000_000 // len(yy))
        boot = []
        for k in range(0, draws, chunk):
            weights = rng.multinomial(len(p), np.full(len(p), 1 / len(p)), size=min(chunk, draws - k))
            cdf = np.cumsum(weights[:, ip[order]], axis=1, dtype=np.int32)
            h = cdf[:, -1, None]
            boot.append((yy[np.argmax(2 * cdf >= h, axis=1)] + yy[np.argmax(2 * cdf > h, axis=1)]) * 0.5)
        lo, hi = np.quantile(np.concatenate(boot), [0.16, 0.84])
        rows.append(
            {
                "x": np.median(x[mask]),
                "median": np.median(yy),
                "p16": lo,
                "p84": hi,
                "count": mask.sum(),
                "plates": len(p),
            }
        )
    return pd.DataFrame(rows)


def bin_colors(pairs):
    records = []
    for b, g in pairs.groupby("band"):
        x = g.rf.to_numpy()
        edges = np.linspace(x.min(), np.nextafter(x.max(), np.inf), 12)
        for name in ["data", "predicted", "residual"]:
            t = binned(g, x, g[name].to_numpy(), edges)
            if not t.empty:
                records.append(t.assign(band=b, series=name))
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=["band", "series"])


def smooth(s, v, h=0.048, npts=165, nminimum=25):
    """Robust local linear fits in log wavelength with no binning."""
    # Gaussian kernel, three steps of robust local linear regression in log wavelength.
    # Data are never binned. Avoid drawing a curve where it is just one or two quasars.
    order = np.argsort(s)
    x = np.log(s[order])
    y = v[order]
    xq = np.linspace(np.quantile(x, 0.005), np.quantile(x, 0.995), npts)
    yq = np.full(len(xq), np.nan)
    for n, x0 in enumerate(xq):
        lo, hi = np.searchsorted(x, x0 + np.array([-4 * h, 4 * h]))
        X = x[lo:hi] - x0
        Y = y[lo:hi]
        w = np.exp(-0.5 * (X / h) ** 2)
        if len(w) < nminimum or w.sum() ** 2 / (w @ w) < nminimum:
            continue
        w0 = w
        for j in range(4):
            s0 = w.sum()
            s1 = w @ X
            s2 = w @ (X * X)
            v0 = w @ Y
            v1 = w @ (X * Y)
            det = s0 * s2 - s1 * s1
            if det < 1.0e-13:
                break
            a = (v0 * s2 - v1 * s1) / det
            b = (v1 * s0 - v0 * s1) / det
            res = abs(Y - a - b * X)
            nearby = res[abs(X) < 1.5 * h]
            if not len(nearby):
                break
            sigma = max(1.0e-6, np.median(nearby) * 1.4826)
            w = w0 * np.minimum(1.0, 1.345 * sigma / np.maximum(res, 1.0e-12))
            yq[n] = a
    return np.exp(xq), yq


def bandmarks(ax, b, xc, zc, lookup, j):
    L = len(FEATURES)
    ax.set_ylim(-0.57, L - 0.39)
    ax.set_yticks(np.arange(L))
    ax.set_yticklabels(
        ([f"{nm}  {w:.0f}" for nm, w in FEATURES][::-1] if j == 0 else [""] * L),
        fontsize=10.5,
    )
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.tick_params(axis="y", pad=5, length=0)
    for i, (nm, w0) in enumerate(reversed(FEATURES)):
        # Each strip uses a single line/edge, moved across each filter, no etas.
        if i % 2 == 0:
            ax.axhspan(i - 0.48, i + 0.48, fc="#f3f5f8", lw=0, zorder=0)
        for v, c, d in [(b, numcol, 0.178), ("r", rcol, -0.178)]:
            w, s = lookup[v]
            p = np.where(zc >= 0, np.interp((1 + zc) * w0, w, s, left=0, right=0), 0.0)
            rgba = np.tile(np.r_[to_rgb(c), 1.0], (1, len(xc), 1))
            rgba[0, :, 3] = p
            ax.imshow(
                rgba,
                origin="lower",
                aspect="auto",
                extent=[xc[0], xc[-1], i + d - 0.162, i + d + 0.162],
                interpolation="bilinear",
                zorder=2,
            )
            # Mark the nominal effective-wavelength crossing.
            z0 = BANDS[v] / w0 - 1
            if zc.min() <= z0 <= zc.max():
                x0 = np.interp(z0, zc, xc) if zc[-1] > zc[0] else np.interp(z0, zc[::-1], xc[::-1])
                ax.plot(
                    [x0, x0],
                    [i + d - 0.165, i + d + 0.165],
                    lw=1.1,
                    c="white",
                    zorder=4,
                    solid_capstyle="butt",
                )


def ratio_limits(ax, limits, tables, pad):
    """Zoom moderately but keep every interval visible for the current fit."""
    lo, hi = limits
    for q in tables:
        if not q.empty:
            lo = min(lo, q.p16.min() - pad)
            hi = max(hi, q.p84.max() + pad)
    ax.set_ylim(lo, hi)


def color_figure(pairs, filters, *, bins=None, coordinate="wave"):
    """Same fits in both coordinates. The emission features use measured throughput."""
    show = bins is not None
    zaxis = coordinate == "z"
    fig, axes = plt.subplots(
        2 if show else 3,
        3,
        figsize=(14.5, 8.15) if show else (15.6, 9.72),
        sharex="col",
        gridspec_kw={"height_ratios": [1.18, 1] if show else [1.23, 0.84, 1.08]},
    )
    fig.subplots_adjust(
        left=0.074 if show else 0.128,
        right=0.987,
        bottom=0.139 if show else 0.127,
        top=0.799 if show else 0.83,
        wspace=0.18,
        hspace=0.081,
    )
    title = (
        "Variability ratios across rest-frame wavelength"
        if show
        else "Color variability and spectral features"
    )
    fig.text(0.04, 0.97, title, weight="bold", size=18, color=ink, va="top")
    fig.text(
        0.981,
        0.96,
        f"{pairs.oid.nunique():,} quasars with color ratios",
        color=muted,
        size=12.5,
        ha="right",
        va="top",
    )
    handles = [
        Line2D(
            [],
            [],
            lw=2.8,
            color=c,
            ls=ls,
            marker=m if show else "none",
            mfc="white",
            mec=c,
            mew=1.7,
            ms=8,
            label=lab,
        )
        for c, ls, m, lab in [
            (black, "-", "o", "Observed RMS"),
            (blue, "--", "s", "Fitted RMS"),
        ]
    ]
    if not show:
        handles.extend(
            [
                Patch(fc=numcol, label="Numerator band ($u$, $g$ or $i$)"),
                Patch(fc=rcol, label="Reference band ($r$)"),
            ]
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.936),
        ncol=len(handles),
        frameon=False,
        fontsize=12,
        handlelength=2.6,
        columnspacing=2.4,
    )
    for j, b in enumerate(BAND_ORDER):
        a, c = axes[:2, j]
        d = pairs[pairs.band == b]
        a.set_title(
            f"{b}/r variability     ·     {len(d):,} AGNs",
            color=ink,
            size=12.6,
            weight="bold",
            pad=8,
        )
        if d.empty:
            for ax in axes[:, j]:
                ax.set_axis_off()
            a.text(0.5, 0.5, "No matched bands", transform=a.transAxes, ha="center")
            continue
        rf = d.rf.to_numpy()
        xx = d.z.to_numpy() if zaxis else rf
        if zaxis:
            lo, hi = 0.0, pairs.z.max() + 0.17
        else:
            span = max(50.0, np.ptp(rf))
            lo, hi = rf.min() - span * 0.03, rf.max() + span * 0.03
        if show:
            step = 0.205 * np.ptp(rf) / 11
            sub = bins[bins.band == b]
            if not sub.empty:
                lo, hi = np.quantile(rf, [0.005, 0.995])
                lo, hi = min(lo, sub.x.min() - step), max(hi, sub.x.max() + step)
                pad = max(50.0, hi - lo)
                lo, hi = lo - 0.045 * pad, hi + 0.056 * pad
            for t, key, col, marker, shift in [
                (a, "data", black, "o", -step),
                (a, "predicted", blue, "s", step),
                (c, "residual", blue, "o", 0.0),
            ]:
                h = sub[sub.series == key]
                if not h.empty:
                    open_medians(
                        t,
                        h.x + shift,
                        h["median"],
                        h.p16,
                        h.p84,
                        col,
                        marker,
                        8.5 if marker == "s" else 9.2,
                    )
            c.text(
                0.961,
                0.9,
                f"Median {d.residual.median():+.1f}%",
                transform=c.transAxes,
                ha="right",
                weight="bold",
                size=11.7,
                color=ink,
                bbox={"fc": "white", "ec": "none", "pad": 1.3},
            )
            ratio_limits(a, RATIO_LIMITS[j], [sub[sub.series != "residual"]], 0.05)
            ratio_limits(c, (-30, 30), [sub[sub.series == "residual"]], 3.0)
        else:
            a.set_ylim(*RATIO_LIMITS[j])
            c.set_ylim(-30, 30)
            grid = np.linspace(lo, hi, 1900)
            zz = grid if zaxis else BANDS[b] / grid - 1
            bandmarks(axes[2, j], b, grid, zz, filters, j)
            if not j:
                axes[2, j].set_ylabel("Rest wavelength (Å)", size=11.5)
            for key, col in [(b, numcol), ("r", rcol)]:
                zly = BANDS[key] / 1215.67 - 1
                mark = zly if zaxis else BANDS[b] / (1 + zly)
                if not lo < mark < hi:
                    continue
                for t in (a, c):
                    t.axvline(mark, ls=":", lw=1.4, c=col, zorder=3)
                if zaxis or key != "r" or b == "u":
                    pos = np.clip((mark - lo) / (hi - lo), 0.075, 0.925)
                    a.text(
                        pos,
                        0.93,
                        r"Ly$\alpha$ " + key,
                        ha="center",
                        va="center",
                        color=col,
                        transform=a.transAxes,
                        fontsize=10.5,
                        weight="bold",
                        bbox={"fc": "white", "ec": "none", "pad": 1.4},
                        zorder=10,
                    )
        for t, col, field, ls in [
            (a, black, "data", "-"),
            (a, blue, "predicted", "--"),
            (c, blue, "residual", "-"),
        ]:
            y = d[field].to_numpy()
            t.scatter(
                xx,
                y,
                c=col if t is a else black,
                s=8,
                alpha=0.07 if show else 0.105,
                linewidth=0,
                rasterized=True,
                zorder=1,
            )
            xf, yf = smooth(rf, np.log(y) if t is a else y)
            xf = BANDS[b] / xf - 1 if zaxis else xf
            ix = xf.argsort()
            stroke(t, xf[ix], np.exp(yf[ix]) if t is a else yf[ix], col, ls)
        a.axhline(1, lw=1.0, ls=":", c=muted, zorder=0)
        c.axhline(0, lw=1.0, ls="--", c=muted, zorder=0)
        a.set_xlim(lo, hi)
        for t in (a, c):
            t.yaxis.set_major_locator(MaxNLocator(5))
            t.yaxis.set_minor_locator(AutoMinorLocator())
        c.xaxis.set_major_locator(MaxNLocator(5 if show else 6))
        c.xaxis.set_minor_locator(AutoMinorLocator())
        if not j:
            a.set_ylabel("Fractional RMS ratio", size=12.5)
            c.set_ylabel("Observed / model − 1  (%)", size=11.5)
    fig.text(
        0.54,
        0.066,
        "Redshift  $z$" if zaxis else "Rest-frame wavelength of the numerator band (Å)",
        ha="center",
        color=ink,
        size=13,
    )
    note = (
        "White symbols show binned medians with 68% plate-bootstrap intervals. Symbols are staggered for clarity."
        if show
        else "Color intensity shows transmission at each redshift. White ticks mark the band centers."
    )
    fig.text(
        0.514,
        0.019,
        f"Curves use individual measurements. {note}",
        ha="center",
        color=muted,
        size=11,
    )
    return fig


def within_slopes(data):
    """Slope of each normalized series over the same bands of each object."""
    x = np.log(data.rf / PIVOT)
    dx = x - x.groupby(data.oid).transform("mean")
    info = (dx**2).groupby(data.oid).sum()
    out = data.drop_duplicates("oid").set_index("oid")[["plate", "eta", "z"]].copy()
    out["rf"] = PIVOT * np.exp(x.groupby(data.oid).mean())
    for col in ("total", "obs", "prediction"):
        out[col] = (dx * np.log(data[col])).groupby(data.oid).sum() / info
    return out.reset_index()


def _series(ax, q, field, c, m, ls, edges, shift, log, *, power=None):
    x = q.rf.to_numpy()
    y = q[field].to_numpy()
    if log:
        y = y * 100.0
    ax.scatter(x, y, s=6.2, alpha=0.046, linewidth=0, marker=m, color=c, rasterized=True)
    if power is not None:
        xx = np.geomspace(x.min(), x.max(), 130)
        yy = (xx / PIVOT) ** power
    else:
        xx, yy = smooth(x, np.log(y) if log else y, h=0.071)
        if log:
            yy = np.exp(yy)
    stroke(ax, xx, yy, c, ls, 3.0)
    summary = binned(q, np.log(x), y, edges)
    if not summary.empty:
        xp = np.exp(summary.x + shift * (edges[1] - edges[0]))
        open_medians(
            ax,
            xp,
            summary["median"],
            summary.p16,
            summary.p84,
            c,
            m,
            8.8 if m == "o" else 8.1,
        )


def _waveaxis(ax, low, high):
    ax.set_xscale("log")
    marks = [v for v in (800, 1000, 1300, 1700, 2100, 2500, 3000, 4000, 5000, 6500) if low <= v <= high]
    ax.set_xticks(marks, labels=[str(v) for v in marks])
    ax.set_xlim(low, high)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.axvline(PIVOT, color="#768393", ls=":", lw=1.1, zorder=0)


def slope_figure(points, slopes, stats, *, absolute):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.6, 6.1))
    fig.subplots_adjust(left=0.072, right=0.983, bottom=0.205, top=0.758, wspace=0.191)
    title = (
        "Observed RMS and the fitted continuum exponent"
        if absolute
        else "Wavelength dependence of quasar variability"
    )
    fig.text(0.05, 0.967, title, fontsize=17, weight="bold", va="top", color=ink)
    fig.text(
        0.05,
        0.87,
        f"{len(slopes):,} quasars   /   {len(points):,} measurements",
        fontsize=11.5,
        color=muted,
    )
    _waveaxis(a, 780, 7650)
    _waveaxis(b, 920, 5850)
    a.set_yscale("log")
    a.set_xlabel("Rest-frame wavelength (Å)")
    b.set_ylabel(r"Wavelength exponent $\eta$")
    b.set_xlabel("Rest-frame wavelength at the center of the bands (Å)")

    def legend(c, m, l, lab):
        return Line2D(
            [],
            [],
            marker=m,
            ls=l,
            color=c,
            ms=8,
            mfc="white",
            mec=c,
            mew=1.65,
            lw=2.6,
            label=lab,
        )

    if absolute:
        ea = np.linspace(np.log(830), np.log(7450), 14)
        eb = np.linspace(np.log(1150), np.log(5350), 13)
        _series(a, points, "total", black, "o", "-", ea, -0.204, True)
        keys = [legend(black, "o", "-", "Observed RMS")]
        if np.isfinite(points.predicted_rms).all() and (points.predicted_rms > 0).all():
            _series(a, points, "predicted_rms", blue, "s", "--", ea, 0.204, True)
            keys.append(legend(blue, "s", "--", "Fitted model"))
        else:
            warnings.warn(
                "Omitting absolute model RMS. Supply positive rms_pred or sig per band.", stacklevel=2
            )
        _series(b, slopes, "eta", teal, "o", "-", eb, -0.204, False)
        _series(b, slopes, "prediction", blue, "s", "--", eb, 0.204, False)
        keys.append(legend(teal, "o", "-", r"Fitted $\eta$ parameter"))
        if len(keys) == 2:
            keys.append(legend(blue, "s", "--", "Continuum slope"))
        a.set_ylim(1.9, 93)
        a.set_ylabel("Fractional RMS (%)")
        ticks = [2, 3, 5, 8, 12, 20, 30, 50, 80]
        b.set_ylim(-1.31, 0.22)
        notes = [
            (teal, f"Fitted exponent   {slopes.eta.median():.3f}"),
            (blue, f"Continuum slope   {slopes.prediction.median():.3f}"),
        ]
        text = "The fitted exponent describes the continuum before smoothing and color contrast. The blue slope includes these effects."
    else:
        keys = []
        notes = []
        for j, (c, m, ls, lab, key, name) in enumerate(
            [
                (gold, "D", ":", "Observed variability", "total", "tot"),
                (red, "o", "-", "Spectrally corrected variability", "observed", "spec"),
                (blue, "s", "--", "Light-curve continuum", "eta", "LC"),
            ]
        ):
            keys.append(legend(c, m, ls, lab))
            shift = (j - 1) * 0.294
            _series(
                a,
                points,
                ["total_2500", "corrected_2500", "model_2500"][j],
                c,
                m,
                ls,
                np.linspace(np.log(830), np.log(7450), 11),
                shift,
                False,
                power=stats[key],
            )
            _series(
                b,
                slopes,
                ["total", "obs", "prediction"][j],
                c,
                m,
                ls,
                np.linspace(np.log(1150), np.log(5350), 11),
                shift,
                False,
            )
            notes.append(
                (
                    c,
                    rf"$\eta_{{\rm {name}}}={stats[key]:.3f}\,\pm\,{stats[key + '_se']:.3f}$",
                )
            )
        a.set_ylim(0.235, 4.25)
        ticks = [0.25, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0, 4.0]
        a.set_ylabel("Fractional RMS relative to 2500 Å")
        b.set_ylim(-2.65, 1.45)
        text = "Left, a separate normalization for every quasar. Right, slopes measured across the same bands for each quasar."
    a.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
    a.yaxis.set_minor_formatter(NullFormatter())
    b.yaxis.set_minor_locator(AutoMinorLocator())
    for j, (c, note) in enumerate(notes):
        t = b if absolute else a
        t.text(
            0.968,
            0.927 - 0.08 * j,
            note,
            transform=t.transAxes,
            ha="right",
            color=c,
            weight="bold",
            fontsize=11.5,
            bbox={"fc": "white", "ec": "none", "alpha": 0.95, "pad": 0.3},
        )
    fig.legend(
        handles=keys,
        loc="center right",
        bbox_to_anchor=(0.984, 0.88),
        ncol=3,
        frameon=False,
        fontsize=11.0,
        columnspacing=1.3,
    )
    fig.text(
        0.05,
        0.075,
        "White symbols show binned medians with 68% plate-bootstrap intervals. Curves use individual measurements.",
        size=11,
        color=muted,
    )
    fig.text(0.05, 0.027, text, size=10.9, color=muted)
    return fig


def figures(pooled, filters, output):
    """Emit all standard diagnostics with one band membership and one calibration."""
    points = pooled.points
    slopes = within_slopes(points)
    slopes.to_csv(f"{output}_per_quasar.csv", index=False)
    for absolute, suffix in [(False, "_slopes"), (True, "_rms")]:
        yield (
            suffix,
            slope_figure(points, slopes, pooled.slopes.iloc[0], absolute=absolute),
        )
    pairs = color_pairs(points)
    if pairs.empty:
        warnings.warn(
            "No paired bands with a measured reference r band for color ratios",
            stacklevel=2,
        )
        return
    pairs.to_csv(f"{output}_color_points.csv", index=False)
    bins = bin_colors(pairs)
    bins.to_csv(f"{output}_color_bins.csv", index=False)
    yield "_color", color_figure(pairs, filters, bins=bins)
    yield "_color_wavelength", color_figure(pairs, filters)
    yield "_color_redshift", color_figure(pairs, filters, coordinate="z")
