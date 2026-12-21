"""Compare continuum spectra and eta for matched light-curve models.

The spectral inputs, calibrated observations, inclusion decisions and
observation times stay fixed. The redshift bins are diagnostics only.
See docs/notes/continuum_rms.md for the archive and input conventions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

if __package__:
    from . import plot_continuum_rms_vs_wavelength as rms
else:
    import plot_continuum_rms_vs_wavelength as rms

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

EDGES = [0, 0.44, 0.65, 0.80, 0.95, 1.10, 1.25, 1.40, 1.55, 1.70, 1.85, 2.0, 2.15, 2.30, 2.60, np.inf]
RED, BLUE, GOLD, INK, GREY = "#B31D4A", "#185EB0", "#AC7216", "#102F57", "#415776"
NAMES = ["One timescale", "Two timescales", "Illumination + disk"]
KEYS = ["oid", "band"]
DESIGN = ["plate", "z", "rf"]
MODELS = ["eta", "U", "V", "W"]
SHARED = ["obs", "fac", "Z", "c", "g"]


def align_to_reference(model, reference):
    """Require the same quasars, bands, design and measured inputs."""
    if model.duplicated(KEYS).any() or reference.duplicated(KEYS).any():
        raise ValueError("Duplicate quasar and band")
    index = pd.MultiIndex.from_frame(reference[KEYS])
    source = model.set_index(KEYS)
    if len(source) != len(index) or not index.isin(source.index).all():
        raise ValueError("All models must use the same quasars and bands")
    aligned = source.loc[index].reset_index()
    for k in DESIGN + [x for x in SHARED if x in aligned]:
        if not np.allclose(aligned[k], reference[k], rtol=1.0e-9, atol=1.0e-10):
            raise ValueError(f"Mismatched {k} between models")
    return aligned


def prepare(one, two, physical=None):
    """Keep every band in the reference file. No post-fit inner joins."""
    right = two.reset_index(drop=True)
    models = [align_to_reference(one, right), right]
    if physical is not None:
        models.append(align_to_reference(physical, right))
    if (right.z == 0.44).any():
        raise ValueError("The strict redshift split excludes z = 0.44. Remove ties from all inputs.")
    if not np.isfinite(right[SHARED]).all().all() or (right[["obs", "Z", "fac", "c"]] <= 0).any().any():
        raise ValueError("Check the common RMS, band calibration, continuum and flux reference")
    if (right.g < 0).any() or (right.plate % 1 != 0).any():
        raise ValueError("Expected nonnegative line response and integer plate IDs")
    rows = right[KEYS + DESIGN].copy()
    x = np.log(right.rf / rms.PIVOT)
    dx = x - x.groupby(right.oid).transform("mean")
    folds = right.plate.astype(int) % 5
    if folds.nunique() < 2:
        raise ValueError("At least two plate groups are required for the line correction")
    for j, model in enumerate(models, 1):
        matched = rms.prepare(model.assign(obs=right.obs, k_current=1.0))
        if not np.allclose(matched.rf, right.rf, rtol=1.0e-8, atol=1.0e-8):
            raise ValueError("Inconsistent rest-frame wavelengths")
        if not np.isfinite(model[MODELS]).all().all() or (model[["U", "W"]] <= 0).any().any():
            raise ValueError("Invalid cadence terms")
        if (model.V**2 > model.U * model.W + 1.0e-10).any():
            raise ValueError("Invalid continuum and echo covariance")
        if j == 3:
            if "B" not in model or not np.isfinite(model.B).all() or (model.B <= 0).any():
                raise ValueError("The illumination model requires a positive disk response B")
            if "frac" not in model or not np.allclose(model.frac, 0.55):
                raise ValueError("Expected the fixed 55 percent slow variance before smoothing")
            mix = model.B
        else:
            mix = np.ones(len(x)) if j == 1 else rms.light_curve_ratio(np.exp(x), 0.0)
            if "B" in model and not np.allclose(model.B, mix):
                raise ValueError("Unexpected fast and slow variance mixture")
        # Only a common color estimated on *other plates* enters the echo
        # correction. The fitted per-object eta enters the comparison alone.
        e, amplitude = correct(x, dx, folds, right, model)
        rows[f"echo_eta{j}"] = e
        rows[f"rms{j}"] = amplitude
        rows[f"eta{j}"] = model.eta
        rows[f"fit{j}"] = np.exp(model.eta * x)
        rows[f"mix{j}"] = mix
    return rows


def correct(x, dx, folds, data, model):
    """Use the finite-window continuum variance U, cross term V and echo variance W."""

    def amplitude(e):
        line = data.g * np.exp(-e * x)
        variance = data.c**2 * model.U + 2 * data.c * line * model.V + line**2 * model.W
        if (variance <= 0).any():
            raise ValueError("Nonpositive band variance")
        return data.obs / (data.Z * data.fac * np.sqrt(variance))

    e = np.zeros(len(x))
    for k in np.unique(folds):
        train = folds != k

        def score(s, train=train):
            return (dx * (np.log(amplitude(s)) - s * dx))[train].sum()

        e[~train] = brentq(score, -1.5, 0.2)
    return e, amplitude(e)


def line_scores(values, line):
    """Reduced chi squared against the *same* reference curve for each series.

    The first row is the original sample. All subsequent draws share the
    plate resample across bands, the fitted median slope and the exposure
    normalization. Neither a slope nor an offset is optimized against the
    plotted points. Quote a conditional goodness-of-fit diagnostic only.
    """
    result = {}
    for k, label in enumerate(("rms", "lc")):
        diff = values[:, :, k] - line
        draws = diff[1:][np.isfinite(diff[1:]).all(axis=1)]
        d = diff[0]
        n = len(draws)
        chi2 = reduced = np.nan
        rank = 0
        if n > len(d) + 2 and np.isfinite(d).all():
            cov = np.atleast_2d(np.cov(draws, rowvar=False))
            eig, vec = np.linalg.eigh(cov)
            use = eig > max(1.0e-24, eig.max() * 1.0e-11)
            rank = int(use.sum())
            if rank and np.linalg.norm(d @ vec[:, ~use]) <= 1.0e-10:
                chi2 = np.sum((d @ vec[:, use]) ** 2 / eig[use])
                reduced = chi2 / rank
        result.update(
            {
                f"{label}_{name}": v
                for name, v in (("chi2", chi2), ("reduced", reduced), ("dof", rank), ("resamples", n))
            }
        )
    return result


def model_numbers(rows):
    return (1, 2, 3) if "eta3" in rows else (1, 2)


def wavelengths(rows, draws=1200, seed=33987, *, stationary=False):
    """Compare relative amplitude shapes. Each object has a free intercept."""
    cells, stats = [], []
    for j in model_numbers(rows):
        mix = rows[f"mix{j}"] if stationary else 1.0
        r = rows.assign(obs=rows[f"rms{j}"] * mix, prediction=rows[f"fit{j}"] * mix, eta=rows[f"eta{j}"])
        for group, use in enumerate([r.z < 0.44, r.z > 0.44]):
            if not use.any():
                raise ValueError("The wavelength panels require AGNs on both sides of z = 0.44")
            pts, s, pairs, line = rms.analyze_bin(
                r[use], draws, seed + group, comparison="prediction", return_reference=True
            )
            cells.extend(dict(model=j, group=group, **p) for p in pts)
            stats.append(
                {
                    "model": j,
                    "group": group,
                    "n": s["n"],
                    "bracket": s["bracket"],
                    "measured": s["observed"],
                    "measured_se": s["observed_se"],
                    "fitted": s["eta"],
                    "fitted_se": s["eta_se"],
                    "gap": -s["delta"],
                    "gap_se": s["delta_se"],
                    "median_eta": s["lc"],
                    **line_scores(pairs, line),
                }
            )
    return pd.DataFrame(cells), pd.DataFrame(stats)


def individual(rows):
    """Within-object slopes after standardizing the mixture at the pivot."""
    x = np.log(rows.rf / rms.PIVOT)
    dx = x - x.groupby(rows.oid).transform("mean")
    info = rows.groupby("oid", sort=False)[
        ["plate", "z"] + [f"eta{j}" for j in model_numbers(rows)]
    ].first()
    info["weight"] = (dx**2).groupby(rows.oid).sum()
    for j in model_numbers(rows):
        info[f"rms{j}"] = (dx * np.log(rows[f"rms{j}"])).groupby(rows.oid).sum() / info.weight
    return info


def redshifts(rows, draws=2400, seed=76400):
    """Use identical plate resamples and wavelength leverage for each pair."""
    if draws < 2:
        raise ValueError("At least two plate resamples are required")
    objects = individual(rows)
    cells = []
    for k, q in objects.groupby(pd.cut(objects.z, EDGES, labels=False)):
        plates, idx = np.unique(q.plate, return_inverse=True)
        n = len(plates)
        if n < 2:
            raise ValueError("Each occupied redshift bin requires two or more plates")
        w = np.random.default_rng(seed + k).multinomial(n, np.full(n, 1.0 / n), size=draws)
        weights = np.vstack([np.ones(n, dtype=int), w])[:, idx]
        leverage = weights * q.weight.to_numpy()
        leverage /= leverage.sum(axis=1, keepdims=True)
        cell = {"z": q.z.median(), "zmin": q.z.min(), "zmax": q.z.max(), "n": len(q), "plates": n}
        gaps = []
        for j in model_numbers(rows):
            values = q[f"eta{j}"].to_numpy()
            measured = leverage @ q[f"rms{j}"].to_numpy()
            fitted = leverage @ values
            gaps.append(measured - fitted)
            med = rms.repeated_median(values, weights)
            for name, v in [("rms", measured), ("fit", fitted), ("median", med), ("gap", gaps[-1])]:
                cell[f"{name}{j}"] = v[0]
                cell[f"{name}{j}_se"] = v[1:].std(ddof=1)
        shift = gaps[1] - gaps[0]
        cell.update(shift=shift[0], shift_se=shift[1:].std(ddof=1))
        if len(gaps) == 3:
            change = gaps[2] - gaps[1]
            cell.update(physical_shift=change[0], physical_shift_se=change[1:].std(ddof=1))
        cells.append(cell)
    return pd.DataFrame(cells)


def panel_title(fig, title, right):
    fig.text(0.094, 0.985, title, fontsize=17.0, ha="left", va="top", color=INK, weight="bold")
    fig.text(0.982, 0.974, right, ha="right", va="top", fontsize=12.95, color=BLUE)
    fig.text(
        0.094,
        0.934,
        "Corrected for noise, seeing, host light, delayed emission, band calibration and time coverage",
        fontsize=12.06,
        ha="left",
        va="top",
        color=GREY,
    )


def plot_wavelength(cells, stats, *, stationary=False, paper=False):
    with plt.style.context(["default", str(rms.STYLE)]):
        nrows = stats.model.nunique()
        height = 1.9 + 3.5 * nrows
        if paper:
            height -= 0.67
        f, axes = plt.subplots(
            nrows, 2, figsize=(13.86, height), gridspec_kw={"width_ratios": [1.0, 1.28]}
        )
        f.subplots_adjust(
            left=0.098,
            right=0.982,
            bottom=0.10 if nrows == 2 else 0.085,
            top=(0.815 if nrows == 2 else 0.867) if paper else (0.779 if nrows == 2 else 0.837),
            wspace=0.145,
            hspace=0.335,
        )
        for j, row in enumerate(axes, 1):
            for k, a in enumerate(row):
                p = cells[(cells.model == j) & (cells.group == k)]
                s = stats[(stats.model == j) & (stats.group == k)].iloc[0]
                a.set_xscale("log")
                a.set_yscale("log")
                xticks = [
                    [2500, 3000, 3500, 4000, 4500, 5000, 5600],
                    [1000, 1200, 1500, 1800, 2200, 2500, 3000, 3500, 4200, 5100],
                ][k]
                yticks = [
                    [0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1],
                    [0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2],
                ][k]
                rms.ticks(a.xaxis, xticks)
                rms.ticks(a.yaxis, yticks)
                lower, upper = [(2360, 5990), (925, 5500)][k]
                a.set_xlim(min(lower, p.rf.min() * 0.98), max(upper, p.rf.max() * 1.02))
                lower, upper = [(0.55, 1.16), (0.546, 2.46)][k]
                a.set_ylim(
                    min(lower, 0.965 * p[["y", "lo", "obs_y", "obs_lo"]].min().min()),
                    max(upper, 1.045 * p[["y", "hi", "obs_y", "obs_hi"]].max().max()),
                )
                a.axvline(rms.PIVOT, ls=":", lw=1.0, c="#A6B3C1", zorder=0)
                a.axhline(1.0, ls=":", lw=1.0, c="#A6B3C1", zorder=0)
                a.tick_params(labelsize=12.1 if paper else 10.9, pad=6)
                if k == 0:
                    a.set_ylabel(NAMES[j - 1], color=INK, fontsize=14.8, weight="bold", labelpad=12.5)
                if j == 1:
                    a.set_title(
                        [r"$z<0.44$", r"$z>0.44$"][k], loc="left", color=INK, fontsize=15.1, pad=35
                    )
                    a.set_title(f"{int(s.n):,} AGNs", loc="right", color=GREY, fontsize=12.1, pad=35)
                for height, series, label, color in [
                    (0.202, "rms", "RMS", RED),
                    (0.067, "lc", "LC", BLUE),
                ]:
                    value = s[f"{series}_reduced"]
                    if np.isfinite(value):
                        number = f"{value:.2f}" if value < 10 else f"{value:.1f}"
                        a.text(
                            0.047,
                            height,
                            rf"$\chi^2_{{\nu,\rm {label}}}$ = {number}",
                            color=color,
                            fontsize=17.2,
                            weight="bold",
                            transform=a.transAxes,
                            va="bottom",
                            ha="left",
                            bbox={"facecolor": "white", "alpha": 0.96, "edgecolor": "none", "pad": 1.0},
                            zorder=9,
                        )
                xx = np.geomspace(min(p.rf.min(), rms.PIVOT), max(p.rf.max(), rms.PIVOT), 180)
                (ref,) = a.plot(
                    xx,
                    (xx / rms.PIVOT) ** s.median_eta,
                    color=GOLD,
                    lw=2.62,
                    zorder=2,
                    label=r"Power law with median fitted $\eta_\sigma$",
                )
                a.text(
                    0.95,
                    0.854,
                    rf"$\eta_{{\rm fit}}={s.median_eta:.3f}$",
                    fontsize=12.4,
                    color=GOLD,
                    ha="right",
                    transform=a.transAxes,
                    bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none", "pad": 1.1},
                )
                lines = {}
                for i, name, prefix, c in [(1, "fitted", "", BLUE), (0, "measured", "obs_", RED)]:
                    x = p.rf.to_numpy()
                    y, lo, hi = [p[prefix + col].to_numpy() for col in ["y", "lo", "hi"]]
                    a.fill_between(x, lo, hi, color=c, alpha=0.122, lw=0, zorder=1)
                    a.vlines(x, lo, hi, lw=1.5, color=c, zorder=3)
                    width = [0.0055, 0.008][k]
                    for v in (lo, hi):
                        a.hlines(v, (1.0 - width) * x, (1.0 + width) * x, color=c, lw=1.4, zorder=3)
                    (lines[i],) = a.plot(
                        x,
                        y,
                        color=c,
                        ls=(0, (4.0, 2.1)) if i else "-",
                        marker="s" if i else "o",
                        lw=2.0,
                        ms=7.74 if i else 8.36,
                        mew=1.78 if i else 0.98,
                        mfc="white" if i else c,
                        mec=c if i else "white",
                        zorder=5 - i,
                        label="Light-curve fit" if i else "Corrected continuum RMS",
                    )
                    lab = ["RMS", "LC,eff"][i]
                    a.text(
                        i,
                        1.028,
                        rf"$\eta_{{\rm {lab}}}={s[name]:.3f}\pm{s[name + '_se']:.3f}$",
                        color=c,
                        ha=["left", "right"][i],
                        fontsize=12.0,
                        transform=a.transAxes,
                        va="bottom",
                    )
        if not paper:
            f.text(
                0.094,
                0.99,
                "Continuum RMS relative to 2500 Å",
                fontsize=16.65,
                ha="left",
                va="top",
                color=INK,
                weight="bold",
            )
            f.text(
                0.982,
                0.98,
                "Long-term continuum response" if stationary else "Mixture standardized to 2500 Å",
                ha="right",
                va="top",
                fontsize=13.0,
                color=INK,
            )
        f.legend(
            handles=[lines[0], lines[1], ref],
            loc="upper center",
            bbox_to_anchor=(0.53, 1.011 if paper else (0.946 if nrows == 3 else 0.932)),
            ncol=3,
            frameon=False,
            fontsize=12.5,
            handlelength=2.42,
            columnspacing=2.25,
        )
        f.text(
            0.537,
            0.009 if paper else (0.036 if nrows == 3 else 0.044),
            "Rest-frame wavelength  (Å)",
            ha="center",
            fontsize=15.8 if paper else 14.2,
        )
        if not paper:
            f.text(
                0.536,
                0.003,
                r"Each $\chi^2_\nu$ compares one curve with the gold power law using paired plate resamples.",
                ha="center",
                va="bottom",
                fontsize=11.25,
                color=GREY,
            )
        return f


def plot_redshift(s):
    with plt.style.context(["default", str(rms.STYLE)]):
        return _plot_redshift(s)


def _plot_redshift(s):
    nmodels = 3 if "gap3" in s else 2
    f, axs = plt.subplots(
        nmodels + 1,
        1,
        sharex=True,
        figsize=(12.45, 4.24 + 2.85 * nmodels),
        gridspec_kw={"height_ratios": [1.0] * nmodels + [0.85]},
    )
    f.subplots_adjust(left=0.098, right=0.983, top=0.84, bottom=0.102, hspace=0.155)
    for i, a in enumerate(axs):
        a.axvline(0.44, c="#8D9CAA", ls=(0, (3.2, 2.8)), lw=1.0, zorder=1)
        a.set_xlim(min(0.255, s.z.min() - 0.05), max(2.906, s.z.max() + 0.05))
        a.xaxis.set_major_locator(MultipleLocator(0.25))
        a.xaxis.set_minor_locator(MultipleLocator(0.05))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}"))
        a.yaxis.set_minor_locator(MultipleLocator(0.025))
        a.yaxis.set_major_locator(MultipleLocator(0.1))
        a.tick_params(pad=5.2, labelsize=11.2)
        a.text(
            0.022,
            0.925 if i < nmodels else 0.058,
            (NAMES[:nmodels] + ["RMS slope − fitted slope"])[i],
            va="top" if i < nmodels else "bottom",
            ha="left",
            fontsize=13.4 if i < nmodels else 12.6,
            weight="bold" if i < nmodels else "normal",
            color=INK,
            transform=a.transAxes,
            zorder=6,
            bbox={"edgecolor": "none", "facecolor": "white", "alpha": 0.89, "pad": 1.4},
        )
        if i < nmodels:
            a.set_ylim(-1.045, -0.312)
        else:
            a.set_ylim(-0.255, 0.202)
            a.axhline(0.0, color="#8495A5", lw=1.06, zorder=1)
        handles = []
        style = (
            [
                (RED, "o", "-", "Continuum from measured RMS"),
                (BLUE, "s", (0, (4, 2)), "Light-curve fit"),
                (GOLD, "D", ":", r"Median fitted $\eta_\sigma$"),
            ]
            if i < nmodels
            else [
                ("#455369", "^", (0, (3.6, 2.4)), NAMES[0]),
                (BLUE, "o", "-", NAMES[1]),
                ("#8E4280", "s", (0, (3.0, 1.65)), NAMES[2]),
            ][:nmodels]
        )
        for j, (c, m, ls, desc) in enumerate(style):
            k = (["rms", "fit", "median"][j] + str(i + 1)) if i < nmodels else "gap" + str(j + 1)
            x = s.z.to_numpy()
            v = s[k].to_numpy()
            e = s[k + "_se"].to_numpy()
            # The median is a descriptive reference only. Use paired errors on both slopes and their difference.
            if i < nmodels and j == 2:
                (line,) = a.plot(
                    x,
                    v,
                    color=GOLD,
                    lw=1.8,
                    marker="D",
                    mfc="white",
                    ms=5.6,
                    mew=1.26,
                    ls=":",
                    label=desc,
                    zorder=2.4,
                )
                handles.append(line)
                continue
            op = (i < nmodels and j == 1) or (i == nmodels and j == 0)
            line = a.errorbar(
                x,
                v,
                yerr=e,
                c=c,
                linewidth=2.06,
                ls=ls,
                marker=m,
                ms=7.36 if op else 8.1,
                mfc="white" if op else c,
                mec=c if op else "white",
                mew=1.63 if op else 0.85,
                elinewidth=1.53,
                capsize=3.05,
                capthick=1.43,
                label=desc,
                zorder=3.5 if op else 4.5,
            )
            handles.append(line[0])
            y0, y1 = a.get_ylim()
            a.set_ylim(min(y0, np.min(v - e) - 0.055), max(y1, np.max(v + e) + 0.10))
        if i == 0:
            f.legend(
                handles=handles,
                labels=[q[-1] for q in style],
                loc="upper center",
                bbox_to_anchor=(0.53, 0.904),
                frameon=False,
                ncol=3,
                fontsize=12.05,
                handlelength=2.52,
                columnspacing=2.05,
            )
        if i == nmodels:
            a.legend(
                handles=handles,
                labels=[q[-1] for q in style],
                loc="upper center",
                bbox_to_anchor=(0.55, 1.0),
                frameon=False,
                ncol=nmodels,
                fontsize=11.45,
                handlelength=2.48,
                columnspacing=1.84,
                borderaxespad=0.35,
            )
    axs[0].text(
        0.44,
        1.007,
        "0.44",
        transform=axs[0].get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=10.8,
        color=GREY,
    )
    panel_title(f, r"Continuum slope $\eta$ versus redshift", f"{s.n.sum():,} matched AGNs")
    f.text(
        0.021,
        0.566,
        r"Wavelength exponent  $\eta$",
        va="center",
        ha="center",
        rotation=90,
        fontsize=14.25,
    )
    axs[-1].set_ylabel(r"$\Delta\eta$", fontsize=14.0, labelpad=8)
    axs[-1].set_xlabel(r"Redshift  $z$", fontsize=13.75, labelpad=5.0)
    f.text(
        0.54,
        0.008,
        r"Points are at median redshift. The two-component models use 55% slow variance before disk smoothing.",
        ha="center",
        va="bottom",
        fontsize=11.65,
        color=GREY,
    )
    limits = [a.get_ylim() for a in axs[:-1]]
    for a in axs[:-1]:
        a.set_ylim(min(p[0] for p in limits), max(p[1] for p in limits))
    return f


def save(fig, stem):
    try:
        for a in fig.axes:
            a.grid(False)
            a.tick_params(which="both", direction="in", top=True, right=True)
        for ext in (".png", ".pdf"):
            fig.savefig(str(stem) + ext, dpi=170, bbox_inches="tight")
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--physical", type=Path, help="Optional illumination and disk table with B and frac"
    )
    parser.add_argument("--one", type=Path, required=True, help="One-driver table")
    parser.add_argument(
        "--two", type=Path, required=True, help="Two-driver table with shared measurements"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("plots/continuum_timescales"), help="Output stem"
    )
    parser.add_argument(
        "--draws", type=int, default=1200, help="Plate resamples for wavelengths, doubled for redshift"
    )
    parser.add_argument(
        "--redshift-draws", type=int, help="Number of plate resamples in the redshift plot"
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Leave the heading and method note to the manuscript caption",
    )
    args = parser.parse_args(argv)
    physical = pd.read_csv(args.physical) if args.physical else None
    rows = prepare(pd.read_csv(args.one), pd.read_csv(args.two), physical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    base = str(args.output)
    redshift = redshifts(
        rows, draws=2 * args.draws if args.redshift_draws is None else args.redshift_draws
    )
    redshift.to_csv(base + "_eta.csv", index=False)
    save(plot_redshift(redshift), base + "_eta")
    for stationary, label in [(False, "_mix"), (True, "_full")]:
        cells, stats = wavelengths(rows, draws=args.draws, stationary=stationary)
        stats.to_csv(base + label + "_summary.csv", index=False)
        cells.to_csv(base + label + "_cells.csv", index=False)
        save(plot_wavelength(cells, stats, stationary=stationary, paper=args.paper), base + label)
        print(label[1:], stats.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
