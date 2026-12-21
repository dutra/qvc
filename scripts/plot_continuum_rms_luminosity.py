"""Compare continuum RMS at fixed redshift using the measured observing window.

Read an already selected table of band measurements or the saved QVC arrays.
All operations here are diagnostics. None changes a spectral or light-curve fit.
See docs/notes/continuum_rms.md for the input and estimand definitions.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.optimize import brentq

if __package__:
    from . import plot_continuum_rms_vs_wavelength as rms
else:
    import plot_continuum_rms_vs_wavelength as rms

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

FIELDS = [
    "oid", "plate", "band", "z", "m2500", "eta", "obs", "seeing_rms",
    "continuum", "echo", "zp", "pivot_over_mean", "U", "V", "W",
]
EXPONENTS = np.array([-0.4125, -0.4125, 0.3375])
LABELS = ["bright", "middle", "faint"]


def cadence_terms(rest_days, tau, r, wavelength_ratio, lag=68.0, *, one_driver=False):
    """Return U,V,W for one band of the two-response or single-driver light curve.

    rest_days must contain the actual accepted epochs in rest-frame days.
    tau and r are the fitted timescale and short-pole ratio. The gradient
    of the continuum at 2500 Å is kept out of these cadence coefficients.
    """
    days = np.asarray(rest_days, dtype=float)
    args = np.array([tau, r, wavelength_ratio, lag])
    if days.ndim != 1 or len(days) < 2 or not np.isfinite(days).all() or np.ptp(days) == 0:
        raise ValueError("Two or more distinct finite epochs are required")
    if not np.isfinite(args).all() or (args <= 0).any() or r >= 1:
        raise ValueError("Expected positive scales and a pole ratio strictly between 0 and 1")
    slow = 0.0 if one_driver else 0.55
    tf = tau / (1 + 8 * slow)
    first = tf / (1 + r)
    times = np.array([first, first * r, 9 * tf])
    weights = np.array([(1 - slow) / (1 - r), -(1 - slow) * r / (1 - r), slow])
    factor = times / (times + lag)
    echo_variance = weights @ factor
    i, j = np.triu_indices(len(days), 1)
    dt = np.abs(days[i] - days[j])
    auto = np.exp(-dt[:, None] / times).mean(axis=0)
    kernel = np.exp(-dt / lag)
    broad = kernel.mean()
    # The cross term is continuous when the echo and driver times coincide.
    cross = np.full(3, np.mean(dt * kernel) / lag)
    away = np.abs(times - lag) > 1e-6 * lag
    cross[away] = times[away] * (auto[away] - broad) / (times[away] - lag)
    u = weights * (1 - auto)
    v = weights * (factor * (1 - 0.5 * (auto + broad)) - 0.5 * cross) / np.sqrt(echo_variance)
    w = (1 - broad - cross) @ (weights * factor) / echo_variance
    color = np.ones(3) if one_driver else wavelength_ratio**EXPONENTS
    return u @ (color**2), v @ color, w


def archive_mask(amplitude, selected, log_wave):
    """Apply the saved experiment's iterative 0.04 dex support criterion."""
    valid = np.isfinite(amplitude) & selected[:, None]
    cell = np.floor(log_wave / (0.04 * np.log(10.0)) + 0.5).astype(int)
    cell -= cell.min()
    while True:
        counts = np.bincount(cell[valid], minlength=cell.max() + 1)
        keep = valid & (valid.sum(axis=1) >= 2)[:, None] & (counts[cell] >= 15)
        if np.array_equal(valid, keep):
            return keep
        valid = keep


def load_archive(root):
    """Retrieve the measured RMS, band responses and moment arrays by ID."""
    tables = root / "tables"
    inputs = root / "inputs"
    meta = pd.read_csv(tables / "source592.csv", index_col="oid")
    mags = pd.read_csv(
        tables / "extend431_30000_plus546_low727.csv", usecols=["oid", "z", "m"], index_col="oid"
    )
    if not meta.index.is_unique or not mags.index.is_unique or meta.used.dtype != bool:
        raise ValueError("Check the object IDs and the boolean selection flag")
    match = mags.loc[meta.index]
    if not np.allclose(meta.z, match.z, rtol=0, atol=1e-9):
        raise ValueError("Inconsistent redshifts across the archived inputs")
    with ExitStack() as files:
        def read(path):
            data = files.enter_context(np.load(path, allow_pickle=False))
            if not np.array_equal(data["oid"], meta.index):
                raise ValueError(f"Unexpected object order in {path}")
            return data

        bands = read(tables / "band592_inputs.npz")
        cadence = read(inputs / "moments593.npz")
        ratios = read(inputs / "ratio662.npz")
        amplitudes = read(inputs / "all651.npz")["A"]
        line = np.einsum("nbj,nj->nb", bands["r"], bands["learned"])
        log_wave = bands["L"]
        expected = np.log(
            np.array(list(rms.BANDS.values())) / (1 + meta.z.to_numpy()[:, None]) / rms.PIVOT
        )
        if not np.allclose(log_wave, expected, atol=1e-9, rtol=0):
            raise ValueError("Band order or rest-frame wavelengths do not match")
        color = np.exp(log_wave[:, :, None] * EXPONENTS)
        u = (cadence["U"] * color**2).sum(axis=2)
        v = (cadence["V"] * color).sum(axis=2)
        w = cadence["W"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = ratios["p"] / ratios["mu"]
        raw, seeing = amplitudes[:, 0], amplitudes[:, 1]
        mask = archive_mask(raw, meta.used.to_numpy(), log_wave)
        mask &= archive_mask(seeing, meta.used.to_numpy(), log_wave)
        mask &= np.isfinite(w) & np.isfinite(ratio) & (ratio > 0)
        mask &= (mask.sum(axis=1) >= 2)[:, None]
        i, j = np.nonzero(mask)
        series = pd.DataFrame({
            "oid": meta.index[i], "plate": meta.plate.to_numpy()[i],
            "band": np.array(list(rms.BANDS))[j], "z": meta.z.to_numpy()[i],
            "m2500": match.m.to_numpy()[i], "eta": meta.eta.to_numpy()[i],
            "obs": raw[i, j], "seeing_rms": seeing[i, j],
            "continuum": bands["C"][i, j], "echo": line[i, j],
            "zp": bands["zp"][i, j], "pivot_over_mean": ratio[i, j],
            "U": u[i, j], "V": v[i, j], "W": w[i, j],
        })
    return series, meta.plate.unique()


def correct(table):
    """Determine the one common continuum exponent used in the echo term."""
    q = table[FIELDS].copy().reset_index(drop=True)
    checked = rms.prepare(q.assign(k_current=1.0))
    q[["rf", "bin"]] = checked[["rf", "bin"]]
    if not np.isfinite(q[FIELDS[3:]]).all().all():
        raise ValueError("Non-finite band data")
    if (q.groupby("oid").m2500.nunique() != 1).any():
        raise ValueError("Each object must have a single intrinsic m2500")
    if (q[["seeing_rms", "continuum", "zp", "pivot_over_mean", "U", "W"]] <= 0).any().any():
        raise ValueError("Nonpositive RMS or transfer scale")
    if (q.echo < 0).any() or (q.V**2 > q.U * q.W + 1e-10).any():
        raise ValueError("Invalid echo gain or covariance terms")
    log_wave = np.log(q.rf / rms.PIVOT)
    dx = (log_wave - log_wave.groupby(q.oid).transform("mean")).to_numpy()
    x = log_wave.to_numpy()
    continuum, line, u, v, w, zp, ref, measured = q[
        ["continuum", "echo", "U", "V", "W", "zp", "pivot_over_mean", "seeing_rms"]
    ].to_numpy().T

    def amplitude(eta):
        echo = line * np.exp(-eta * x)
        variance = continuum**2 * u + 2 * continuum * echo * v + echo**2 * w
        if np.any(variance <= 0):
            raise ValueError("Degenerate band variance")
        return measured / (zp * ref * np.sqrt(variance))

    def score(eta):
        return dx @ np.log(amplitude(eta)) / (dx @ dx) - eta

    pooled = brentq(score, -1.7, 1.0)
    q["mix"] = amplitude(pooled)
    q["physical"] = q.mix * rms.light_curve_ratio(q.rf / rms.PIVOT, 0.0)
    q["old"] = q.obs / (q.continuum + q.echo)
    q["log_wave"] = x
    return q, pooled


def slopes(q):
    """OLS slopes with per-source intercepts, plus a label for brightness."""
    by_id = q.groupby("oid", sort=False)
    objects = by_id[["plate", "z", "bin", "m2500", "eta"]].first().rename(columns={"eta": "lc"})
    x = q.log_wave - by_id.log_wave.transform("mean")
    objects["weight"] = (x**2).groupby(q.oid).sum()
    objects["filters"] = q.band.map({b: 1 << k for k, b in enumerate(rms.BANDS)}).groupby(q.oid).sum()
    for col in ["obs", "mix", "physical"]:
        objects[col] = (x * np.log(q[col])).groupby(q.oid).sum() / objects.weight
    # Intrinsic m2500 is already a rest-frame f_nu magnitude in this archive.
    dm = FlatLambdaCDM(H0=73.6, Om0=0.3).distmod(objects.z.to_numpy()).value
    objects["M"] = objects.m2500 - dm
    return objects


def thirds(objects, width=0.02):
    """Keep equally many bright, middle and faint objects within each cell."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Redshift width must be finite and positive")
    cell = np.floor(objects.z / width).astype(int)
    keys = pd.MultiIndex.from_arrays([objects.bin, cell, objects.filters])
    p = objects.assign(cell=keys.factorize()[0])
    p = p.reset_index().sort_values(["cell", "M", "z", "oid"]).set_index("oid")
    groups = p.groupby("cell", sort=False)
    count = groups.z.transform("size")
    rank = groups.cumcount()
    n = count // 3
    p["label"] = -1
    for k in range(3):
        start = np.rint(k * (count - n) / 2).astype(int)
        p.loc[(rank >= start) & (rank < start + n), "label"] = k
    p = p[p.label >= 0].copy()
    if p.empty:
        raise ValueError("No cell contains three matched objects")
    return p


def compare(p, plates=None, draws=1750, seed=612907):
    """Paired plate bootstrap conditional on the measurement and group assignments."""
    plate_ids = np.unique(p.plate if plates is None else plates)
    n = len(plate_ids)
    if n < 2 or draws < 2:
        raise ValueError("At least two plates and two bootstrap draws are required")
    if not p.plate.isin(plate_ids).all():
        raise ValueError("Plate list does not cover matched objects")
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=draws)
    bag = pd.DataFrame(np.vstack([np.ones(n), counts]).T, index=plate_ids)
    columns = ["obs", "mix", "physical", "lc"]
    rows = []

    def estimates(group):
        x = np.column_stack([np.ones(len(group)), group[columns].to_numpy()])
        total = pd.DataFrame(x * group.weight.to_numpy()[:, None], index=group.plate).groupby(level=0).sum()
        v = bag.loc[total.index].to_numpy().T @ total.to_numpy()
        return v[:, 1:] / np.where(v[:, :1] > 0, v[:, :1], np.nan)

    for j, block in [(-1, p), *p.groupby("bin")]:
        by_group = []
        for label, group in block.groupby("label"):
            stats = estimates(group)
            by_group.append(stats)
            for k, col in enumerate(columns):
                rows.append(_row(j, LABELS[label], col, group, stats[:, k]))
        delta = by_group[-1] - by_group[0]
        for k, col in enumerate(columns):
            rows.append(_row(j, "faint-bright", col, block[block.label != 1], delta[:, k]))
    return pd.DataFrame(rows)


def _row(j, label, series, group, values):
    boot = values[1:]
    if np.isfinite(boot).sum() < 2:
        raise ValueError("Insufficient nonempty plate resamples")
    lo, hi = np.nanquantile(boot, [0.16, 0.84])
    return {
        "bin": j, "group": label, "series": series, "n": len(group),
        "plates": group.plate.nunique(), "cells": group.cell.nunique(),
        "M": group.M.median() if label != "faint-bright" else np.nan,
        "value": values[0], "se": np.nanstd(boot), "lo": lo, "hi": hi,
    }


def plot_luminosity(summary, width):
    """Compare the three wavelength slopes at each luminosity."""
    with plt.style.context(["default", str(rms.STYLE)]):
        f, axes = plt.subplots(2, 3, figsize=(14.4, 8.65), sharey=True)
        f.subplots_adjust(left=0.073, right=0.986, bottom=0.126, top=0.823, wspace=0.13, hspace=0.308)
        curves = [
            ("obs", "Observed RMS", rms.amber, "D", "--"),
            ("lc", "Light-curve fit", rms.teal, "s", "-."),
            ("mix", "RMS corrected to the 2500 Å mix", rms.red, "o", "-"),
        ]
        use = summary[summary.group.isin(LABELS) & summary.series.isin(["obs", "lc", "mix"])]
        limits = use[use.bin >= 0]
        low = min(-0.923, (limits.value - limits.se).min() - 0.03)
        high = max(-0.276, (limits.value + limits.se).max() + 0.03)
        for i, ax in enumerate(axes.flat):
            block = use[use.bin == i]
            if block.empty:
                ax.set_axis_off()
                continue
            for k, (name, _, color, marker, style) in enumerate(curves):
                g = block[block.series == name].set_index("group").loc[LABELS]
                ax.errorbar(
                    g.M, g.value, yerr=g.se, color=color, marker=marker, linestyle=style,
                    ms=8.7 if k == 2 else 6.8, elinewidth=1.47, capsize=3.2,
                    lw=2.05 if k == 2 else 1.55, mfc=color if k == 2 else "white",
                    mec="white" if k == 2 else color, mew=1.02 if k == 2 else 1.3, zorder=k + 2,
                )
            ax.set_title(rms.labs[i], loc="left", pad=10, fontsize=14.05, color="#15293C")
            ax.set_title(
                f"{int(g.n.iloc[0]):,} per group", loc="right", fontsize=11.7, color="#677386", pad=10
            )
            ax.set_xlim(g.M.min() - 0.205, g.M.max() + 0.205)
            ax.set_ylim(low, high)
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.yaxis.set_minor_locator(MultipleLocator(0.025))
            ax.xaxis.set_major_locator(MultipleLocator(0.5))
            ax.xaxis.set_minor_locator(MultipleLocator(0.1))
            ax.tick_params(labelsize=11.2)
        f.suptitle(
            "Luminosity at the same redshift", x=0.525, y=0.99, fontsize=18.2,
            fontweight="semibold", color="#192D47"
        )
        handles = [
            Line2D([], [], ls=ls, color=c, marker=m, mfc=c if k == 2 else "white",
                   ms=7.3, lw=1.8, label=title)
            for k, (_, title, c, m, ls) in enumerate(curves)
        ]
        f.legend(
            handles=handles, ncol=3, frameon=False, bbox_to_anchor=(0.524, 0.951),
            loc="upper center", handlelength=2.9, fontsize=13, columnspacing=3.7
        )
        f.text(0.522, 0.058, r"Intrinsic $M_{2500}$  (mag)    ·    brighter to fainter", fontsize=14.2, ha="center")
        f.text(
            0.015, 0.47, r"Wavelength slope $\eta$    ·    flatter toward the top",
            rotation=90, fontsize=14, ha="center", va="center"
        )
        n = int(use[(use.bin == -1) & (use.series == "mix")].n.sum())
        f.text(
            0.525, 0.012,
            rf"{n:,} quasars split into equal thirds within $\Delta z = {width:g}$ and the same usable filters. "
            "Error bars resample spectroscopic plates.",
            fontsize=11.8, ha="center", color="#505C70"
        )
        return f


def wavelength(q, draws):
    """Use one shared normalization algorithm for every displayed series."""
    cells, summary = None, None
    for series in ["mix", "old", "physical"]:
        table = q.assign(k_current=q.obs / q[series])
        measured, values = rms.analyze(table, draws=draws)
        if cells is None:
            cells = measured.drop(columns=["y", "lo", "hi"])
            summary = values[["bin", "n", "points", "plates", "bracket", "observed", "observed_se", "lc"]].copy()
        if not measured[["bin", "rf", "n"]].equals(cells[["bin", "rf", "n"]]):
            raise ValueError("Wavelength cell memberships differ between corrections")
        for key in ["y", "lo", "hi"]:
            cells[series + "_" + key] = measured[key]
        summary[series] = values.eta
        summary[series + "_se"] = values.eta_se
    return cells, summary


def save(fig, stem):
    try:
        for ext in (".png", ".pdf"):
            fig.savefig(str(stem) + ext, dpi=170, bbox_inches="tight")
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive", type=Path, help="QVC stability directory containing inputs and tables")
    src.add_argument("--input", type=Path, help="Selected band CSV with " + ", ".join(FIELDS))
    parser.add_argument("--output", type=Path, default=Path("plots/continuum_rms"))
    parser.add_argument("--width", type=float, default=0.02)
    parser.add_argument("--draws", type=int, default=1750, help="Luminosity bootstrap draws")
    parser.add_argument("--wave-draws", type=int, default=660, help="Wavelength bootstrap draws")
    parser.add_argument("--luminosity-only", action="store_true", help="Skip the 2500 Å shape reconstructions")
    args = parser.parse_args(argv)
    if args.archive:
        table, plates = load_archive(args.archive)
    else:
        table, plates = pd.read_csv(args.input), None
    q, pooled = correct(table)
    grouped = thirds(slopes(q), args.width)
    results = compare(grouped, plates, args.draws)
    base = args.output
    if base.suffix.lower() in {".png", ".pdf"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    results["transfer"] = pooled
    results.to_csv(str(base) + "_luminosity.csv", index=False)
    save(plot_luminosity(results, args.width), str(base) + "_luminosity")
    print(f"Usable quasars {q.oid.nunique():,}, bands {len(q):,}, matched {len(grouped):,}")
    print(f"Shared exponent for the line correction {pooled:.7f}")
    print(results[(results.group == "faint-bright") & (results.series == "mix")].to_string(index=False))
    if args.luminosity_only:
        return
    cells, summary = wavelength(q, args.wave_draws)
    summary["transfer"] = pooled
    summary.to_csv(str(base) + "_slopes.csv", index=False)
    cells.to_csv(str(base) + "_wavelength.csv", index=False)
    for series, component in [("mix", "mix"), ("physical", "stationary")]:
        data = cells.rename(columns={series + "_" + k: k for k in ["y", "lo", "hi"]})
        h = summary.assign(eta=summary[series])
        save(rms.plot(data, h, component=component), str(base) + "_" + component)


if __name__ == "__main__":
    main()
