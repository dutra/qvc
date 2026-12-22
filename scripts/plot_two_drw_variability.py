"""Plot observed, spectrally corrected and two-DRW variability in nine redshift bins."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import plot_continuum_timescales as timescales
else:
    import plot_continuum_timescales as timescales

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

rms = timescales.rms
edges = [0, 0.44, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, np.inf]


def prepare(table):
    """Keep the same usable bands in all three estimates."""
    if table.duplicated(timescales.KEYS).any():
        raise ValueError("Duplicate object and band")
    t = table.dropna(subset=["obs"])
    q = t[t.groupby("oid").oid.transform("size") >= 2].reset_index(drop=True)
    cols = ["U", "V", "W", "B", "c", "g", "fac", "Z", "plate"]
    if (
        not np.isfinite(q[cols]).all().all()
        or (q[["U", "W", "B", "c", "fac", "Z"]] <= 0).any().any()
        or (q.g < 0).any()
    ):
        raise ValueError("Invalid cadence, plate or spectral response")
    if (q.V**2 > q.U * q.W + 1e-10).any():
        raise ValueError("Invalid continuum and echo covariance")
    folds = q.plate % 5
    if (q.plate % 1 != 0).any() or folds.nunique() < 2:
        raise ValueError("Need integer plates in at least two folds")
    u = rms.prepare(q.assign(k_current=q.c + q.g))
    x = np.log(u.rf / rms.PIVOT)
    _, amplitude = timescales.correct(x, x - x.groupby(q.oid).transform("mean"), folds, q, q)
    return u.assign(
        total=q.obs,
        obs=amplitude * q.B,
        prediction=np.exp(q.eta * x) * q.B,
        bin=pd.cut(q.z, edges, labels=False),
    )


def analyze(table, draws=2400, seed=722477):
    u = prepare(table)
    cells = []
    stats = []
    for i in range(len(edges) - 1):
        v = u[u.bin == i]
        if v.empty:
            continue
        # Reuse the same plate draws and wavelength cells in both comparisons.
        try:
            pts, s = rms.analyze_bin(v, draws, seed + i, comparison="prediction")
        except ValueError as exc:
            if not str(exc).startswith(
                (
                    "Wavelength coverage",
                    "Need at least two plates",
                    "Insufficient wavelength coverage",
                )
            ):
                raise
            print(f"Skipping redshift bin {i + 1}: {exc}", file=sys.stderr)
            continue
        p, h = rms.analyze_bin(v.assign(obs=v.total), draws, seed + i, comparison="prediction")
        f = pd.DataFrame(pts)
        other = pd.DataFrame(p)
        for name in ["y", "lo", "hi"]:
            f["total_" + name] = other["obs_" + name]
        s["total"] = h["observed"]
        s["total_se"] = h["observed_se"]
        cells.append(f.assign(bin=i))
        stats.append(dict(bin=i, **s))
    if not cells:
        raise ValueError("No redshift bin has enough wavelength and plate coverage")
    return pd.concat(cells, ignore_index=True), pd.DataFrame(stats)


amber = "#a5640a"
red = "#c22040"
blue = "#17579a"
ink = "#172d42"


def ticks(ax, a, b, steps):
    ticks = []
    for p in steps:
        if a < p < b and (not ticks or np.log(p / ticks[-1]) > 0.183 * np.log(b / a)):
            ticks.append(p)
    rms.ticks(ax, ticks)


def label(i):
    def fmt(x):
        return f"{x:.2f}" if x == 0.44 else f"{x:.1f}"

    if i == 0:
        return r"$z\leq 0.44$"
    if i == 8:
        return "$z>2.0$"
    return "$" + fmt(edges[i]) + r"< z \leq " + fmt(edges[i + 1]) + "$"


def plot(cells, stats):
    with plt.style.context(
        ["default", str(rms.STYLE), {"pdf.fonttype": 42, "mathtext.fontset": "dejavusans"}]
    ):
        return _render(cells, stats)


def _render(cells, stats):
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.65))
    fig.subplots_adjust(left=0.075, right=0.988, top=0.938, bottom=0.082, hspace=0.13, wspace=0.15)

    stats_by_bin = stats.set_index("bin")
    for i, ax in enumerate(axes.flat):
        f = cells[cells.bin == i]
        if f.empty:
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                label(i) + "\nInsufficient coverage",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=ink,
                size=12,
            )
            continue
        s = stats_by_bin.loc[i]
        w = np.geomspace(min(2500, f.rf.min()), max(2500, f.rf.max()), 250)
        xmin, xmax = w[0] * 0.955, w[-1] * 1.048
        ymin = min(f.total_lo.min(), f.obs_lo.min(), f.lo.min(), 1)
        ymax = max(f.total_hi.max(), f.obs_hi.max(), f.hi.max(), 1)
        span = np.log(ymax / ymin)
        ymin *= np.exp(-0.13 * span)
        ymax *= np.exp(0.45 * span)
        ax.set(xscale="log", yscale="log", xlim=(xmin, xmax), ylim=(ymin, ymax))
        ax.axvline(2500, ls=":", color="#8b98a4", lw=1.15, zorder=0)
        ax.axhline(1, ls=":", color="#8b98a4", lw=1.15, zorder=0)
        for j, (prefix, k, c, marker, ls, sub) in enumerate(
            [
                ("", "eta", blue, "s", "--", "LC"),
                ("obs_", "observed", red, "o", "-", "spec"),
                ("total_", "total", amber, "D", None, None),
            ]
        ):
            slope = s[k]
            err = s[k + "_se"]
            if ls is not None:
                ax.plot(w, (w / 2500) ** slope, ls=ls, c=c, lw=1.85, zorder=1)
            # Small horizontal display offset to separate the paired symbols.
            xp = f.rf.values * np.exp((j - 1) * 0.011 * np.log(xmax / xmin))
            y, lo, hi = [f[prefix + var].values for var in ["y", "lo", "hi"]]
            ax.vlines(xp, lo, hi, color=c, lw=1.35, zorder=3 + j)
            ax.plot(
                np.tile(xp, 2),
                np.r_[lo, hi],
                ls="none",
                marker="_",
                ms=6,
                mew=1.25,
                color=c,
                zorder=3 + j,
            )
            ax.plot(
                xp,
                y,
                marker=marker,
                color=c,
                ls="none",
                ms=6.6,
                mec=c if not j else "white",
                mew=1.35 if not j else 0.65,
                mfc="white" if not j else c,
                zorder=4 + j,
            )
            if sub is None:
                continue
            ax.text(
                0.96,
                0.837 + j * 0.096,
                rf"$\eta_{{\rm {sub}}}={slope:.3f}\,\pm\,{err:.3f}$",
                transform=ax.transAxes,
                ha="right",
                va="center",
                color=c,
                size=12.9,
            )
        ticks(
            ax.xaxis,
            xmin,
            xmax,
            [
                800,
                900,
                1000,
                1200,
                1400,
                1600,
                1800,
                2000,
                2200,
                2500,
                2800,
                3000,
                3300,
                3600,
                4000,
                4500,
                5000,
                5500,
                6000,
                6500,
            ],
        )
        ticks(
            ax.yaxis,
            ymin,
            ymax,
            [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2, 2.2, 2.5, 3],
        )
        ax.tick_params(labelsize=11.6)
        ax.text(0.04, 0.933, label(i), transform=ax.transAxes, va="center", color=ink, size=14)
        ax.text(
            0.04,
            0.837,
            rf"$N={int(s['n'])}$",
            transform=ax.transAxes,
            va="center",
            color=ink,
            size=13,
        )

    fig.legend(
        handles=[
            Line2D(
                [], [], color=amber, marker="D", ls="none", ms=6, lw=2, label="Observed variability"
            ),
            Line2D(
                [],
                [],
                color=red,
                marker="o",
                mec="white",
                ms=8,
                lw=2,
                label="Spectrally corrected variability",
            ),
            Line2D(
                [],
                [],
                color=blue,
                ls="--",
                marker="s",
                mfc="white",
                mew=1.5,
                ms=7,
                lw=2,
                label="Light-curve model",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        frameon=False,
        ncol=3,
        fontsize=15,
        handlelength=3.1,
    )
    fig.supxlabel(r"Rest-frame wavelength (Å)", y=0.018, fontsize=18)
    fig.supylabel("Fractional rms normalized at 2500 Å", x=0.01, fontsize=18)

    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Two-DRW band table (CSV, or - for stdin)"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output path stem")
    args = parser.parse_args(argv)
    source = sys.stdin if args.input == Path("-") else args.input
    cells, stats = analyze(pd.read_csv(source))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    stem = str(args.output)
    cells.to_csv(stem + "_cells.csv", index=False)
    stats.to_csv(stem + "_slopes.csv", index=False)
    fig = plot(cells, stats)
    try:
        for ext, dpi in [("png", 200), ("pdf", 300)]:
            fig.savefig(stem + "." + ext, dpi=dpi)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
