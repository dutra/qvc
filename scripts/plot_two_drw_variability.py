"""QVC paper diagnostics from a matched-night band table. No fit products are recomputed."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import plot_continuum_timescales as timescales
    from . import variability_colors as colors
else:
    import plot_continuum_timescales as timescales
    import variability_colors as colors

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

rms = timescales.rms
# Both boundary redshifts belong to the interior. Never bin on rounded labels.
edges = np.linspace(0.44, 3.16, 8)
amber, red, blue, ink = "#a5640a", "#c22040", "#17579a", "#172d42"


def redshift_bins(z):
    z = np.asarray(z)
    inner = np.searchsorted(edges[1:-1], z, side="right") + 1
    return np.where(z < edges[0], 0, np.where(z > edges[-1], 8, inner))


def label(i):
    if i == 0:
        return r"$z<0.44$"
    if i == 8:
        return r"$z>3.16$"
    right = r"\leq " if i == 7 else "<"
    return rf"${edges[i - 1]:.2f}\leq z{right}{edges[i]:.2f}$"


def prepare(table):
    """Keep the same usable bands in all three estimates."""
    required = {"oid", "plate", "z", "band", "obs", "eta", "c", "g", "U", "V", "W", "B", "Z", "fac"}
    if missing := required.difference(table.columns):
        raise ValueError(f"Missing two-DRW band columns: {', '.join(sorted(missing))}")
    if table.duplicated(timescales.KEYS).any():
        raise ValueError("Duplicate object and band")
    t = table.dropna(subset=["obs"])
    if "stable" in t:
        if not pd.api.types.is_bool_dtype(t.stable) or t.groupby("oid").stable.nunique().max() > 1:
            raise ValueError("Expected one Boolean stability flag per quasar")
        t = t.loc[t.stable]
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
    # Model the *total* band RMS, including the cross term between the
    # continuum and delayed emission. The common sigma cancels in colors.
    cont = q.c * np.exp(q.eta * x)
    variance = cont**2 * q.U + 2 * cont * q.g * q.V + q.g**2 * q.W
    if (variance <= 0).any():
        raise ValueError("Nonpositive predicted band variance")
    if "sig" in q and (q.groupby("oid").sig.nunique() > 1).any():
        raise ValueError("Expected one driver amplitude per quasar")
    return u.assign(
        total=q.obs,
        predicted_rms=(
            q.rms_pred if "rms_pred" in q else q.get("sig", np.nan) * q.Z * q.fac * np.sqrt(variance)
        ),
        model=q.Z * q.fac * np.sqrt(variance),
        obs=amplitude * q.B,
        prediction=np.exp(q.eta * x) * q.B,
        bin=redshift_bins(q.z),
    )


@dataclass
class Spectra:
    cells: pd.DataFrame
    slopes: pd.DataFrame
    points: pd.DataFrame


def summarize(u, draws, seed):
    cells, stats, points = [], [], []
    for i, v in u.groupby("bin", sort=True):
        if v.plate.nunique() < 2:
            print(f"Skipping {label(i)} with fewer than two plates", file=sys.stderr)
            continue
        c, summary, norm, _, _ = rms.measure_spectra(
            v, v[["obs", "prediction", "total"]].to_numpy(), draws, seed + int(i)
        )
        med_z = v.drop_duplicates("oid").z.median()
        stats.append(dict(summary, bin=i, median_z=med_z, min_wave=v.rf.min(), max_wave=v.rf.max()))
        cells.append(pd.DataFrame(c).assign(bin=i))
        points.append(v.assign(corrected_2500=norm[:, 0], model_2500=norm[:, 1], total_2500=norm[:, 2]))
    if not cells:
        # The pooled spectrum may still be estimable if each bin has one plate.
        return Spectra(pd.DataFrame(), pd.DataFrame(columns=["bin", "extrapolated"]), u.iloc[:0])
    return Spectra(
        pd.concat(cells, ignore_index=True),
        pd.DataFrame(stats),
        pd.concat(points, ignore_index=True),
    )


def analyze(table, draws=2400, seed=722477):
    # Derive the response correction once for the whole sample. Redshift is
    # only used to display subsets, never to recalibrate their responses.
    u = prepare(table)
    return summarize(u, draws, seed), summarize(u.assign(bin=0), draws, seed)


def ticks(ax, a, b, steps):
    ticks = []
    for p in steps:
        if a < p < b and (not ticks or np.log(p / ticks[-1]) > 0.183 * np.log(b / a)):
            ticks.append(p)
    rms.ticks(ax, ticks)


def _panel(ax, values, stats, f, title, filters):
    """Place all measured points, the fitted curves and the passband strip."""
    xmin = min(rms.PIVOT, values.rf.min())
    xmax = max(rms.PIVOT, values.rf.max())
    # The band centers vary from quasar to quasar. Filter shapes use one
    # representative redshift, with peak throughput normalized separately.
    bands = {}
    for band, (wave, transmission) in filters.items():
        rest = wave / (1 + stats.median_z)
        xmin, xmax = min(xmin, rest.min()), max(xmax, rest.max())
        bands[band] = (rest, transmission)
    xmin *= 0.96
    xmax *= 1.046
    ymin = min(f.total_lo.min(), f.obs_lo.min(), f.lo.min(), 1)
    ymax = max(f.total_hi.max(), f.obs_hi.max(), f.hi.max(), 1)
    span = max(0.18, np.log(ymax / ymin))
    ymin *= np.exp(-0.13 * span)
    ymax *= np.exp(0.45 * span)
    ax.set(xscale="log", yscale="log", xlim=(xmin, xmax), ylim=(ymin, ymax))
    if stats.extrapolated:
        ax.axvspan(
            *sorted([rms.PIVOT, np.clip(rms.PIVOT, stats.min_wave, stats.max_wave)]),
            fc="#607d92",
            alpha=0.12,
            zorder=-1,
        )
    ax.axvline(rms.PIVOT, color="#8b98a4", lw=1.1, ls=":", zorder=0)
    ax.axhline(1, color="#8b98a4", lw=1.1, ls=":", zorder=0)
    ln_x = np.log(f.rf.to_numpy())
    gaps = np.diff(ln_x)
    spacing = np.minimum(
        0.034 * np.log(xmax / xmin),
        0.295 * np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf]),
    )
    xx = np.geomspace(min(rms.PIVOT, f.rf.min()), max(rms.PIVOT, f.rf.max()), 250)
    series = [
        ("total_", "total_2500", amber, "D", 7.65, 1),
        ("obs_", "corrected_2500", red, "o", 8.9, 0),
        ("", "model_2500", blue, "s", 8.15, -1),
    ]
    for prefix, field, color, mark, ms, offset in series:
        ax.scatter(
            values.rf,
            values[field],
            marker=mark,
            s=9,
            color=color,
            lw=0,
            alpha=np.clip(2.7 / np.sqrt(len(values)), 0.032, 0.112),
            rasterized=True,
            zorder=1,
        )
        # Only x positions in the printed figure are separated. Use the same
        # exact wavelengths in the cell tables and all fits.
        xp = np.exp(ln_x + offset * spacing)
        lo, hi = f[prefix + "lo"], f[prefix + "hi"]
        colors.open_medians(ax, xp, f[prefix + "y"], lo, hi, color, mark, ms)
    for key, sub, color, ls, y in [
        ("observed", "spec", red, "-", 0.933),
        ("eta", "LC", blue, "--", 0.837),
    ]:
        colors.stroke(ax, xx, (xx / rms.PIVOT) ** stats[key], color, ls, 2.5)
        ax.text(
            0.965,
            y,
            rf"$\eta_{{\rm {sub}}}={stats[key]:.3f}\,\pm\,{stats[key + '_se']:.3f}$",
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=color,
            fontsize=12.4,
            bbox={"fc": "white", "ec": "none", "pad": 0.25, "alpha": 0.93},
        )
    for txt, y, size in [
        (title, 0.933, 12.5),
        (rf"$N={int(stats.n)}\ \ \tilde z={stats.median_z:.2f}$", 0.837, 10.8),
    ]:
        ax.text(
            0.036,
            y,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="center",
            color=ink,
            size=size,
            bbox={"fc": "white", "ec": "none", "pad": 0.25, "alpha": 0.91},
        )
    ticks(
        ax.yaxis,
        ymin,
        ymax,
        [
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
            1.8,
            2,
            2.2,
            2.5,
            3,
            4,
        ],
    )
    ax.tick_params(which="both", labelbottom=False, direction="in", top=True, right=True)
    ax.tick_params(labelsize=11.0)
    # The rug shows the centers of actual measurements, not passband widths.
    strip = ax.inset_axes([0, -0.229, 1, 0.229], sharex=ax)
    strip.set_ylim(-0.16, 1.49)
    strip.set_yticks([])
    strip.spines["top"].set_visible(False)
    strip.tick_params(which="both", direction="in", top=True, right=True, labelsize=10.4)
    strip.axvline(rms.PIVOT, lw=1.0, color="#778793", ls=":")
    for b, c in zip(rms.BANDS, ["#7846a3", "#12745a", "#c44131", "#925317"], strict=True):
        rest, t = bands[b]
        strip.fill_between(rest, 0, t, fc=c, alpha=0.23, lw=0)
        strip.plot(rest, t, lw=1.65, color=c)
        strip.text(
            rms.BANDS[b] / (1 + stats.median_z),
            1.19,
            b,
            color=c,
            size=11.5,
            fontstyle="italic",
            weight="bold",
            ha="center",
            va="center",
        )
        x = values.rf[values.band == b]
        strip.plot(
            x,
            np.full(len(x), -0.074),
            "|",
            ls="none",
            ms=3.5,
            alpha=0.38,
            mew=1.05,
            c=c,
            rasterized=True,
        )
    ticks(
        ax.xaxis,
        xmin,
        xmax,
        [
            600,
            700,
            800,
            900,
            1000,
            1100,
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
            7000,
            7500,
            8000,
        ],
    )
    xt = [v for v in ax.get_xticks() if abs(np.log(v / rms.PIVOT)) > 0.135 * np.log(xmax / xmin)]
    rms.ticks(ax.xaxis, sorted(xt + [rms.PIVOT]))


def plot(result, filters, *, pooled=False):
    with plt.style.context(
        [
            "default",
            str(rms.STYLE),
            {"pdf.fonttype": 42, "mathtext.fontset": "dejavusans"},
        ]
    ):
        if pooled:
            fig, ax = plt.subplots(figsize=(10.75, 7.65))
            fig.subplots_adjust(left=0.105, right=0.975, bottom=0.289, top=0.895)
            axes = [ax]
        else:
            fig, grid = plt.subplots(3, 3, figsize=(15.6, 13.65))
            fig.subplots_adjust(
                left=0.065,
                right=0.989,
                bottom=0.130,
                top=0.951,
                hspace=0.423,
                wspace=0.146,
            )
            axes = grid.flat
        stats = result.slopes.set_index("bin")
        for i, ax in enumerate(axes):
            if i not in stats.index:
                ax.set_axis_off()
                ax.text(
                    0.5,
                    0.5,
                    label(i) + "\nInsufficient coverage",
                    transform=ax.transAxes,
                    ha="center",
                )
                continue
            _panel(
                ax,
                result.points[result.points.bin == i],
                stats.loc[i],
                result.cells[result.cells.bin == i],
                "All redshifts" if pooled else label(i),
                filters,
            )
        handles = [
            Line2D(
                [],
                [],
                color=c,
                marker=m,
                ms=8,
                mfc="white",
                mec=c,
                mew=1.75,
                lw=2.4,
                ls=ls,
                label=lab,
            )
            for c, m, ls, lab in [
                (amber, "D", "none", "Observed variability"),
                (red, "o", "-", "Spectrally corrected variability"),
                (blue, "s", "--", "Light-curve model"),
            ]
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.996),
            ncol=3,
            fontsize=12.2 if pooled else 15,
            frameon=False,
            handlelength=3.0,
        )
        fig.supxlabel(
            "Rest-frame wavelength (Å)",
            y=0.062 if pooled else 0.036,
            fontsize=15.5 if pooled else 18,
        )
        fig.supylabel(
            "Fractional rms normalized at 2500 Å",
            x=0.01,
            fontsize=15.5 if pooled else 18,
        )
        text = "SDSS transmission at the median redshift, scaled to each peak. Ticks mark measured band centers."
        fig.text(
            0.52,
            0.029 if pooled else 0.021,
            text,
            ha="center",
            color="#536d82",
            size=10.8,
        )
        if stats.extrapolated.any():
            fig.text(
                0.52,
                0.005,
                "Grey shading marks extrapolation to 2500 Å. Slopes use the measured bands only.",
                ha="center",
                color="#536d82",
                size=10.8,
            )
        return fig


def save(fig, stem):
    try:
        for ext, dpi in [("png", 200), ("pdf", 210)]:
            fig.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    finally:
        plt.close(fig)


def write_diagnostics(table, output):
    grid, pooled = analyze(table)
    filters = colors.filter_curves()
    print(
        f"Variability diagnostics use {pooled.points.oid.nunique():,} eligible AGNs "
        f"and {len(pooled.points):,} band measurements"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    for name, result in [("", grid), ("_all", pooled)]:
        stem = str(output) + name
        if result.cells.empty:
            continue
        result.cells.to_csv(stem + "_cells.csv", index=False)
        result.slopes.to_csv(stem + "_slopes.csv", index=False)
        result.points.to_csv(stem + "_individual.csv", index=False)
        save(plot(result, filters, pooled=bool(name)), stem)
    with plt.style.context(
        [
            "default",
            str(rms.STYLE),
            {"pdf.fonttype": 42, "mathtext.fontset": "dejavusans"},
        ]
    ):
        for suffix, fig in colors.figures(pooled, filters, output):
            save(fig, str(output) + suffix)
    print(f"Wrote matched variability diagnostics to {output.parent}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Matched two-DRW band table, or - for stdin",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output path stem")
    args = parser.parse_args(argv)
    source = sys.stdin if str(args.input) == "-" else args.input
    write_diagnostics(pd.read_csv(source, dtype={"oid": str}), args.output)


if __name__ == "__main__":
    main()
