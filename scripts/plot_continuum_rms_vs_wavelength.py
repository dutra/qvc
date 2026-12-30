"""Plot observed and continuum fractional RMS relative to 2500 Å by redshift.

See docs/notes/continuum_rms.md for the input contract and normalization.
The LC slope is a comparison only. Both measured series use the same rows,
wavelength cells and plate resamples, with independent amplitude estimates.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

STYLE = Path(__file__).resolve().parents[1] / "src" / "style.mplstyle"
PIVOT = 2500.0
BANDS = {"u": 3543.0, "g": 4770.0, "r": 6231.0, "i": 7625.0}
EDGES = [0.0, 0.44, 0.8, 1.2, 1.6, 2.0, np.inf]
FIELDS = ["oid", "plate", "z", "band", "obs", "k_current", "eta"]


def load_tables(directory):
    """Recover the exact per-band mask and matched LC estimates by identifier."""
    objects = pd.read_csv(directory / "zeta623_obj.csv", usecols=["oid", "z", "plate", "eta", *BANDS])
    bands = pd.read_csv(directory / "power606_source.csv", usecols=FIELDS[:-1])
    mask = objects.melt(id_vars=["oid", "z", "plate", "eta"], var_name="band", value_name="keep")
    if mask.keep.dtype != bool or not objects.oid.is_unique:
        raise ValueError("Expected unique quasars and boolean ugri membership flags")
    rows = mask.loc[mask.keep].merge(
        bands, on=["oid", "band"], how="left", validate="1:1", suffixes=("", "_band")
    )
    if not rows.plate.equals(rows.plate_band) or not np.allclose(rows.z, rows.z_band, atol=1e-9, rtol=0):
        raise ValueError("Missing band or mismatched plate/redshift in source tables")
    return rows[FIELDS]


def prepare(table):
    """Validate an already selected sample. Never change membership by curve."""
    q = table[FIELDS].copy()
    if q.empty or q.isna().any().any() or not q.band.isin(BANDS).all():
        raise ValueError("Expected complete, selected ugri measurements")
    if q.duplicated(["oid", "band"]).any():
        raise ValueError("Duplicate quasar and band")
    values = q[["z", "obs", "k_current", "eta"]]
    if not np.isfinite(values).all().all() or (values.drop(columns="eta") <= 0).any().any():
        raise ValueError("Require positive z, obs and k_current, and finite eta")
    counts = q.groupby("oid")[["plate", "z", "eta", "band"]].nunique()
    if (counts.band < 2).any() or (counts[["plate", "z", "eta"]] != 1).any().any():
        raise ValueError("Each quasar needs two or more bands and one plate, z and eta")
    q["rf"] = q.band.map(BANDS).astype(float) / (1 + q.z)
    q["bin"] = pd.cut(q.z, EDGES, labels=False)
    return q


def cell_indices(x):
    """Use 0.036 dex cells, merging sparse cells with their nearest neighbor."""
    cell = np.floor(x / (np.log(10.0) * 0.036) + 0.5)
    groups = [np.flatnonzero(cell == c) for c in np.unique(cell)]
    while len(groups) > 4 and min(map(len, groups)) < 15:
        i = int(np.argmin(list(map(len, groups))))
        neighbors = [j for j in [i - 1, i + 1] if 0 <= j < len(groups)]
        j = min(
            neighbors,
            key=lambda k: abs(np.median(x[groups[k]]) - np.median(x[groups[i]])),
        )
        start = min(i, j)
        groups[start : start + 2] = [np.r_[groups[start], groups[start + 1]]]
    return groups


def repeated_median(values, counts):
    """Median of repeated observations for each bootstrap, including even N."""
    values = np.broadcast_to(values, counts.shape)
    order = np.argsort(values, axis=1)
    cumulative = np.cumsum(np.take_along_axis(counts, order, axis=1), axis=1)
    n = cumulative[:, -1]
    row = np.arange(len(n))

    def middle(rank):
        idx = (cumulative > rank[:, None]).argmax(axis=1)
        return values[row, order[row, idx]]

    return np.where(n > 0, (middle((n - 1) // 2) + middle(n // 2)) / 2, np.nan)


def analyze_bin(q, draws, seed, *, comparison=None, return_reference=False):
    """Fit two spectra with independent per-quasar log amplitudes.

    By default the second series is obs / k_current. Set comparison to a
    column of matched amplitudes to compare two supplied spectra instead.
    If requested, also return resampled median pairs and the matching
    power law at the resampled log wavelength medians. Both arrays start
    with the observed values and use a common plate order.
    """
    x = np.log(q.rf.to_numpy() / PIVOT)
    if not (x.min() < 0 < x.max()):
        raise ValueError("Wavelength coverage must straddle 2500 Å across the bin")
    obs = q.obs.to_numpy()
    second = obs / q.k_current.to_numpy() if comparison is None else q[comparison].to_numpy()
    cells, summary, _, pairs, reference = measure_spectra(
        q,
        np.column_stack([obs, second]),
        draws,
        seed,
        return_reference=return_reference,
    )
    if summary["normalization"] != "spline":
        raise ValueError("Insufficient wavelength coverage for the two bends in a plate resample")
    if return_reference:
        return cells, summary, pairs, reference
    return cells, summary


def measure_spectra(q, paired, draws, seed, *, return_reference=False):
    """Fit matched corrected, model, and optional total spectra with identical plate draws.

    Compute all slopes from individual measurements. Interpolate the log RMS at the
    pivot with two hinges when supported, otherwise use the fitted power law and
    flag any extrapolation. Return individual normalized points as well as cells.
    """
    x = np.log(q.rf.to_numpy() / PIVOT)
    bracket = x.min() < 0 < x.max()
    if paired.shape not in ((len(q), 2), (len(q), 3)):
        raise ValueError("Expected two or three matched spectra")
    ids, first, idx, n = np.unique(q.oid, return_index=True, return_inverse=True, return_counts=True)
    plates, plate = np.unique(q.plate, return_inverse=True)
    p = len(plates)
    if p < 2 or draws < 2:
        raise ValueError("Need at least two plates and two bootstrap draws")
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(p, dtype=int), rng.multinomial(p, np.full(p, 1.0 / p), size=draws)])

    def mean_by_object(a):
        return np.column_stack([np.bincount(idx, weights=col) / n for col in a.T])

    def resample(a):
        total = np.zeros((p, *a.shape[1:]))
        np.add.at(total, plate, a)
        return (weights @ total.reshape(p, -1)).reshape((len(weights), *a.shape[1:]))

    # A continuous piecewise-linear color in log wavelength. Both hinges
    # have zero value at x=0 so the per-object intercept is log RMS(2500).
    knots = np.log(np.array([BANDS["g"], BANDS["r"]]) / (1 + np.median(q.z.to_numpy()[first])) / PIVOT)
    design = np.column_stack([x] + [np.maximum(x - k, 0) - max(-k, 0) for k in knots])
    if not np.isfinite(paired).all() or np.any(paired <= 0):
        raise ValueError("Both spectra require positive finite amplitudes")
    y = np.log(paired)
    mu = mean_by_object(design)
    dx = design - mu[idx]
    dy = y - mean_by_object(y)[idx]
    gram = resample(dx[:, :, None] * dx[:, None, :])
    rhs = resample(dx[:, :, None] * dy[:, None, :])
    spline = bracket and (np.linalg.matrix_rank(gram) == 3).all()
    if not spline:
        gram, rhs, mu = gram[:, :1, :1], rhs[:, :1], mu[:, :1]
        if np.any(gram[:, 0, 0] <= 0):
            raise ValueError("Insufficient wavelength coverage for a power-law slope")
    coefficients = np.linalg.solve(gram, rhs)

    # The displayed single power law is independent of the bend coefficients.
    observed, continuum, *total = (rhs[:, 0, :] / gram[:, 0, 0, None]).T

    # Avoid a draws x catalogue array for the full-redshift figure.
    def chunks(size):
        chunk = max(1, 1_000_000 // size)
        for start in range(0, len(weights), chunk):
            yield slice(start, start + chunk)

    lc = np.concatenate(
        [repeated_median(q.eta.to_numpy()[first], weights[t][:, plate[first]]) for t in chunks(len(ids))]
    )
    coverage = q.groupby("oid").rf.agg(["min", "max"])
    summary = {
        "normalization": "spline" if spline else "power_law",
        "extrapolated": not bracket,
        "n": len(ids),
        "points": len(x),
        "plates": p,
        "bracket": int(((coverage["min"] <= PIVOT) & (coverage["max"] >= PIVOT)).sum()),
    }
    for key, est in [
        ("observed", observed),
        ("eta", continuum),
        ("lc", lc),
        ("delta", continuum - observed),
    ]:
        summary[key] = est[0]
        summary[key + "_se"] = est[1:].std(ddof=1)

    if total:
        summary["total"] = total[0][0]
        summary["total_se"] = total[0][1:].std(ddof=1)

    normalized = np.exp(dy + mu[idx] @ coefficients[0])
    cells = []
    paired_medians, reference = [], []
    for i in cell_indices(x):
        cell = {
            "rf": PIVOT * np.exp(np.median(x[i])),
            "n": len(i),
            "objects": len(np.unique(idx[i])),
            "p": len(np.unique(plate[i])),
        }
        for b in BANDS:
            cell["n" + b] = int(np.sum(q.band.to_numpy()[i] == b))
        pair = []
        for j, prefix in enumerate(["obs_", "", "total_"][: paired.shape[1]]):
            # Normalize the observations afresh in every plate resample.
            medians = np.concatenate(
                [
                    repeated_median(
                        np.exp(dy[i, j] + coefficients[t, :, j] @ mu[idx[i]].T),
                        weights[t][:, plate[i]],
                    )
                    for t in chunks(len(i))
                ]
            )
            if return_reference:
                pair.append(medians)
            cell[prefix + "y"] = medians[0]
            cell[prefix + "lo"], cell[prefix + "hi"] = np.nanpercentile(medians[1:], [16, 84])
        if return_reference:
            paired_medians.append(pair)
            center = repeated_median(x[i], weights[:, plate[i]])
            reference.append(np.exp(lc * center))
        cells.append(cell)
    pairs = np.asarray(paired_medians).transpose(2, 0, 1) if return_reference else None
    return (
        cells,
        summary,
        normalized,
        pairs,
        np.column_stack(reference) if return_reference else None,
    )


def analyze(table, draws=900, seed=722477):
    q = prepare(table)
    cells, summaries = [], []
    for j, block in q.groupby("bin"):
        rows, summary = analyze_bin(block, draws, seed + j)
        cells.extend(dict(bin=j, **row) for row in rows)
        summaries.append(dict(bin=j, **summary))
    return pd.DataFrame(cells), pd.DataFrame(summaries)


def light_curve_ratio(wavelength_ratio, eta):
    """Intrinsic continuum RMS of the fixed 45/55 two-response model."""
    x = np.asarray(wavelength_ratio)
    return x**eta * np.sqrt(0.45 * x ** (-0.825) + 0.55 * x**0.675)


labs = [
    "$z\\leq0.44$",
    "$0.44 < z\\leq0.8$",
    "$0.8 < z\\leq1.2$",
    "$1.2 < z\\leq1.6$",
    "$1.6 < z\\leq2.0$",
    "$z>2.0$",
]


def ticks(axis, x):
    axis.set_major_locator(FixedLocator(x))
    axis.set_minor_locator(
        FixedLocator(np.concatenate([np.geomspace(i, j, 5)[1:-1] for i, j in pairwise(x)]))
    )
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(lambda v, i: f"{v:g}"))


amber = "#A9630E"
red, navy, teal = "#AC3157", "#28416B", "#00776C"


def plot(cells, summary, *, component="classic"):
    """Return the six-panel figure. The caller owns and closes the figure."""
    if component not in {"classic", "mix", "stationary"}:
        raise ValueError("Unknown RMS component")
    s = cells
    h = summary.set_index("bin")
    with plt.style.context(["default", str(STYLE)]):
        return _render(s, h, component)


def _render(s, h, component):
    classic = component == "classic"
    mix = component == "mix"
    comparison_color = "#677386"
    corrected_label = "Host and lines corrected"
    if not classic:
        corrected_label = "Corrected to the 2500 Å mix" if mix else "Stationary continuum RMS"
    f, axs = plt.subplots(2, 3, figsize=(15.45, 9.2), sharey=True)
    f.subplots_adjust(left=0.064, right=0.985, bottom=0.105, top=0.823, wspace=0.094, hspace=0.49)
    pos = [
        [2500, 3200, 4000, 5000, 6000],
        [2000, 2500, 3200, 4000, 5000],
        [1600, 2000, 2500, 3200, 4000],
        [1400, 1800, 2200, 2700, 3400],
        [1200, 1500, 1900, 2400, 3000],
        [1000, 1250, 1600, 2000, 2500],
    ]
    for j, ax in enumerate(axs.flat):
        a = s[s.bin == j].sort_values("rf")
        if a.empty:
            ax.set_axis_off()
            continue
        g = h.loc[j]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min(a.rf.min(), pos[j][0]) * 0.948, max(a.rf.max(), pos[j][-1]) * 1.05)
        ax.set_ylim(0.538, 1.935)
        ticks(ax.yaxis, [0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 1.8])
        ticks(ax.xaxis, pos[j])
        ax.tick_params(axis="x", pad=5, labelsize=10.6)
        ax.tick_params(axis="y", labelsize=10.8)
        ax.axhline(1.0, color="#BAC1CC", lw=0.84, ls=":", zorder=0)
        ax.axvline(2500.0, color="#BAC1CC", lw=0.84, ls=":", zorder=0)
        w = np.geomspace(min(a.rf.min(), 2500.0), max(a.rf.max(), 2500.0), 200)
        ratio = w / PIVOT
        if classic:
            ax.plot(w, ratio**g.eta, lw=1.6, ls=(0, (4, 2.7)), color=navy, zorder=2)
        else:
            ax.plot(a.rf, a.old_y, ls=(0, (3, 2)), color=comparison_color, lw=1.55, zorder=2)
        lc_shape = ratio**g.lc if mix else light_curve_ratio(ratio, g.lc)
        ax.plot(w, lc_shape, lw=2.0, color=teal, zorder=1)
        x = a.rf.values
        y = a.y.values
        ax.plot(
            x,
            a.obs_y.values,
            color=amber,
            lw=1.86,
            marker="D",
            ms=5.1,
            mfc="white",
            mec=amber,
            mew=1.36,
            zorder=2.7,
        )
        ax.fill_between(x, a.obs_lo.values, a.obs_hi.values, color=amber, alpha=0.13, lw=0, zorder=1)
        ax.plot(x, y, color=red, lw=1.4, alpha=0.8, zorder=3)
        ax.fill_between(x, a.lo.values, a.hi.values, color=red, lw=0, alpha=0.105)
        ax.vlines(x, a.lo.values, a.hi.values, color=red, lw=1.55, zorder=4)
        for v in [a.lo.values, a.hi.values]:
            ax.hlines(v, x * 0.99, x * 1.01, color=red, lw=1.55, zorder=4)
        ax.plot(
            x,
            y,
            marker="o",
            ms=7.6,
            ls="none",
            mec="white",
            mfc=red,
            mew=0.76,
            zorder=5,
        )
        ax.set_title(labs[j], loc="left", fontsize=14, pad=30, color="#162844")
        ax.set_title(f"{int(g.n):,} quasars", loc="right", fontsize=11.4, pad=30, color="#4C5B71")
        for u, v, label, col, align in [
            (0.0, g.observed, "obs", amber, "left"),
            (0.505, g.eta, "2500" if mix else "cont", red, "center"),
            (1.0, g.lc, "LC", teal, "right"),
        ]:
            ax.text(
                u,
                1.049,
                r"$\eta_{\rm " + label + "}$  " + f"{v:.3f}".replace("-", "−"),
                va="bottom",
                ha=align,
                fontsize=12.15,
                color=col,
                fontweight="semibold",
                transform=ax.transAxes,
            )
    handles = [
        Line2D(
            [],
            [],
            lw=1.86,
            marker="D",
            ms=5.6,
            mfc="white",
            mec=amber,
            mew=1.35,
            color=amber,
            label="Observed · noise removed",
        ),
        Line2D(
            [],
            [],
            lw=1.5,
            marker="o",
            ms=8.2,
            color=red,
            mec="white",
            label=corrected_label,
        ),
        Line2D(
            [],
            [],
            color=navy if classic else comparison_color,
            ls=(0, (4, 3) if classic else (3, 2)),
            lw=1.6,
            label="Corrected power law" if classic else "Original correction",
        ),
        Line2D(
            [],
            [],
            color=teal,
            lw=2.0,
            label="Light-curve slope at 2500 Å" if mix else "Light-curve fit",
        ),
    ]
    f.legend(
        handles=handles,
        ncol=4,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.526, 0.99),
        handlelength=2.5,
        columnspacing=1.78,
        fontsize=13.65 if classic else 12.6,
    )
    f.text(
        0.526,
        0.026,
        r"Rest-frame wavelength  ($\mathrm{\AA}$)",
        ha="center",
        va="center",
        fontsize=15,
    )
    f.text(
        0.014,
        0.478,
        "Fractional RMS relative to 2500 Å",
        rotation=90,
        va="center",
        ha="center",
        fontsize=15,
    )
    return f


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Selected long CSV with " + ", ".join(FIELDS))
    source.add_argument(
        "--tables",
        type=Path,
        help="Directory with power606_source.csv and zeta623_obj.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/continuum_rms_vs_wavelength"),
        help="Output stem for PNG, PDF, wavelength cells and slope CSVs",
    )
    parser.add_argument("--draws", type=int, default=900, help="Number of plate bootstrap draws")
    parser.add_argument("--seed", type=int, default=722477)
    args = parser.parse_args(argv)
    data = load_tables(args.tables) if args.tables else pd.read_csv(args.input)
    cells, summary = analyze(data, args.draws, args.seed)
    base = args.output
    if base.suffix.lower() in {".pdf", ".png"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    fig = plot(cells, summary)
    try:
        for ext in (".png", ".pdf"):
            fig.savefig(str(base) + ext, dpi=170, bbox_inches="tight")
    finally:
        plt.close(fig)
    cells.to_csv(str(base) + "_cells.csv", index=False)
    summary.to_csv(str(base) + "_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
