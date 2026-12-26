"""Individual BLR measurements in an AGN Hubble sample.

Always select the informative objects separately for each response group and
quantity. The fitted lines describe that subset. They are not population fits.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator, MultipleLocator

STYLE = Path(__file__).resolve().parents[2] / "style.mplstyle"

GROUPS = ("Mg II", "C IV", "C III]", "Other lines", "Fe II", "Balmer continuum")
INK, MUTED, PRIOR, SHEN = "#112e45", "#536d82", "#c25816", "#0e746e"
COLORS = {"lag_d": "#006aa0", "eta": "#893e88"}
PARAMETERS = {"lag_d": "lag", "eta": "responsivity"}


def prepare(frame):
    """Check the one-row-per-AGN-and-group contract, including prior summaries."""
    required = {"oid", "plate", "z", "group", "log_l2500", "numerical_pass"}
    for key in PARAMETERS:
        required.update(
            key + "_" + s
            for s in (
                "q50",
                "prior_sd_dex",
                "posterior_sd_dex",
                "eligible",
                "prior_q16",
                "prior_q50",
                "prior_q84",
            )
        )
    if missing := required.difference(frame):
        raise ValueError(f"Missing BLR columns: {', '.join(sorted(missing))}")
    if frame.empty or frame.duplicated(["oid", "group"]).any():
        raise ValueError("Expected one BLR measurement per object and group")
    if not frame.group.isin(GROUPS).all():
        raise ValueError("Unknown BLR group")
    if frame[["oid", "plate", "z", "numerical_pass"]].isna().any().any():
        raise ValueError("Missing BLR identifiers or quality flags")
    if (
        (frame.groupby("oid")[["plate", "z", "log_l2500", "numerical_pass"]].nunique() > 1)
        .any()
        .any()
    ):
        raise ValueError("Inconsistent BLR metadata within a quasar")
    f = frame.copy()
    for col in ["numerical_pass", "lag_d_eligible", "eta_eligible"]:
        if not pd.api.types.is_bool_dtype(f[col]) or f[col].isna().any():
            raise ValueError(f"Expected a Boolean {col} column")
    for key in PARAMETERS:
        valid = f[key + "_eligible"] & f.numerical_pass
        stats = f.loc[
            valid,
            [
                key + "_" + s
                for s in (
                    "prior_q16",
                    "prior_q50",
                    "prior_q84",
                    "q50",
                    "prior_sd_dex",
                    "posterior_sd_dex",
                )
            ],
        ]
        if (
            not np.isfinite(stats).all().all()
            or (stats <= 0).any().any()
            or (np.diff(stats.iloc[:, :3], axis=1) < 0).any()
        ):
            raise ValueError(f"Invalid prior or posterior for {key}")
        f[key + "_eligible"] = valid
        f[key + "_highlight"] = valid & (
            f[key + "_posterior_sd_dex"] <= 0.8 * f[key + "_prior_sd_dex"]
        )
    return f


def _regression(x, y, plates, seed):
    """OLS on individual highlighted points with plate bootstrap confidence limits."""
    if len(x) < 2 or np.ptp(x) == 0:
        return None
    p, k = np.unique(plates, return_inverse=True)
    xc, yc = x.mean(), y.mean()
    u, v = x - xc, y - yc
    beta = (u @ v) / (u @ u)
    result = {
        "n": len(x),
        "nplates": len(p),
        "x0": xc,
        "y0": yc,
        "beta": beta,
        "lo": np.nan,
        "hi": np.nan,
    }
    if len(p) > 2:
        terms = np.stack(
            [np.bincount(k, weights=t) for t in (np.ones(len(k)), u, v, u * u, u * v)], axis=1
        )
        rng = np.random.default_rng(seed)
        a, b, c, d, e = (rng.multinomial(len(p), np.full(len(p), 1 / len(p)), 3000) @ terms).T
        den = d - b * b / a
        ok = den > 1e-12
        if ok.any():
            draws = (e - b * c / a)[ok] / den[ok]
            result["lo"], result["hi"] = np.quantile(draws, [0.158655, 0.841345])
    return result


def _contrast(line, halo=2.45):
    line.set_path_effects([withStroke(linewidth=line.get_linewidth() + halo, foreground="white")])


def _medians(ax, x, values, plates, seed):
    """White diamonds hide the middle of each plate-bootstrap error bar."""
    if len(x) < 12:
        return
    groups = np.array_split(np.argsort(x), min(9, len(x) // 6))
    rng = np.random.default_rng(seed)
    rows = []
    for ix in groups:
        p, inv = np.unique(plates[ix], return_inverse=True)
        if len(p) < 3:
            continue
        order = np.argsort(values[ix])
        y = values[ix][order]
        medians = []
        chunk = max(1, 1_000_000 // len(ix))
        for start in range(0, 2400, chunk):
            w = rng.multinomial(len(p), np.full(len(p), 1 / len(p)), size=min(chunk, 2400 - start))
            c = 2 * np.cumsum(w[:, inv[order]], axis=1, dtype=np.int32)
            n = c[:, -1, None] // 2
            medians.append(0.5 * (y[np.argmax(c >= n, axis=1)] + y[np.argmax(c > n, axis=1)]))
        lo, hi = np.quantile(np.concatenate(medians), [0.16, 0.84])
        rows.append((np.median(x[ix]), np.median(y), lo, hi))
    if rows:
        xp, yp, lo, hi = np.array(rows).T
        ax.errorbar(
            xp,
            0.5 * (lo + hi),
            yerr=0.5 * (hi - lo),
            fmt="none",
            ecolor="#8d4307",
            elinewidth=1.65,
            capsize=3,
            capthick=1.5,
            zorder=6.5,
        )
        ax.plot(xp, yp, "D", ms=8.5, mfc="white", mec="#a4540e", mew=1.65, zorder=8)


def _ticks(ax, low, high):
    vals = np.sort(
        np.outer([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0], 10.0 ** np.arange(-7.0, 6.0)).ravel()
    )
    log = np.log10(vals)
    log = log[(log > low + 0.017 * (high - low)) & (log < high - 0.017 * (high - low))]
    if len(log) > 6:
        log = log[np.unique(np.abs(log[:, None] - np.linspace(log.min(), log.max(), 6)).argmin(0))]
    ax.set_yticks(log, labels=[f"{10**t:g}" for t in log])
    ax.set_ylim(low, high)
    ax.yaxis.set_minor_locator(MultipleLocator(0.05 if high - low < 1.15 else 0.1))


def _reference(ax, table, x, axis, group, relation, left, right):
    """Project the published relation using the native continuum luminosity."""
    name = {"C IV": "log_l1350", "Mg II": "log_l3000"}.get(group)
    if not relation or name not in table:
        return []
    native = table[name].to_numpy()
    lo, hi = relation["x_range"]
    mask = (native >= lo) & (native <= hi) & np.isfinite(table.log_l2500)
    if mask.sum() < 8:
        return []
    if axis == "L":
        offset = np.median((native - table.log_l2500.to_numpy())[mask])
        start, stop = max(left, lo - offset), min(right, hi - offset)
        if start >= stop:
            return []
        xx = np.linspace(start, stop, 205)
        lum = xx + offset
    else:
        ix = np.flatnonzero(mask)
        groups = np.array_split(ix[np.argsort(x[ix])], min(len(ix) // 8, 14))
        xx, lum = [np.array([np.median(v[a]) for a in groups]) for v in (x, native)]
    line = relation["intercept"] + relation["slope"] * (lum - relation["log_lum_unit"])
    scatter = relation["sigma_int"]
    ax.fill_between(xx, line - scatter, line + scatter, lw=0, color="#b6e5d9", alpha=0.63, zorder=0)
    _contrast(ax.plot(xx, line, c=SHEN, lw=2.45, ls="-.", zorder=2.1)[0], 1.5)
    return [line.min() - scatter, line.max() + scatter]


def _panel(pair, rows, key, axis, index, relation):
    ax, delta = pair
    name = GROUPS[index]
    col = COLORS[key]
    lag = key == "lag_d"
    coord = "log_l2500" if axis == "L" else "z"
    q = rows.loc[(rows.group == name) & rows[key + "_eligible"] & np.isfinite(rows[coord])]
    ax.tick_params(labelbottom=False)

    def label(x, y, text, color=INK, sz=12, align="left"):
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha=align,
            va="center",
            color=color,
            fontsize=sz,
            weight="bold",
        )

    label(0, 1.462, name, sz=14.6)
    if q.empty:
        ax.text(0.5, 0.5, "No eligible measurements", ha="center", transform=ax.transAxes)
        for a in pair:
            a.set_axis_off()
        return None
    x = q[coord].to_numpy()
    y = np.log10(q[key + "_q50"].to_numpy())
    plates = q.plate.to_numpy()
    mark = q[key + "_highlight"].to_numpy()
    n = mark.sum()
    joint = (q.eta_highlight & q.lag_d_highlight).sum()
    low, center, high = [np.log10(q[key + "_prior_q" + str(i)].to_numpy()) for i in (16, 50, 84)]
    pl, pm, ph = np.median([low, center, high], axis=1)
    diff = y - center
    unit = " d" if lag else ""
    precision = 0 if lag else 2

    def fmt(v):
        return f"{10**v:.{precision}f}"

    label(1, 1.462, f"{n:,} of {len(y):,} AGNs", col, 12.65, "right")
    label(0, 1.309, "Typical [68%]" if np.ptp(center) > 1e-8 else "Prior [68%]", PRIOR, 11.95)
    label(0.455, 1.309, "Median", col, 11.95)
    label(0, 1.185, f"{fmt(pm)}  [{fmt(pl)}–{fmt(ph)}]{unit}", PRIOR, 11.85)
    label(0.455, 1.185, fmt(np.median(y[mark])) + unit if n else "—", col, 12.4)
    if lag and relation:
        label(1, 1.309, "Shen vs. L" if axis == "z" else "Shen slope", MUTED, 11.6, "right")
        label(1, 1.185, f"{relation['slope']:.2f}", SHEN, 12.1, "right")
    else:
        label(1, 1.309, "Both ≥20%", MUTED, 11.6, "right")
        label(1, 1.185, f"{joint:,}", MUTED, 12.1, "right")

    ax.axhspan(pl, ph, facecolor="#ffead5", lw=0, zorder=-3, alpha=0.77)
    delta.axhspan(
        np.median(low - center),
        np.median(high - center),
        facecolor="#ffead5",
        lw=0,
        zorder=-3,
        alpha=0.77,
    )
    _contrast(ax.axhline(pm, lw=2.3, color=PRIOR, ls="--", zorder=2), 1.5)
    _contrast(delta.axhline(0, lw=1.95, color=PRIOR, ls="--", zorder=2), 1.4)
    seed = 180550 + index + 6 * int(not lag) + 183 * int(axis == "L")
    fit = _regression(x[mark], y[mark], plates[mark], seed)
    if fit is not None:
        xx = np.array([x[mark].min(), x[mark].max()])
        model = fit["y0"] + (xx - fit["x0"]) * fit["beta"]
        _contrast(ax.plot(xx, model, lw=3.25, color=INK, zorder=5.5)[0])
        # Subtract each object's own prior center before fitting differences.
        u = x[mark] - fit["x0"]
        change = np.mean(diff[mark]) + (xx - fit["x0"]) * ((u @ diff[mark]) / (u @ u))
        _contrast(delta.plot(xx, change, lw=2.8, color=INK, zorder=5.5)[0])
        text = f"Fit slope  {fit['beta']:+.2f}"
        if np.isfinite(fit["lo"]):
            text += f"   [{fit['lo']:+.2f}, {fit['hi']:+.2f}]"
        label(0, 1.065, text, sz=11.85)
    else:
        label(0, 1.065, "Too few AGNs for a slope", MUTED, 11.35)
    left, right = np.quantile(x, [0.02, 0.98])
    if n:
        left, right = min(left, x[mark].min()), max(right, x[mark].max())
    pad = 0.047 * max(0.8, right - left)
    left, right = max(0, left - pad), right + pad
    limits = [pl, ph, *np.quantile(y, [0.015, 0.985])]
    if n:
        limits.extend([y[mark].min(), y[mark].max()])
    if lag:
        limits.extend(_reference(ax, q, x, axis, name, relation, left, right))
    pad = 0.092 * max(0.1, np.ptp(limits))
    bottom, top = min(limits) - pad, max(limits) + pad
    if not lag:
        bottom = max(min(pl - 0.055, np.log10(0.17)), bottom)
    elif index == 0 and bottom < np.log10(680):
        top = min(top, np.log10(680))
    _ticks(ax, bottom, top)
    span = (
        max(
            0.08,
            ph - pm,
            pm - pl,
            np.max(abs(np.quantile(diff, [0.025, 0.975]))),
            abs(diff[mark]).max(initial=0.0),
        )
        * 1.16
    )
    span = min(span, 0.95 if lag else 0.80)
    delta.set_ylim(-span, span)
    delta.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
    for a, values in [(ax, y), (delta, diff)]:
        a.set_xlim(left, right)
        a.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        a.tick_params(direction="in", which="both", top=True, right=True, labelsize=10.7)
        a.scatter(
            x[~mark], values[~mark], c="#8395a5", s=10, lw=0, alpha=0.173, rasterized=True, zorder=1
        )
        a.scatter(
            x[mark],
            values[mark],
            s=39.6,
            alpha=0.884,
            c=col,
            lw=0.56,
            edgecolor="white",
            zorder=4,
            rasterized=True,
        )
        _medians(
            a,
            x[mark],
            values[mark],
            plates[mark],
            287617 + index + 10 * int(axis == "L") + 100 * int(not lag),
        )
        lo, hi = a.get_ylim()
        for sym, bad, edge in [
            ("v", values < lo, lo + 0.075 * (hi - lo)),
            ("^", values > hi, hi - 0.075 * (hi - lo)),
        ]:
            mask = mark & bad
            if mask.any():
                a.scatter(
                    x[mask],
                    np.full(mask.sum(), edge),
                    marker=sym,
                    s=45,
                    c=col,
                    edgecolor="white",
                    lw=0.5,
                    zorder=7,
                )
    ax.set_ylabel(
        "Rest-frame lag (days)" if lag else r"Responsivity $\eta_k$", labelpad=5, fontsize=12.55
    )
    delta.set_ylabel(
        (r"$\Delta\log_{10}\ell$" if lag else r"$\Delta\log_{10}\eta_k$") + "\n(dex)",
        labelpad=5,
        fontsize=11.55,
    )
    delta.set_xlabel(
        r"$\log_{10}(\lambda L_\lambda(2500\,\mathrm{\AA})\,/\,\mathrm{erg\,s}^{-1})$"
        if axis == "L"
        else r"Redshift $z$",
        fontsize=12.4,
        labelpad=3,
    )
    return dict(
        axis=axis,
        parameter=PARAMETERS[key],
        group=name,
        eligible=len(q),
        highlighted=n,
        both=joint,
        **(fit or {}),
    )


def _prior_info(rows, key):
    """Label the supplied prior and its units. Summaries alone imply no family."""

    def value(name):
        if name in rows and rows[name].nunique(dropna=False) == 1:
            return rows[name].iloc[0]
        return None

    family = value("eta_prior_family")
    own = family == "individual_log10_normal"
    text = "The orange band shows the central 68% of the prior, summarized across eligible AGNs."
    if key == "eta":
        scale = value("eta_prior_scale")
        cap = value("eta_cap")
        if scale is not None and cap is not None:
            if own:
                text = (
                    r"$\log_{10}\eta_k$ has a Gaussian prior centered on this AGN’s first-fit log median, "
                    + rf"width {scale:.2f} dex, truncated at {cap:g} in $\eta_k$. Orange shows median prior quantiles."
                )
            elif family == "bounded_logit_normal":
                text = (
                    rf"Responsivity prior    $\mathrm{{logit}}(\eta_k/{cap:g})\sim\mathrm{{N}}(\mu_k,{scale:g})$, "
                    + rf"with $\mu_k=\mathrm{{logit}}(\eta_{{k,0}}/{cap:g})$. The response is relative to the incident fast driver."
                )
    if key == "lag_d" and value("lag_prior_family") == "truncated_log10_normal":
        width = value("lag_scale_dex")
        lo, hi = value("lag_min_d"), value("lag_max_d")
        if None not in (width, lo, hi):
            text = (
                rf"Lag prior    $\log_{{10}}(\ell_k/\mathrm{{day}})\sim\mathrm{{N}}(\log_{{10}}\ell_{{k,0}},{width:.2f}\ \mathrm{{dex}})$, "
                + f"truncated to {lo:g}–{hi:,g} d. Shen comparison uses 3000 Å for Mg II and 1350 Å for C IV."
            )
    return own, text


def _figure(rows, key, axis, relations):
    col = COLORS[key]
    lag = key == "lag_d"
    var = PARAMETERS[key]
    coordinate = "log_l2500" if axis == "L" else "z"
    highlight = rows[key + "_highlight"] & np.isfinite(rows[coordinate])
    n = rows.oid.nunique()
    stable = rows.loc[rows.numerical_pass, "oid"].nunique()
    nhigh = rows.loc[highlight, "oid"].nunique()
    own, note = _prior_info(rows, key)
    fig = plt.figure(figsize=(17.75, 13.8))
    grid = fig.add_gridspec(
        2, 3, left=0.069, right=0.986, top=0.761, bottom=0.099, wspace=0.294, hspace=0.694
    )

    def top(x, y, text, color=INK, size=12, weight="normal", ha="left"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight, ha=ha, va="center")

    title = (
        ("Individual priors" if own else "Independent fits")
        + "   /   "
        + var.capitalize()
        + " versus "
        + ("luminosity" if axis == "L" else "redshift")
    )
    top(0.067, 0.971, title, size=17, weight="bold")
    top(
        0.984,
        0.971,
        f"{n:,} matched    /    {stable:,} stable    /    {nhigh:,} highlighted",
        col,
        13.1,
        "bold",
        "right",
    )
    intro = (
        "The same light curve enters the first fit and the individual responsivity priors."
        if own
        else "Independent fits with free lags and responsivities."
    )
    top(
        0.068,
        0.937,
        intro + "  Only the highlighted AGNs in each panel enter its fitted line and medians.",
        MUTED,
        12.65,
    )
    entries = [
        Line2D(
            [],
            [],
            marker="o",
            color=col,
            ms=7.5,
            ls="",
            label="SD of log " + var + " ≥20% below prior SD",
        ),
        Line2D([], [], marker="o", color="#a0acb9", ms=5.6, ls="", label="Other eligible fits"),
        Line2D(
            [],
            [],
            marker="D",
            mfc="white",
            mec="#a4540e",
            mew=1.65,
            ms=8.15,
            ls="",
            label="Median (68%)",
        ),
        Line2D([], [], lw=2.5, color=INK, label="Fitted line"),
        Patch(
            facecolor="#ffead5",
            edgecolor=PRIOR,
            lw=1.2,
            label="Typical prior, 68%" if own and not lag else "Prior, central 68%",
        ),
    ]
    stats = []
    for i, group in enumerate(GROUPS):
        gs = grid[i // 3, i % 3].subgridspec(2, 1, hspace=0.045, height_ratios=[2.06, 1])
        pair = [fig.add_subplot(s) for s in gs]
        result = _panel(pair, rows, key, axis, i, relations.get(group))
        if result:
            stats.append(result)
    if lag and any(line.get_color() == SHEN for a in fig.axes for line in a.lines):
        entries.append(Patch(facecolor="#b1e1d5", edgecolor=SHEN, label="Shen et al. ± scatter"))
    fig.legend(
        handles=entries,
        loc="center",
        bbox_to_anchor=(0.52, 0.9),
        frameon=False,
        ncols=len(entries),
        fontsize=12.7,
        handletextpad=0.5,
        columnspacing=1.3,
    )
    top(0.065, 0.041, note, MUTED, 11.4)
    top(
        0.065,
        0.015,
        "Intervals use plate bootstrap resampling. Differences are from each prior median. Triangles mark off-scale points. Both means that lag and responsivity meet the threshold.",
        MUTED,
        10.85,
    )
    return fig, stats


def write_blr_diagnostics(table, output, relations):
    """Write individual PNGs and PDFs, a four-page PDF and the regression table."""
    rows = prepare(table)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    style = {
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.22,
        "xtick.major.width": 1.22,
        "ytick.major.width": 1.22,
        "xtick.minor.width": 0.85,
        "ytick.minor.width": 0.85,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "text.usetex": False,
    }
    with (
        plt.style.context(["default", str(STYLE), style]),
        PdfPages(output / "blr_individual.pdf") as pdf,
    ):
        for key, name in PARAMETERS.items():
            for axis, x in [("L", "luminosity"), ("z", "redshift")]:
                fig, summaries = _figure(rows, key, axis, relations)
                stats.extend(summaries)
                stem = f"blr_{name}_vs_{x}"
                try:
                    for ext, dpi in [("png", 186), ("pdf", 165)]:
                        fig.savefig(
                            output / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.09
                        )
                    pdf.savefig(fig, dpi=165, bbox_inches="tight", pad_inches=0.09)
                finally:
                    plt.close(fig)
    pd.DataFrame(stats).to_csv(output / "blr_fitted_lines.csv", index=False)
