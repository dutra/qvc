"""Residual-driver diagnostics of the latent-lf errors-in-variables Hubble fit.

Two figures that ask which per-object spectral or light-curve quantity follows the
relation residual at fixed redshift and luminosity:

* ``relation_M_fixed_zL_vs_params.pdf``: for each candidate, the relation residual
  r_rel = (M0 + alpha s + beta t) - E[M2500 | m, z] against the candidate, both
  cleaned of a least-squares fit on [1, z, z^2, z^3, E[M2500 | m, z]].  Because
  E[M | m, z] is a regressor, the y axis is the relation magnitude at fixed z and L.
  Binned means (16 equal-count bins over the 1-99% range of the cleaned candidate),
  a weighted straight line through the binned means, and the flat line of no relation.
* ``joint_regression_test.pdf``: all candidates (the attenuated UV slope is left out:
  it is a linear combination of A_2500 and the intrinsic slope) fitted together by least squares to
  the cleaned residual (standardized, cleaned candidates).  Gray: share of the
  residual variance a candidate explains alone; red: the part only it explains (the
  drop in R^2 when it is left out of the joint fit).  Subsample: redshifts where
  Mg II and rest 3000 A are both inside an SDSS spectrum (3800-9200 A).

The Mg II and C IV equivalent-width panels need the per-line band fractions
f_mgii_psf_*, f_civ_psf_* (written only by the component-echo light-curve fits); they
appear only when those columns exist.

Both are least-squares diagnostics of the posterior-median products, not likelihood
fits.  Candidates whose input columns are missing are skipped.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

STYLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.mplstyle")
RELATION_PANELS_FILENAME = "relation_M_fixed_zL_vs_params.pdf"
JOINT_REGRESSION_FILENAME = "joint_regression_test.pdf"

SDSS_BANDS = "ugriz"
SDSS_BAND_WIDTH = dict(u=558.0, g=1158.0, r=1111.0, i=1045.0, z=1124.0)  # approximate effective widths [A]
SPECTRUM_RANGE = (3800.0, 9200.0)  # observed wavelength range of an SDSS-I/II spectrum [A]
BOSS_FIRST_PLATE = 3510  # SDSS documentation: plates numbered 3510 or larger are BOSS / eBOSS plates
MIN_JOINT_COVERAGE = 0.8  # joint test: candidates finite for fewer than this share of the subsample are dropped
N_BINS = 16
BIN_RANGE = (0.01, 0.99)
MIN_BIN_COUNT = 20
MIN_OBJECTS = 50


def _col(df, name):
    return np.asarray(df[name], dtype=float)


def _log10_pos(x):
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log10(np.where(x > 0, x, np.nan))


def _in_spectrum(z, lam_rest):
    lo, hi = SPECTRUM_RANGE
    return (z > lo / lam_rest - 1) & (z < hi / lam_rest - 1)


def _ew_rest(df, line, z):
    """Approximate rest equivalent width [A] from the fitted band flux fractions,
    sum_b f_line_b / f_cont_b * W_b / (1 + z).
    A band with zero line flux adds nothing; a band with missing line flux, or with nonzero line flux
    and no valid (finite, positive) continuum, makes the EW NaN instead of being counted as zero."""
    tot = np.zeros(len(z))
    for b in SDSS_BANDS:
        fl, fc = _col(df, f"f_{line}_psf_{b}"), _col(df, f"f_cont_psf_{b}")
        cont_ok = np.isfinite(fc) & (fc > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            term = np.where(fl == 0, 0.0, np.where(cont_ok, fl / np.where(cont_ok, fc, 1.0), np.nan))
        tot += np.where(np.isfinite(fl), term, np.nan) * SDSS_BAND_WIDTH[b]
    return tot / (1 + z)


def _boss_flag(df):
    """1 for a BOSS / eBOSS spectrum, 0 for SDSS-I/II.  From the reduction version SDSS_RUN2D where it is
    filled (BOSS reductions are named v5_*, SDSS-I/II ones are numbers such as 26 or 103), else from the plate
    number (>= 3510)."""
    plate = _col(df, "plate")
    flag = np.where(np.isfinite(plate) & (plate > 0), (plate >= BOSS_FIRST_PLATE).astype(float), np.nan)
    if "SDSS_RUN2D" in df.columns:
        run2d = df["SDSS_RUN2D"].astype(str).str.strip().str.lower()
        known = (run2d != "") & (run2d != "nan") & (run2d != "none")
        flag = np.where(known, run2d.str.startswith("v").astype(float), flag)
    return flag


def _ew_columns(line):
    return [f"f_{line}_psf_{b}" for b in SDSS_BANDS] + [f"f_cont_psf_{b}" for b in SDSS_BANDS]


# key: (axis label, bar label, required columns, values(df, z), redshift mask(z) or None)
CANDIDATES = {
    "a_2500": (r"$A_{2500}$ (mag)", r"fitted dust $A_{2500}$", ["a_2500_total"],
               lambda df, z: _col(df, "a_2500_total"), None),
    "alpha_nu_att": (r"$\alpha_\nu$ attenuated (1450-2500)", "UV slope, attenuated", ["alpha_nu_attenuated_1450_2500"],
                     lambda df, z: _col(df, "alpha_nu_attenuated_1450_2500"), None),
    "alpha_nu_int": (r"$\alpha_\nu$ intrinsic (1450-2500)", "UV slope, intrinsic", ["alpha_nu_intrinsic_1450_2500"],
                     lambda df, z: _col(df, "alpha_nu_intrinsic_1450_2500"), None),
    "ew_mgii": (r"$\log EW_{\rm MgII}$", "Mg II equivalent width", _ew_columns("mgii"),
                lambda df, z: _log10_pos(_ew_rest(df, "mgii", z)), lambda z: _in_spectrum(z, 2800.0)),
    "ew_civ": (r"$\log EW_{\rm CIV}$", "C IV equivalent width", _ew_columns("civ"),
               lambda df, z: _log10_pos(_ew_rest(df, "civ", z)), lambda z: z > SPECTRUM_RANGE[0] / 1549.0 - 1),
    "fe_uv_3000": (r"$\log f_{\rm FeUV}(3000)$", "Fe II UV strength", ["f_fe_uv_3000"],
                   lambda df, z: _log10_pos(_col(df, "f_fe_uv_3000")), lambda z: _in_spectrum(z, 3000.0)),
    "bc_3000": (r"$\log f_{\rm BC}(3000)$", "Balmer continuum", ["f_bc_3000"],
                lambda df, z: _log10_pos(_col(df, "f_bc_3000")), lambda z: _in_spectrum(z, 3000.0)),
    "feii_fwhm": (r"$\log$ FWHM$_{\rm FeII}$", "Fe II line width", ["spectral_feii_fwhm"],
                  lambda df, z: _log10_pos(_col(df, "spectral_feii_fwhm")), None),
    "host_2500": (r"$\log f_{\rm host}(2500)$", "host fraction", ["f_host_2500_psf"],
                  lambda df, z: _log10_pos(_col(df, "f_host_2500_psf")), None),
    "snr": (r"$\log$ spectrum S/N", "spectrum S/N", ["spectrum_snr_median"],
            lambda df, z: _log10_pos(_col(df, "spectrum_snr_median")), None),
    "var_color_gi": (r"$\log\sigma_g-\log\sigma_i$", r"$\log\sigma_g-\log\sigma_i$",
                     ["log_sigma_total_rms_band_g", "log_sigma_total_rms_band_i"],
                     lambda df, z: _col(df, "log_sigma_total_rms_band_g") - _col(df, "log_sigma_total_rms_band_i"), None),
    "boss": (None, "BOSS (vs SDSS) spectrum", ["plate"], lambda df, z: _boss_flag(df), None),
}
# Panels of the relation-magnitude figure, in order.  The "color reddening" panel of the
# exploratory version (mean light-curve colors against a dust-free template) is not included:
# its template colors are not part of the repository.
RELATION_PANEL_KEYS = ("a_2500", "alpha_nu_att", "alpha_nu_int", "ew_mgii", "ew_civ", "fe_uv_3000", "bc_3000", "feii_fwhm",
                       "host_2500", "snr", "var_color_gi")
# The attenuated slope is (nearly exactly) a linear combination of A_2500 and the intrinsic slope in the
# spectral fit, so it is left out of the joint test: with all three, none of the dust terms can show a unique share.
JOINT_KEYS = ("a_2500", "alpha_nu_int", "ew_mgii", "feii_fwhm", "fe_uv_3000", "bc_3000", "snr", "host_2500",
              "boss")


def candidate_values(df, z, key):
    """(values, redshift mask) of one candidate, or None if one of its columns is missing."""
    _, _, cols, func, zmask = CANDIDATES[key]
    if any(c not in df.columns for c in cols):
        return None
    x = np.asarray(func(df, z), dtype=float)
    m = np.ones(len(z), dtype=bool) if zmask is None else np.asarray(zmask(z), dtype=bool)
    return x, m


def _clean_design(z, L):
    return np.column_stack([np.ones(len(z)), z, z**2, z**3, L])


def _clean(B, y):
    return y - B @ np.linalg.lstsq(B, y, rcond=None)[0]


def relation_residual_panel(x, r, z, L, *, n_bins=N_BINS, lo_hi=BIN_RANGE, min_count=MIN_BIN_COUNT):
    """Clean x and r of [1, z, z^2, z^3, L] by least squares; binned means of r in equal-count bins of x
    (between the ``lo_hi`` quantiles), a weighted line through them and the Spearman rho of the cleaned
    quantities.  Returns None if fewer than 3 bins are populated."""
    from scipy import stats

    B = _clean_design(z, L)
    xc, yc = _clean(B, x), _clean(B, r)
    q = np.quantile(xc, np.linspace(lo_hi[0], lo_hi[1], n_bins + 1))
    rows = []
    for a, b in zip(q[:-1], q[1:]):
        k = (xc >= a) & (xc < b)
        if k.sum() >= min_count:
            rows.append((xc[k].mean(), yc[k].mean(), yc[k].std(ddof=1) / np.sqrt(k.sum())))
    if len(rows) < 3:
        return None
    bins = np.array(rows)
    slope, intercept = np.polyfit(bins[:, 0], bins[:, 1], 1, w=1 / bins[:, 2])
    rho = float(stats.spearmanr(xc, yc).correlation)
    return dict(bins=bins, slope=float(slope), intercept=float(intercept), rho=rho, n=int(len(x)))


def joint_regression(X0, r, z, L):
    """Least-squares regression of the cleaned residual on all cleaned, standardized candidates.

    ``X0`` is a DataFrame of candidate values for the objects to use (all finite).  Returns a table with,
    per candidate, the single-variable and joint coefficients (mag per 1 sd), the joint error, the share
    of the residual variance it explains alone (alone_R2) and the drop in R^2 when it is left out of the
    joint fit (unique_R2), plus the total R^2."""
    B = _clean_design(z, L)
    y = _clean(B, np.asarray(r, dtype=float))
    X = np.column_stack([_clean(B, X0[k].to_numpy(dtype=float)) for k in X0])
    X = X / X.std(0)

    def fit(Xm):
        coef, *_ = np.linalg.lstsq(Xm, y, rcond=None)
        res = y - Xm @ coef
        cov = np.linalg.pinv(Xm.T @ Xm) * res.var(ddof=Xm.shape[1])
        return coef, np.sqrt(np.diag(cov)), 1 - res.var() / y.var()

    coef, err, R2 = fit(X)
    rows = []
    for j, key in enumerate(X0):
        c1, _, r1 = fit(X[:, [j]])
        _, _, r_wo = fit(np.delete(X, j, 1)) if X.shape[1] > 1 else (None, None, 0.0)
        rows.append(dict(param=key, single=c1[0], joint=coef[j], joint_err=err[j], unique_R2=R2 - r_wo, alone_R2=r1))
    return pd.DataFrame(rows).sort_values("unique_R2", ascending=False).reset_index(drop=True), float(R2)


def _title(fig, text, fontsize):
    fig.text(0.01, 0.995, text, weight="bold", fontsize=fontsize, ha="left", va="top")


def write_eiv_residual_driver_figures(products, df_plot, fit_mask, plot_path, *, title="AGN only, EIV latent-lf"):
    """Write the two residual-driver figures (and their CSVs) into ``plot_path``.

    ``products`` needs ``z``, ``M_relation`` (M0 + alpha s + beta t at the posterior-median parameters)
    and ``L_hat_median`` (posterior median of E[M2500 | m, z]); ``df_plot`` the per-object spectral and
    light-curve columns, row-aligned with ``products``.  Objects in ``fit_mask`` with finite products are
    used.  Candidates whose columns are missing, or with too few objects, are skipped and listed in the
    returned dict: {"panels": table, "joint": table or None, "skipped": {key: reason}, "files": [...]}.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plot_path, exist_ok=True)
    df = df_plot.reset_index(drop=True)
    z_all = np.asarray(products["z"], dtype=float)
    r_all = np.asarray(products["M_relation"], dtype=float) - np.asarray(products["L_hat_median"], dtype=float)
    use = np.asarray(fit_mask, dtype=bool) & np.isfinite(z_all) & np.isfinite(r_all)
    df = df.loc[use].reset_index(drop=True)
    z, r = z_all[use], r_all[use]
    L = np.asarray(products["L_hat_median"], dtype=float)[use]
    n_all = int(use.sum())
    skipped, files = {}, []
    values = {}
    for key in dict.fromkeys(RELATION_PANEL_KEYS + JOINT_KEYS):
        cand = candidate_values(df, z, key)
        if cand is None:
            skipped[key] = "missing columns: " + ", ".join(c for c in CANDIDATES[key][2] if c not in df.columns)
        else:
            values[key] = cand

    # ---------------- relation magnitude against each candidate ----------------
    panels = []
    for key in RELATION_PANEL_KEYS:
        if key not in values:
            continue
        x, m = values[key]
        ok = m & np.isfinite(x)
        if ok.sum() < MIN_OBJECTS:
            skipped[key] = f"only {int(ok.sum())} objects with finite values"
            continue
        res = relation_residual_panel(x[ok], r[ok], z[ok], L[ok])
        if res is None:
            skipped[key] = "fewer than 3 populated bins"
            continue
        panels.append((key, res))
    rows = [dict(param=k, n=p["n"], spearman=p["rho"], slope_binned=p["slope"],
                 range_binned_mag=float(np.ptp(p["bins"][:, 1]))) for k, p in panels]
    panel_table = pd.DataFrame(rows, columns=["param", "n", "spearman", "slope_binned", "range_binned_mag"])
    if panels:
        ncols = 3
        nrows = int(np.ceil(len(panels) / ncols))
        lo = min(float(np.min(p["bins"][:, 1] - p["bins"][:, 2])) for _, p in panels)
        hi = max(float(np.max(p["bins"][:, 1] + p["bins"][:, 2])) for _, p in panels)
        pad = 0.08 * (hi - lo) if hi > lo else 0.1
        ylim = (min(lo - pad, -0.1), max(hi + 4 * pad, 0.1))  # room at the top for the legend
        with plt.style.context(STYLE_FILE):
            fig, axs = plt.subplots(nrows, ncols, figsize=(16, 19 * nrows / 4), sharey=True, squeeze=False,
                                    gridspec_kw=dict(hspace=0.3, wspace=0.1, top=1 - 0.03 * 4 / nrows))
            for i, ax in enumerate(axs.ravel()):
                if i >= len(panels):
                    ax.set_visible(False)
                    continue
                key, p = panels[i]
                b = p["bins"]
                ax.errorbar(b[:, 0], b[:, 1], b[:, 2], fmt="o", color="C3", ms=4, capsize=2,
                            label=f"N = {p['n']:,}, ρ = {p['rho']:+.2f}")
                xx = np.array([b[0, 0], b[-1, 0]])
                ax.plot(xx, p["intercept"] + p["slope"] * xx, "--", color="0.3", lw=1.3, label=f"slope {p['slope']:+.2f}")
                ax.axhline(0, color="tab:blue", lw=2, zorder=0, label="flat = no relation")
                ax.set_ylim(*ylim)
                ax.set_xlabel(CANDIDATES[key][0], fontsize=20)
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
                ax.legend(loc="upper left", fontsize=14, handlelength=1.5, borderaxespad=0.3)
                ax.tick_params(labelsize=16)
            for ax in axs[:, 0]:
                ax.set_ylabel("relation M (mag)", fontsize=20)
            _title(fig, f"Relation magnitude vs parameters, both at fixed redshift and luminosity, {title}, N = {n_all:,} AGN", 17)
            path = os.path.join(plot_path, RELATION_PANELS_FILENAME)
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
        files.append(path)
        panel_table.sort_values("range_binned_mag", ascending=False).to_csv(
            os.path.join(plot_path, "relation_M_fixed_zL_vs_params.csv"), index=False)

    # ---------------- joint regression of the cleaned residual on all candidates ----------------
    joint_table = None
    keys = [k for k in JOINT_KEYS if k in values]
    if keys:
        X0 = pd.DataFrame({k: values[k][0] for k in keys})
        sub = _in_spectrum(z, 2800.0) & _in_spectrum(z, 3000.0) & np.isfinite(r)
        for k in list(keys):  # a candidate missing for many objects would silently shrink the subsample
            cov = float(np.isfinite(X0[k].to_numpy()[sub]).mean()) if sub.any() else 0.0
            if cov < MIN_JOINT_COVERAGE:
                skipped[f"joint:{k}"] = f"finite for only {100 * cov:.0f}% of the joint subsample"
                keys.remove(k)
        ok = sub & np.isfinite(X0[keys].to_numpy()).all(1) if keys else np.zeros(len(z), bool)
        # candidates that do not vary in the subsample (e.g. all spectra from one survey) carry no information
        const = [k for k in keys if ok.sum() and np.nanstd(X0[k].to_numpy()[ok]) == 0]
        for k in const:
            skipped[f"joint:{k}"] = "constant in the joint subsample"
        keys = [k for k in keys if k not in const]
        if keys and ok.sum() >= max(MIN_OBJECTS, 5 * len(keys)):
            joint_table, R2 = joint_regression(X0.loc[ok, keys], r[ok], z[ok], L[ok])
            joint_table.insert(1, "label", [CANDIDATES[k][1] for k in joint_table.param])
            joint_table.attrs.update(n=int(ok.sum()), total_R2=R2)
            joint_table.to_csv(os.path.join(plot_path, "joint_regression.csv"), index=False)
            t = joint_table.sort_values("alone_R2")
            y = np.arange(len(t))
            with plt.style.context(STYLE_FILE):
                fig, ax = plt.subplots(figsize=(10, 7.5))
                ax.barh(y + 0.2, 100 * t.alone_R2, height=0.38, color="0.7", label="explained alone")
                ax.barh(y - 0.2, 100 * t.unique_R2, height=0.38, color="C3", label="explained only by it (all fitted together)")
                ax.set_yticks(y)
                ax.set_yticklabels(t.label, fontsize=17)
                ax.tick_params(axis="x", labelsize=15)
                ax.set_xlabel("share of the residual variance (%)", fontsize=19)
                ax.legend(loc="lower right", fontsize=15)
                _title(fig, f"Joint test of residual drivers at fixed z and L, {title}, N = {int(ok.sum()):,} AGN", 13)
                fig.tight_layout(rect=(0, 0, 1, 0.96))
                path = os.path.join(plot_path, JOINT_REGRESSION_FILENAME)
                fig.savefig(path)
                plt.close(fig)
            files.append(path)
        elif keys:
            skipped["joint"] = f"only {int(ok.sum())} objects with all candidates in the Mg II / 3000 A redshift range"
    return dict(panels=panel_table, joint=joint_table, skipped=skipped, files=files)
