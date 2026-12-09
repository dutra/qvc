"""Clean paper-style Hubble diagram from the EIV per-object distance products.

``hubble_diagram_paper`` draws the Hubble diagram in the layout of the published
QVC figure (9 x 7 in, main panel and residual panel 3:1, project stylesheet):

* AGN: per-object distance moduli as faint gray points, red redshift-binned
  inverse-variance weighted means (the binning helpers of ``hubble_plotting``),
  objects outside the fit selection as green diamonds;
* the fitted model (flat LCDM, flat wCDM or flat w0waCDM) with the 68% band of
  posterior-draw curves, placed on the AGN by the median offset of the fit
  sample (the AGN zero point is degenerate with H0);
* two flat-LCDM reference lines: the Pantheon+ fit (the published
  Brout et al. 2022 values) and Planck 2018;
* optionally (``with_sn=True``) the Pantheon+ SNe as faint points and as
  inverse-variance weighted means in log-redshift bins (blue squares);
* a log-z inset, lower right;
* a residual panel relative to a reference cosmology (``resid_ref='sn'``:
  the Pantheon+ line; ``'model'``: the fitted model), y range +-0.5 mag, with
  off-scale bins drawn at the edge as an arrow with their value;
* one bold title line at the top left (``label``) and the legend above the
  main panel; no other text.

AGN zero point (display convention only): the AGN distance moduli are shifted
by one constant so that the Pantheon+ line passes through the median of the
SNe and through the median of the AGN fit sample.  Without SN data the AGN are
not shifted and the Pantheon+ line is placed on the AGN median.

Command line::

    python -m qvc.hubble.hubble_paper_plot --residuals eiv_hubble_residuals.csv \\
        --posterior posterior.h5 --out hubble.pdf --label "AGN only, ..." [--with-sn] \\
        [--resid-ref sn|model] [--cosmo-model FlatLambdaCDM|FlatwCDM|Flatw0waCDM] [--pantheon FILE]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, Planck18

from qvc.hubble.hubble_eiv_plots import SN_REFERENCE_H0, SN_REFERENCE_OM0
from qvc.hubble.hubble_plotting import _hubble_linear_bin_edges, _range_partitioned_weighted_bin_stats

STYLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.mplstyle")
# Default flat LCDM line labelled "Pantheon+ fit": the published Pantheon+ result (Brout et al. 2022).
SN_LINE = (SN_REFERENCE_H0, SN_REFERENCE_OM0)
FIT_Z_RANGE = (0.44, 3.16)
RESID_YLIM = 0.5
SN_Z_MIN = 0.01
SN_BIN_EDGES = np.logspace(np.log10(0.01), np.log10(2.3), 13)
INSET_AGN_BIN_EDGES = np.logspace(np.log10(0.4), np.log10(3.4), 11)
COSMO_MODELS = ("FlatLambdaCDM", "FlatwCDM", "Flatw0waCDM")
_MODEL_TEXT = {"FlatLambdaCDM": r"flat $\Lambda$CDM", "FlatwCDM": r"flat $w$CDM", "Flatw0waCDM": r"flat $w_0w_a$CDM"}
# per-object columns, newest first (older EIV products: mu_obj_debiased / err_total)
MU_COLUMNS = ("mu_obj", "mu_obj_debiased")
ERR_COLUMNS = ("mu_obj_err", "err_total")

RED, GRAY, GREEN = "red", "0.25", "#2CA02C"
SN_BLUE, SN_LINE_BLUE, PLANCK_YELLOW, MODEL_MAGENTA = "#0A84FF", "#1f77b4", "#F0B000", "m"
SN_LINE_LABEL = r"flat $\Lambda$CDM (Pantheon+ fit)"
PLANCK_LABEL = r"flat $\Lambda$CDM (Planck 2018)"


# ----------------------------------------------------------------------------- inputs

def load_posterior(path):
    """Posterior samples and labels from a pipeline HDF5 (``flat_samples``, ``model_labels``)
    or an npz (``post``, ``labels``)."""
    path = str(path)
    if path.endswith(".npz"):
        data = np.load(path, allow_pickle=True)
        return np.asarray(data["post"], float), [str(x) for x in data["labels"]]
    import h5py

    with h5py.File(path, "r") as fh:
        labels = [x.decode() if isinstance(x, bytes) else str(x) for x in fh["model_labels"][()]]
        samples = np.asarray(fh["flat_samples"][()], float)
    return samples, labels


def load_pantheon(path, z_min=SN_Z_MIN):
    """(z, mu, mu_err) of the Pantheon+ SNe with z > ``z_min``: a Pantheon+SH0ES.dat file
    (zHD, MU_SH0ES, MU_SH0ES_ERR_DIAG) or a CSV with columns z, mu, mu_err."""
    df = pd.read_csv(path, sep=r"\s+") if str(path).endswith(".dat") else pd.read_csv(path)
    if {"zHD", "MU_SH0ES", "MU_SH0ES_ERR_DIAG"}.issubset(df.columns):
        z, mu, err = df["zHD"], df["MU_SH0ES"], df["MU_SH0ES_ERR_DIAG"]
    else:
        z, mu, err = df["z"], df["mu"], df["mu_err"]
    z, mu, err = (np.asarray(a, float) for a in (z, mu, err))
    keep = z > z_min
    return z[keep], mu[keep], err[keep]


def infer_cosmo_model(labels):
    if "wa" in labels:
        return "Flatw0waCDM"
    if "w0" in labels:
        return "FlatwCDM"
    return "FlatLambdaCDM"


def _pick_column(df, explicit, candidates, what):
    if explicit is not None:
        return explicit
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"no {what} column: expected one of {candidates}")


# ----------------------------------------------------------------------------- helpers

def _flat_lcdm_mu(z, h0, om0):
    return FlatLambdaCDM(H0=h0, Om0=om0).distmod(np.asarray(z, float)).value


def _cosmo_columns(samples, labels, cosmo_model):
    """Om0, H0, w0, wa columns for the chosen model (H0 = 70 and LCDM values where absent)."""
    n = len(samples)
    col = lambda k, default: samples[:, labels.index(k)] if k in labels else np.full(n, default)  # noqa: E731
    if "Om0" not in labels:
        raise KeyError("posterior has no Om0 column")
    w0 = col("w0", -1.0) if cosmo_model != "FlatLambdaCDM" else np.full(n, -1.0)
    wa = col("wa", 0.0) if cosmo_model == "Flatw0waCDM" else np.zeros(n)
    return col("Om0", np.nan), col("H0", 70.0), w0, wa


def _placed_model_mu(zg, z_fit, mu_fit, om0, h0, w0, wa):
    """Model distance modulus on ``zg`` shifted onto the AGN by the median offset of the fit sample."""
    c = Flatw0waCDM(H0=h0, Om0=om0, w0=w0, wa=wa)
    return c.distmod(zg).value + np.median(mu_fit - c.distmod(z_fit).value)


def _sn_binned(z, mu, err, edges, mu_ref_of_z, min_count=3):
    """Inverse-variance weighted means of the SNe in ``edges``: columns z, mu, resid, err, n."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (z >= lo) & (z < hi)
        if k.sum() < min_count:
            continue
        w = 1.0 / err[k] ** 2
        r = mu[k] - mu_ref_of_z(z[k])
        rows.append((np.sum(w * z[k]) / w.sum(), np.sum(w * mu[k]) / w.sum(), np.sum(w * r) / w.sum(),
                     1.0 / np.sqrt(w.sum()), int(k.sum())))
    return np.array(rows, float).reshape(-1, 5)


def _draw_residual_bins(axr, z, r, s, *, marker, ylim, errorbar_kw, color):
    """Bins with |r| <= ylim as error bars; the others as an arrow at the edge with their value.
    Returns the number of off-scale bins."""
    z, r, s = (np.asarray(a, float) for a in (z, r, s))
    if not len(z):
        return 0
    inr = np.abs(r) <= ylim
    if inr.any():
        axr.errorbar(z[inr], r[inr], yerr=s[inr], fmt=marker, **errorbar_kw)
    for zb, rb in zip(z[~inr], r[~inr]):
        edge = ylim * np.sign(rb)
        axr.annotate(f"{rb:+.2f}", xy=(zb, edge), xytext=(zb, edge - 0.22 * np.sign(rb)), fontsize=9, ha="left",
                     va="center", color=color, arrowprops=dict(arrowstyle="->", color=color, lw=1.2), zorder=16)
    return int((~inr).sum())


def _add_title_line(fig, label):
    """One bold line at the top left, above everything drawn so far (legend included)."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())  # inches
    w_in, h_in = fig.get_size_inches()
    size = min(13.0, 1.55 * bb.width * 72.0 / max(len(label), 1))
    fig.text(bb.x0 / w_in + 0.01, bb.y1 / h_in + 0.01, label, weight="bold", size=size, ha="left", va="bottom",
             family="DejaVu Sans")


# ----------------------------------------------------------------------------- figure

def hubble_diagram_paper(
    out_path,
    residuals,
    samples,
    labels,
    *,
    label,
    cosmo_model=None,
    sn=None,
    with_sn=False,
    resid_ref="sn",
    fit_label=None,
    z_range=FIT_Z_RANGE,
    mu_col=None,
    err_col=None,
    n_draws=300,
    seed=0,
):
    """Write the paper-style Hubble diagram to ``out_path`` (PDF) and return a summary dict.

    Parameters
    ----------
    residuals : DataFrame of the per-object EIV products (``eiv_hubble_residuals.csv``):
        ``z``, ``is_fit_selection`` (optional, default all True), the distance modulus
        (``mu_obj``, or ``mu_obj_debiased`` in older products) and its error
        (``mu_obj_err``, or ``err_total``); ``mu_col`` / ``err_col`` override the choice.
        Rows with non-finite values are left out.
    samples, labels : posterior samples (n_samples x n_params) and their parameter names
        (``Om0`` required; ``H0``, ``w0``, ``wa`` used when present).
    label : the bold title line (top left).
    cosmo_model : 'FlatLambdaCDM', 'FlatwCDM' or 'Flatw0waCDM'; default from the labels.
    sn : optional (z, mu, mu_err) of the Pantheon+ SNe; sets the AGN zero point and, with
        ``with_sn=True``, is drawn (faint points and binned squares).
    resid_ref : 'sn' (Pantheon+ line) or 'model' (fitted model) as the residual-panel zero.
    fit_label : text in the model legend entry, default 'joint fit' with SNe, else 'AGN fit'.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    if resid_ref not in ("sn", "model"):
        raise ValueError("resid_ref must be 'sn' or 'model'")
    if with_sn and sn is None:
        raise ValueError("with_sn=True needs the SN arrays (sn=(z, mu, mu_err))")
    labels = [str(x) for x in labels]
    samples = np.asarray(samples, float)
    cosmo_model = cosmo_model or infer_cosmo_model(labels)
    if cosmo_model not in COSMO_MODELS:
        raise ValueError(f"cosmo_model must be one of {COSMO_MODELS}")
    fit_label = fit_label or ("joint fit" if with_sn else "AGN fit")
    model_label = f"{_MODEL_TEXT[cosmo_model]} model ({fit_label})"

    # --- AGN
    mu_col = _pick_column(residuals, mu_col, MU_COLUMNS, "distance-modulus")
    err_col = _pick_column(residuals, err_col, ERR_COLUMNS, "distance-modulus error")
    z = residuals["z"].to_numpy(float)
    mu = residuals[mu_col].to_numpy(float)
    e = residuals[err_col].to_numpy(float)
    fit = (residuals["is_fit_selection"].astype(bool).to_numpy() if "is_fit_selection" in residuals
           else np.ones(len(z), bool))
    good = np.isfinite(z) & np.isfinite(mu) & np.isfinite(e) & (e > 0)
    z, mu, e, fit = z[good], mu[good], e[good], fit[good]
    if fit.sum() < 3:
        raise ValueError("fewer than three fit-selection objects with a finite distance modulus")

    # --- zero point: AGN onto the SN scale through the Pantheon+ line
    if sn is not None:
        zs, ms, es = (np.asarray(a, float) for a in sn)
        d_sn = float(np.median(ms - _flat_lcdm_mu(zs, *SN_LINE)))
        shift = d_sn - float(np.median(mu[fit] - _flat_lcdm_mu(z[fit], *SN_LINE)))
    else:
        zs = ms = es = None
        shift = 0.0
        d_sn = float(np.median(mu[fit] - _flat_lcdm_mu(z[fit], *SN_LINE)))
    mu = mu + shift

    # --- curves
    zg = np.linspace(0.001, 4.0, 600)
    om_s, h0_s, w0_s, wa_s = _cosmo_columns(samples, labels, cosmo_model)
    mu_mod = _placed_model_mu(zg, z[fit], mu[fit], float(np.median(om_s)), float(np.median(h0_s)),
                              float(np.median(w0_s)), float(np.median(wa_s)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(om_s), min(n_draws, len(om_s)), replace=False)
    draws = np.array([_placed_model_mu(zg, z[fit], mu[fit], om_s[i], h0_s[i], w0_s[i], wa_s[i]) for i in idx])
    m16, m84 = np.percentile(draws, [16, 84], axis=0)
    mu_planck = Planck18.distmod(zg).value
    mu_snline = _flat_lcdm_mu(zg, *SN_LINE) + d_sn
    mu_ref = mu_snline if resid_ref == "sn" else mu_mod
    ref_of_z = lambda zz: np.interp(zz, zg, mu_ref)  # noqa: E731

    # --- binned AGN (main, residual, inset) and SNe
    bin_kw = dict(min_count=3, center="mid", fit_membership_mask=fit, drop_lowest_out_of_range_bin=True)
    bins = _hubble_linear_bin_edges(z, z_range)
    (zi, mi, si, _), (zo, mo, so, _) = _range_partitioned_weighted_bin_stats(z, mu, e, bins, z_range, **bin_kw)
    resid = mu - ref_of_z(z)
    (rzi, rmi, rsi, _), (rzo, rmo, rso, _) = _range_partitioned_weighted_bin_stats(z, resid, e, bins, z_range, **bin_kw)
    (lzi, lmi, lsi, _), _ = _range_partitioned_weighted_bin_stats(z, mu, e, INSET_AGN_BIN_EDGES, z_range,
                                                                  fit_membership_mask=fit)
    snb = _sn_binned(zs, ms, es, SN_BIN_EDGES, ref_of_z) if with_sn else np.empty((0, 5))

    with plt.style.context(STYLE_FILE):
        fig = plt.figure(figsize=(9, 7))
        gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[3, 1], hspace=0.06)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharex=ax)
        ax.set_ylim(26, 51)
        ax.set_xlim(-0.2, float(np.max(z)) + 0.3)
        ins = inset_axes(ax, width="40%", height="40%", loc="lower right", borderpad=1.5)
        for a, small in ((ax, False), (ins, True)):
            a.errorbar(z[fit], mu[fit], yerr=e[fit], fmt="o", ms=1.5 if small else 2.5, color=GRAY, alpha=0.35,
                       ecolor=(0.2, 0.2, 0.2, 0.1), elinewidth=0.8, zorder=0)
            if (~fit).any():
                a.errorbar(z[~fit], mu[~fit], yerr=e[~fit], fmt="D", ms=2 if small else 3, color=GREEN, alpha=0.6,
                           ecolor=GREEN, elinewidth=0.6, zorder=0)
            if with_sn:
                a.errorbar(zs, ms, yerr=es, fmt="s", ms=2, color=SN_BLUE, ls="none", lw=0.8, alpha=0.35, zorder=1)
            a.plot(zg, mu_mod, color=MODEL_MAGENTA, lw=1.4 if small else 2.4, zorder=5)
            a.fill_between(zg, m16, m84, color=MODEL_MAGENTA, alpha=0.25, zorder=4)
            a.plot(zg, mu_snline, color=SN_LINE_BLUE, ls=":", lw=1.2 if small else 1.8, zorder=6)
            a.plot(zg, mu_planck, color=PLANCK_YELLOW, ls="--", lw=1.2 if small else 1.8, zorder=5)
            if with_sn and len(snb):
                a.errorbar(snb[:, 0], snb[:, 1], yerr=snb[:, 3], fmt="s", ms=4 if small else 6, mfc=SN_BLUE, mec="k",
                           mew=0.8, ecolor=SN_BLUE, elinewidth=2.0, capsize=3.0, zorder=13)
        binned_kw = dict(ms=6, color=RED, ecolor=RED, elinewidth=2.2, capsize=3.5, zorder=14)
        ax.errorbar(zi, mi, yerr=si, fmt="o", **binned_kw)
        if len(zo):
            ax.errorbar(zo, mo, yerr=so, fmt="D", **binned_kw)
        ins.errorbar(lzi, lmi, yerr=lsi, fmt="o", **{**binned_kw, "ms": 4})
        ins.set_xscale("log")
        ins.set_xlim(0.02, 5.2)
        ins.set_ylim(32, 51)
        ins.set_xlabel(r"$z$", fontsize=12, labelpad=-10)
        ins.set_ylabel(r"$\mu$ (mag)", fontsize=12)
        ins.tick_params(axis="both", which="major", labelsize=10)
        ax.set_ylabel(r"$\mu$ (mag)")
        plt.setp(ax.get_xticklabels(), visible=False)

        # legend above the main panel, rows of three, opaque handles
        line = lambda **kw: Line2D([], [], **kw)  # noqa: E731
        model_h = (line(color=MODEL_MAGENTA, lw=2.4), model_label)
        lines_h = [(line(color=SN_LINE_BLUE, ls=":", lw=1.8), SN_LINE_LABEL),
                   (line(color=PLANCK_YELLOW, ls="--", lw=1.8), PLANCK_LABEL)]
        agn_h = [(line(marker="o", ls="none", ms=6, color=GRAY), "AGN"),
                 (line(marker="o", ls="none", ms=7, color=RED), "AGN (z-binned)")]
        if with_sn:  # entry order of the two source figures
            entries = [model_h, *lines_h, *agn_h,
                       (line(marker="s", ls="none", ms=5, color=SN_BLUE, alpha=0.5), "SN Ia"),
                       (line(marker="s", ls="none", ms=7, mfc=SN_BLUE, mec="k", mew=0.8), "SN Ia (z-binned)")]
        else:
            entries = [model_h, *agn_h, *lines_h]
        ax.legend(*zip(*entries), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                  handlelength=3.0, fontsize=12, handletextpad=0.4, columnspacing=1.6)

        # residual panel
        axr.plot(zg, mu_mod - mu_ref, color=MODEL_MAGENTA, lw=3.0 if resid_ref == "model" else 2.2, zorder=3)
        axr.plot(zg, mu_planck - mu_ref, color=PLANCK_YELLOW, ls="--", lw=2.2, zorder=2)
        axr.plot(zg, mu_snline - mu_ref, color=SN_LINE_BLUE, ls=":", lw=2.2, zorder=4)
        n_off = 0
        if with_sn and len(snb):
            n_off += _draw_residual_bins(axr, snb[:, 0], snb[:, 2], snb[:, 3], marker="s", ylim=RESID_YLIM, color=SN_BLUE,
                                         errorbar_kw=dict(ms=5, mfc=SN_BLUE, mec="k", mew=0.8, ecolor=SN_BLUE,
                                                          elinewidth=1.8, capsize=2.5, zorder=14))
        agn_kw = dict(ms=6, mfc=RED, mec="none", ecolor=RED, elinewidth=2.0, capsize=3.0, zorder=15)
        n_off += _draw_residual_bins(axr, rzi, rmi, rsi, marker="o", ylim=RESID_YLIM, color=RED, errorbar_kw=agn_kw)
        n_off += _draw_residual_bins(axr, rzo, rmo, rso, marker="D", ylim=RESID_YLIM, color=RED, errorbar_kw=agn_kw)
        axr.set_ylim(-RESID_YLIM, RESID_YLIM)
        axr.set_ylabel(r"$\Delta\mu$ (mag)")
        axr.set_xlabel(r"$z$")

        _add_title_line(fig, label)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    return {"out_path": str(out_path), "cosmo_model": cosmo_model, "resid_ref": resid_ref, "n_fit": int(fit.sum()),
            "n_out_of_fit": int((~fit).sum()), "agn_shift": shift, "n_off_scale_bins": n_off,
            "agn_binned_z": np.asarray(rzi), "agn_binned_resid": np.asarray(rmi), "sn_binned": snb}


# ----------------------------------------------------------------------------- command line

def _default_pantheon_path():
    from qvc.hubble.hubble_utils import resolve_qvc_data_path

    try:
        return resolve_qvc_data_path("data/Pantheon+SH0ES.dat")
    except FileNotFoundError:
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description="Paper-style Hubble diagram from the EIV per-object distance products.")
    p.add_argument("--residuals", required=True, help="per-object products CSV (eiv_hubble_residuals.csv)")
    p.add_argument("--posterior", required=True, help="posterior: pipeline .h5 (flat_samples, model_labels) or .npz (post, labels)")
    p.add_argument("--out", required=True, help="output PDF")
    p.add_argument("--label", required=True, help="bold title line at the top left")
    p.add_argument("--with-sn", action="store_true", help="draw the Pantheon+ SNe (points and binned squares)")
    p.add_argument("--resid-ref", choices=("sn", "model"), default="sn", help="residual-panel reference (default sn)")
    p.add_argument("--cosmo-model", choices=COSMO_MODELS, default=None, help="default: from the posterior labels")
    p.add_argument("--fit-label", default=None, help="text in the model legend entry (default: joint fit / AGN fit)")
    p.add_argument("--pantheon", default=None,
                   help="Pantheon+SH0ES.dat or CSV (z, mu, mu_err); default: the repository data file if present")
    a = p.parse_args(argv)

    pantheon = a.pantheon or _default_pantheon_path()
    if a.with_sn and pantheon is None:
        p.error("--with-sn needs the Pantheon+ data (--pantheon)")
    samples, labels = load_posterior(a.posterior)
    info = hubble_diagram_paper(a.out, pd.read_csv(a.residuals), samples, labels, label=a.label,
                                cosmo_model=a.cosmo_model, sn=load_pantheon(pantheon) if pantheon else None,
                                with_sn=a.with_sn, resid_ref=a.resid_ref, fit_label=a.fit_label)
    print(f"wrote {info['out_path']} | {info['cosmo_model']} | resid ref {info['resid_ref']} | "
          f"N fit {info['n_fit']} | AGN shift {info['agn_shift']:+.4f} | off-scale bins {info['n_off_scale_bins']}")
    return info


if __name__ == "__main__":
    main()
