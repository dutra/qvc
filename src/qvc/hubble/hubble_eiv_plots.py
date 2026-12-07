"""Hubble-diagram products of the latent-lf errors-in-variables model.

Everything here is computed from the latent-lf model itself (the forward
likelihood's completeness-map debiasing has no meaning in that mode):

* per object, at the posterior-median parameters, the model estimate of its
  distance modulus: the mean (error bar: half the 16-84% range) of its own
  likelihood p(x_i | m_i, z_i; mu) as a function of mu under a flat prior
  (hubble_eiv_lf.eiv_object_distance).  It uses Sigma, the light-curve
  covariance C_i and the parent LF exactly as the likelihood does and does
  not use the fitted cosmology.  The direct inversion m - M_pred is not used
  in the Hubble diagram;
* residuals mu_obj - mu(z; posterior median) and mu_obj - mu_SN(z), binned in
  redshift as inverse-variance weighted means (w = 1 / mu_obj_err^2);
* the luminosity predicted from the variability alone, p(L | x_i, z_i, in sample)
  (hubble_eiv_lf.eiv_luminosity_from_variability, at the posterior-median
  parameters), the x axis of the L2500 figure, with E[L | m, z] (posterior
  median over at most ``max_draws`` evenly spaced draws) on the y axis;
* the fitted relation evaluated at the measured variability, M_relation =
  M0 + alpha s_obs + beta t_obs (posterior-median parameters).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, FlatwCDM

from qvc.hubble.hubble_eiv_lf import (
    EIV_LNPSI_COL,
    build_eiv_lf_table,
    eiv_distance_terms,
    eiv_lf_conditional,
    eiv_luminosity_from_variability,
    eiv_object_distance,
    _eiv_inputs,
)
from qvc.hubble.hubble_utils import convert_M2500_to_logL2500

# Supernova reference cosmology for the 'vs SN' residuals and curves: the published Pantheon+ flat LCDM
# result (Brout et al. 2022, ApJ 938, 110, Table 3: H0 = 73.6 km/s/Mpc, Om0 = 0.334).
SN_REFERENCE_H0 = 73.6
SN_REFERENCE_OM0 = 0.334
EIV_Z_EDGES = (0.44, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.3, 2.6, 3.16)
EIV_RESIDUAL_COLUMN_DOCS = {
    "mu_model_median": "posterior median of the model distance modulus mu(z; theta)",
    "mu_obj": "model estimate of the object's distance modulus: mean of its likelihood p(x | m, z; mu) in mu, flat prior, posterior-median nuisance parameters (no cosmology used)",
    "mu_obj_err": "half the 16-84% range of that likelihood; error bars and inverse-variance weights",
    "mu_obj_sd": "standard deviation of that likelihood",
    "mu_obj_edge_mass": "likelihood mass at the edges of the search window; mu_obj, mu_obj_err and mu_obj_sd are NaN above 1e-3 (almost no information in the variability)",
    "resid": "mu_obj - mu_model_median",
    "resid_vs_sn": "mu_obj - mu_SN(z), mu_SN from the published Pantheon+ flat LCDM (Brout et al. 2022: H0=73.6, Om0=0.334; no offset removed)",
    "L_hat_median": "posterior median of E[L | m, z, theta] (luminosity from the magnitude; y axis of the L2500 figure)",
    "sd_L_given_m": "sd(L | m, z) with the full magnitude variance (sigma_M, e_m, lensing, redshift error)",
    "sd_L_given_m_meas": "sd(L | m, z) with sigma_M = 0 (e_m, lensing, redshift error only)",
    "L_from_variability": "mean of p(L | x_obs, z, in sample): absolute magnitude predicted from the variability alone (posterior-median parameters; luminosity prior = the fit sample's p(L | m_j, z_j) near z, own object left out); x axis of the L2500 figure",
    "sd_L_from_variability": "standard deviation of p(L | x_obs, z, in sample)",
    "M_relation": "M0 + alpha s_obs + beta t_obs at the posterior-median parameters: the fitted relation evaluated at the measured variability; unbiased against the true magnitude (E[M_relation | true M] = true M), not a per-object luminosity estimate",
    "M_relation_err_lc": "light-curve error of M_relation, sqrt(alpha^2 C_ss + beta^2 C_tt + 2 alpha beta C_st) (intrinsic scatter not included)",
}
_EIV_OBJECT_INPUTS = ("z", "apparent_mag_2500", "apparent_mag_2500_err", "completeness_m_2500", "log_sigma_uv", "log_tau_uv_rf",
                      "log_sigma_uv_std_psd", "log_tau_uv_rf_std_psd", "log_sigma_uv_log_tau_uv_rf_cov_psd")
EIV_L2500_FILENAME = "l2500_eiv.pdf"
EIV_HUBBLE_FILENAME = "hubble_diagram_eiv"
STYLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.mplstyle")


def _cosmology(cosmo_model, params):
    if cosmo_model == "FlatLambdaCDM":
        return FlatLambdaCDM(H0=params["H0"], Om0=params["Om0"])
    if cosmo_model == "FlatwCDM":
        return FlatwCDM(H0=params["H0"], Om0=params["Om0"], w0=params["w0"])
    if cosmo_model == "Flatw0waCDM":
        return Flatw0waCDM(H0=params["H0"], Om0=params["Om0"], w0=params["w0"], wa=params["wa"])
    raise ValueError(f"Unsupported cosmology for EIV plots: {cosmo_model!r}")


def _evenly_spaced(n, max_draws):
    if n <= max_draws:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, int(max_draws)).round().astype(int))


def eiv_posterior_hubble_products(
    flat_samples,
    model_labels,
    hyper_samples,
    hyper_labels,
    agn_data,
    *,
    cosmo_model,
    pivots,
    max_draws=500,
    lf_model=None,
    population_mask=None,
):
    """Per-object EIV Hubble-diagram and L2500 quantities.

    ``flat_samples``/``model_labels`` are the standard columns and
    ``hyper_samples``/``hyper_labels`` the latent-lf hyperparameters of the
    same equal-weight posterior rows.  ``agn_data`` is a dict (or DataFrame)
    with the likelihood columns for the objects to plot.  ``population_mask``
    marks the sample whose luminosities form the prior of the luminosity
    predicted from the variability (default: the ``is_fit_selection`` column
    if present, else all objects).
    """
    flat_samples = np.asarray(flat_samples, dtype=float)
    hyper_samples = np.asarray(hyper_samples, dtype=float)
    if flat_samples.shape[0] != hyper_samples.shape[0]:
        raise ValueError("Standard and EIV hyperparameter samples must have the same rows.")
    labels = list(model_labels) + list(hyper_labels)
    samples = np.column_stack([flat_samples, hyper_samples])
    data = {k: np.asarray(agn_data[k]) for k in agn_data.keys()} if isinstance(agn_data, pd.DataFrame) else dict(agn_data)
    if EIV_LNPSI_COL not in data:
        kwargs = {} if lf_model is None else {"lf_model": lf_model}
        data.update(build_eiv_lf_table(np.asarray(data["z"], dtype=float), **kwargs))
    # objects without finite likelihood inputs get NaN products
    n_all = np.asarray(data["z"]).shape[0]
    valid = np.ones(n_all, dtype=bool)
    for col in _EIV_OBJECT_INPUTS:
        if col in data:
            valid &= np.isfinite(np.asarray(data[col], dtype=float))
    if population_mask is None:
        population_mask = data.get("is_fit_selection", np.ones(n_all, dtype=bool))
    pop = np.asarray(population_mask, dtype=bool)[valid]
    data = {k: (np.asarray(v)[valid] if np.ndim(v) >= 1 and np.shape(v)[0] == n_all and k != EIV_LNPSI_COL else v)
            for k, v in data.items()}
    z = np.asarray(data["z"], dtype=float)
    z_err = np.asarray(data["z_err"], dtype=float)
    keys = ("mu", "L_hat", "var_L_given_m", "var_L_given_m_meas")
    draws = {k: [] for k in keys}
    rows = _evenly_spaced(len(samples), max_draws)
    for row in rows:
        params = dict(zip(labels, samples[row]))
        mu, sl, sz = eiv_distance_terms(z, z_err, _cosmology(cosmo_model, params))
        terms = {}
        for key, include in (("", True), ("_meas", False)):
            inputs = _eiv_inputs(params, data, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=pivots,
                                 include_sigma_m=include)
            _, det = eiv_lf_conditional(params, return_details=True, **inputs)
            terms["var_L_given_m" + key] = det["var_L_given_m"]
            if include:
                terms["L_hat"] = det["E_L_given_m"]
        draws["mu"].append(mu)
        for k in keys[1:]:
            draws[k].append(terms[k])
    med = {k: np.median(np.asarray(v), axis=0) for k, v in draws.items()}
    med_params = dict(zip(labels, np.median(samples, axis=0)))
    out = dict(
        n_draws=len(rows),
        z=z,
        mu_model_median=med["mu"],
        L_hat_median=med["L_hat"],
        sd_L_given_m=np.sqrt(med["var_L_given_m"]),
        sd_L_given_m_meas=np.sqrt(med["var_L_given_m_meas"]),
    )
    # per-object distance modulus at the posterior-median parameters (the grid is placed with the
    # posterior-median cosmology; the estimate does not depend on it)
    mu_ref, sl, sz = eiv_distance_terms(z, z_err, _cosmology(cosmo_model, med_params))
    dist = eiv_object_distance(med_params, data, mu_cosmo=mu_ref, sigma_lens=sl, sigma_mu_z=sz, pivots=pivots)
    out["mu_obj"] = dist["mu"]
    out["mu_obj_err"] = dist["err"]
    out["mu_obj_sd"] = dist["sd"]
    out["resid"] = dist["mu"] - med["mu"]
    sn = FlatLambdaCDM(H0=SN_REFERENCE_H0, Om0=SN_REFERENCE_OM0).distmod(z).value
    out["mu_sn"] = sn
    out["resid_vs_sn"] = dist["mu"] - sn
    pred = eiv_luminosity_from_variability(
        med_params,
        s_obs=np.asarray(data["log_sigma_uv"], dtype=float) - float(pivots[0]),
        t_obs=np.asarray(data["log_tau_uv_rf"], dtype=float) - float(pivots[1]),
        var_s=np.asarray(data["log_sigma_uv_std_psd"], dtype=float) ** 2,
        var_t=np.asarray(data["log_tau_uv_rf_std_psd"], dtype=float) ** 2,
        cov_st=np.asarray(data["log_sigma_uv_log_tau_uv_rf_cov_psd"], dtype=float),
        z=z,
        pop_z=z[pop],
        pop_L_mean=med["L_hat"][pop],
        pop_L_sd=np.sqrt(med["var_L_given_m"][pop]),
        self_index=np.where(pop, np.cumsum(pop) - 1, -1),
    )
    out["L_from_variability"] = pred["mean"]
    out["sd_L_from_variability"] = pred["sd"]
    a, b = float(med_params["alpha_agn"]), float(med_params["beta_agn"])
    s_obs = np.asarray(data["log_sigma_uv"], dtype=float) - float(pivots[0])
    t_obs = np.asarray(data["log_tau_uv_rf"], dtype=float) - float(pivots[1])
    out["M_relation"] = float(med_params["M0_agn"]) + a * s_obs + b * t_obs
    out["M_relation_err_lc"] = np.sqrt(a * a * np.asarray(data["log_sigma_uv_std_psd"], dtype=float) ** 2
                                       + b * b * np.asarray(data["log_tau_uv_rf_std_psd"], dtype=float) ** 2
                                       + 2 * a * b * np.asarray(data["log_sigma_uv_log_tau_uv_rf_cov_psd"], dtype=float))
    out["mu_obj_edge_mass"] = dist["edge_mass"]
    for key, value in list(out.items()):
        if isinstance(value, np.ndarray) and value.shape == (z.size,):
            full = np.full(n_all, np.nan)
            full[valid] = value
            out[key] = full
    out["n_without_inputs"] = int((~valid).sum())
    out["median_params"] = med_params
    out["pivots"] = (float(pivots[0]), float(pivots[1]))
    out["model_curve"] = lambda zz: _cosmology(cosmo_model, med_params).distmod(np.asarray(zz)).value
    return out


def binned_residual_table(z, resid, err, *, edges=EIV_Z_EDGES, n_boot=1000, seed=12345):
    """Per-bin median and inverse-variance mean with analytic and bootstrap errors."""
    rng = np.random.default_rng(seed)
    z = np.asarray(z, dtype=float)
    resid = np.asarray(resid, dtype=float)
    err = np.asarray(err, dtype=float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = np.flatnonzero((z >= lo) & (z < hi) & np.isfinite(resid) & np.isfinite(err))
        n = sel.size
        if n < 5:
            continue
        r, e = resid[sel], err[sel]
        w = 1.0 / e**2
        wmean = np.sum(w * r) / np.sum(w)
        boot_med = np.empty(n_boot)
        boot_wm = np.empty(n_boot)
        for b in range(n_boot):
            j = rng.integers(0, n, n)
            boot_med[b] = np.median(r[j])
            boot_wm[b] = np.sum(w[j] * r[j]) / np.sum(w[j])
        rows.append(dict(
            z_lo=lo, z_hi=hi, z_median=float(np.median(z[sel])), n=n,
            median=float(np.median(r)), median_err=float(1.2533 * np.std(r, ddof=1) / np.sqrt(n)),
            median_err_boot=float(np.std(boot_med, ddof=1)),
            wmean=float(wmean), wmean_err=float(1.0 / np.sqrt(np.sum(w))),
            wmean_err_boot=float(np.std(boot_wm, ddof=1)),
            chi2_red_in_bin=float(np.sum(((r - wmean) / e) ** 2) / max(n - 1, 1)),
        ))
    return pd.DataFrame(rows)


def residual_step(z, resid, *, n_boot=1000, seed=7):
    """Median(z >= 2) - median(z < 1.5) with a bootstrap error."""
    rng = np.random.default_rng(seed)
    z = np.asarray(z, dtype=float)
    resid = np.asarray(resid, dtype=float)
    hi = np.flatnonzero(z >= 2.0)
    lo = np.flatnonzero(z < 1.5)
    value = np.median(resid[hi]) - np.median(resid[lo])
    boots = [np.median(resid[rng.choice(hi, hi.size)]) - np.median(resid[rng.choice(lo, lo.size)]) for _ in range(n_boot)]
    return float(value), float(np.std(boots, ddof=1))


def write_eiv_hubble_products(products, df_meta, fit_mask, plot_path, *, n_params, label="EIV latent-lf",
                              shift_to_agn_scale=True, sn_points=None):
    """Residual CSV, binned tables, summary, the Hubble diagram and the L2500 figure.

    The Hubble-diagram points are the per-object model distance moduli
    ``mu_obj`` with error bars ``mu_obj_err``; binned points are inverse-variance
    weighted means (w = 1 / mu_obj_err^2, error 1 / sqrt(sum w)).
    ``shift_to_agn_scale=True`` (AGN-only fits, where M0 is degenerate with H0)
    shifts the SN and model curves to the AGN median.  For joint SN + AGN fits
    use ``False``: the curves are drawn as fitted (joint posterior-median
    cosmology and the published Pantheon+ flat LCDM reference) and the AGN median offset is reported.
    ``sn_points`` = (z, mu, err) draws the supernovae in the top panel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plot_path, exist_ok=True)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    z = products["z"]
    cols = list(EIV_RESIDUAL_COLUMN_DOCS)
    df = pd.DataFrame({"object_id": np.asarray(df_meta["object_id"]).astype(str), "is_fit_selection": fit_mask, "z": z,
                       "apparent_mag_2500": np.asarray(df_meta["apparent_mag_2500"], dtype=float)})
    for c in cols:
        df[c] = products[c]
    csv_path = os.path.join(plot_path, "eiv_hubble_residuals.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(plot_path, "eiv_hubble_residuals_columns.txt"), "w") as fh:
        fh.write(f"Columns of eiv_hubble_residuals.csv ({label}; posterior medians over {products['n_draws']} draws "
                 "where a column says so, otherwise at the posterior-median parameters)\n")
        for c in cols:
            fh.write(f"{c}: {EIV_RESIDUAL_COLUMN_DOCS[c]}\n")

    # objects without a distance estimate (non-finite inputs, or no information in x: edge mass > 1e-3)
    # are left out of the figure, the binned means and all summary numbers
    use = fit_mask & np.isfinite(products["mu_obj"]) & np.isfinite(products["mu_obj_err"]) & np.isfinite(products["resid"])
    zf = z[use]
    err = products["mu_obj_err"][use]
    r_model = products["resid"][use]
    r_sn = products["resid_vs_sn"][use]
    w = 1.0 / err**2
    summary = {"n_fit": int(fit_mask.sum()), "n_with_distance": int(use.sum()),
               "n_fit_without_distance": int(fit_mask.sum() - use.sum()), "n_draws": products["n_draws"],
               "median_mu_obj_err": float(np.median(err)),
               "sd_resid": float(np.std(r_model)),
               "agn_median_offset_vs_sn_reference": float(np.median(r_sn)),
               "agn_wmean_offset_vs_sn_reference": float(np.sum(w * r_sn) / np.sum(w)),
               "agn_wmean_offset_vs_model": float(np.sum(w * r_model) / np.sum(w)),
               "curves_shifted_to_agn_scale": bool(shift_to_agn_scale)}
    dof = max(r_model.size - int(n_params), 1)
    summary["chi2_red_resid"] = float(np.sum((r_model / err) ** 2) / dof)
    summary["step_vs_model"] = residual_step(zf, r_model)
    summary["step_vs_sn"] = residual_step(zf, r_sn)
    t_model = binned_residual_table(zf, r_model, err)
    offset_sn = summary["agn_wmean_offset_vs_sn_reference"]
    t_sn = binned_residual_table(zf, r_sn - offset_sn, err)
    t_model.insert(0, "residual", "model distance modulus vs AGN posterior model")
    t_sn.insert(0, "residual", "model distance modulus vs Pantheon+ flat LCDM reference (overall weighted mean removed)")
    pd.concat([t_model, t_sn]).to_csv(os.path.join(plot_path, "eiv_hubble_binned_residuals.csv"), index=False)

    model_curve = products["model_curve"]
    om = products["median_params"].get("Om0", np.nan)
    h0 = products["median_params"].get("H0", np.nan)
    zz = np.linspace(0.4, 3.2, 300)
    sn_curve = FlatLambdaCDM(H0=SN_REFERENCE_H0, Om0=SN_REFERENCE_OM0).distmod(zz).value
    mu_obj = products["mu_obj"][use]
    offset = offset_sn if shift_to_agn_scale else 0.0
    agn_curve = model_curve(zz)
    agn_offset = summary["agn_wmean_offset_vs_model"] if shift_to_agn_scale else 0.0
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 10), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1], hspace=0.06))
    ax[0].errorbar(zf, mu_obj, yerr=err, fmt="none", ecolor="0.75", alpha=0.25, lw=0.5, zorder=1)
    ax[0].plot(zf, mu_obj, ".", ms=2, color="0.55", alpha=0.5, zorder=2, label="AGN (model distance modulus)")
    if sn_points is not None:
        zs, mus, es = (np.asarray(v, dtype=float) for v in sn_points)
        ax[0].errorbar(zs, mus, yerr=es, fmt="none", ecolor="#eda100", alpha=0.3, lw=0.5, zorder=1)
        ax[0].plot(zs, mus, ".", ms=2.5, color="#eda100", zorder=3, label="SNe Ia (m_b_corr - M0_sn, joint median)")
    shift_note = " (shifted to AGN scale)" if shift_to_agn_scale else " (H0=%.1f, as published)" % SN_REFERENCE_H0
    ax[0].plot(zz, sn_curve + offset, "-", color="#e34948", lw=2,
               label=r"Pantheon+ (Brout+22): flat $\Lambda$CDM, $\Omega_m$=%.3f%s" % (SN_REFERENCE_OM0, shift_note))
    ax[0].plot(zz, agn_curve + agn_offset, "--", color="#2a78d6", lw=2,
               label=r"%s posterior median, $\Omega_m$=%.3f, $H_0$=%.1f" % ("EIV" if shift_to_agn_scale else "joint EIV", om, h0))
    zmed = t_sn["z_median"].to_numpy()
    sn_at = FlatLambdaCDM(H0=SN_REFERENCE_H0, Om0=SN_REFERENCE_OM0).distmod(zmed).value
    ax[0].errorbar(zmed, t_sn["wmean"].to_numpy() + offset + sn_at, yerr=t_sn["wmean_err"].to_numpy(), fmt="o", color="k", ms=5,
                   capsize=2, label="AGN, inverse-variance mean in redshift bins", zorder=5)
    ax[0].set_ylabel(r"distance modulus $\mu$ (%s)" % ("AGN scale" if shift_to_agn_scale else "as fitted"))
    ylo = np.percentile(mu_obj, 0.5) - 0.5
    if sn_points is not None:
        ylo = min(ylo, float(np.min(sn_points[1])) - 0.5)
    ax[0].set_ylim(ylo, np.percentile(mu_obj, 99.5) + 0.5)
    if sn_points is not None:
        ax[0].set_xscale("log")
    ax[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    ax[0].set_title(f"{label}: model distance modulus per AGN (N={use.sum()})", fontsize=10)
    ax[1].axhline(0, color="#e34948", lw=1.5)
    ax[1].plot(zz, agn_curve + agn_offset - sn_curve - offset, "--", color="#2a78d6", lw=2)
    ax[1].errorbar(zmed, t_sn["wmean"], yerr=t_sn["wmean_err"], fmt="o", color="k", ms=5, capsize=2)
    ax[1].set_ylabel(r"$\mu_{\rm AGN}-\mu_{\rm SN}$ (mean removed)", fontsize=8.5)
    if not shift_to_agn_scale:
        ax[1].text(0.02, 0.88, "AGN weighted-mean offset vs Pantheon+ reference (removed here): %+.3f mag" % offset_sn,
                   transform=ax[1].transAxes, fontsize=8)
    ax[1].text(0.02, 0.06, "step med(z>=2) - med(z<1.5) = %+.3f +- %.3f mag" % summary["step_vs_sn"], transform=ax[1].transAxes, fontsize=8)
    ax[2].axhline(0, color="#2a78d6", lw=1.5, ls="--")
    ax[2].errorbar(t_model["z_median"], t_model["wmean"], yerr=t_model["wmean_err"], fmt="o", color="k", ms=5, capsize=2,
                   label="inverse-variance mean in redshift bins")
    ax[2].set_ylabel("residual vs AGN model (mag)", fontsize=8.5)
    ax[2].legend(fontsize=7.5, frameon=False, loc="lower left")
    ax[2].set_xlabel("redshift")
    for a in ax[1:]:
        lim = np.nanmax(np.abs(np.concatenate([t_sn["wmean"], t_model["wmean"]]))) + 0.25
        a.set_ylim(-max(lim, 0.4), max(lim, 0.4))
        a.grid(alpha=0.3)
    ax[0].grid(alpha=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(plot_path, f"{EIV_HUBBLE_FILENAME}.{ext}"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    l2500_fit = write_eiv_l2500_figure(products, fit_mask, plot_path,
                                       title=f"{label}: L2500 against the value predicted from variability")
    summary["l2500_binned_slope_vs_prediction"] = (l2500_fit["slope"], l2500_fit["slope_err"])
    summary["l2500_binned_offset_vs_prediction_dex"] = (l2500_fit["offset"], l2500_fit["offset_err"])
    pd.Series({k: (v if not isinstance(v, tuple) else "%.4f +- %.4f" % v) for k, v in summary.items()}).to_csv(
        os.path.join(plot_path, "eiv_hubble_summary.csv"), header=["value"])
    return csv_path, summary, (t_model, t_sn)


L2500_PREDICTED_XLABEL = r"$L_{2500\,\mathrm{\AA}}$ predicted from variability (erg s$^{-1}$)"
L2500_YLABEL = r"$L_{2500\,\mathrm{\AA}}$ (erg s$^{-1}$)"


def _kde_levels(Z, conf=(0.954, 0.683)):
    zs = np.sort(Z.ravel())
    cdf = np.cumsum(zs)
    cdf /= cdf[-1]
    return np.unique([zs[np.searchsorted(cdf, 1.0 - c)] for c in conf])


def binned_luminosity_line(x, y, *, n_bins=12, lo=2.5, hi=97.5, min_count=None):
    """Mean of y in equal-width bins of x and a weighted straight-line fit of those means.

    Bins span the ``lo``-``hi`` percentiles of x; bins with fewer than
    ``min_count`` objects (default min(50, max(5, N // 20))) are dropped.
    Errors are std / sqrt(n).  Returns (table, fit) with fit = dict(slope,
    slope_err, offset, offset_err, chi2, n_bins), offset = fitted y minus x at
    the median x (all in absolute magnitude or log luminosity, as given).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if min_count is None:
        min_count = min(50, max(5, x.size // 20))
    edges = np.linspace(*np.percentile(x, [lo, hi]), n_bins + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (x >= a) & (x < b)
        if k.sum() >= min_count:
            rows.append(dict(x_lo=a, x_hi=b, n=int(k.sum()), x_mean=float(x[k].mean()), y_mean=float(y[k].mean()),
                             y_mean_err=float(y[k].std(ddof=1) / np.sqrt(k.sum()))))
    table = pd.DataFrame(rows)
    fit = dict(slope=np.nan, slope_err=np.nan, offset=np.nan, offset_err=np.nan, chi2=np.nan, n_bins=len(table))
    if len(table) >= 3:
        xm = float(np.median(x))
        c, m, e = table["x_mean"].to_numpy(), table["y_mean"].to_numpy(), table["y_mean_err"].to_numpy()
        W = 1.0 / e**2
        A = np.vstack([np.ones_like(c), c - xm]).T
        cov = np.linalg.inv(A.T @ (A * W[:, None]))
        coef = cov @ (A.T @ (W * m))
        fit.update(slope=float(coef[1]), slope_err=float(np.sqrt(cov[1, 1])), offset=float(coef[0] - xm),
                   offset_err=float(np.sqrt(cov[0, 0])), chi2=float(np.sum(((m - A @ coef) / e) ** 2)))
    return table, fit


def plot_l2500_against_prediction(ax, M_pred_x, M_y, *, sd_x=None, err_y=None, xlabel=L2500_PREDICTED_XLABEL, lims=None):
    """Draw L2500 (y) against a prediction of L2500 (x): points, KDE contours, the 1:1 line (the model)
    and one median error bar in the lower right corner.

    Inputs are absolute magnitudes M_2500 (converted to erg/s here) with optional 1-sigma magnitude
    errors.  By default both axes share one range centered on the data.  Returns (binned table, line fit)
    of :func:`binned_luminosity_line` in log10 L2500 (the binned means are not drawn).
    """
    from scipy.stats import gaussian_kde

    lx = np.asarray(convert_M2500_to_logL2500(np.asarray(M_pred_x, dtype=float)))
    ly = np.asarray(convert_M2500_to_logL2500(np.asarray(M_y, dtype=float)))
    ax.scatter(10.0**lx, 10.0**ly, s=6, color=(0, 0, 0, 0.4), edgecolors="none", zorder=1, label="AGN", rasterized=True)
    if lx.size >= 20:
        kde = gaussian_kde(np.vstack([lx, ly]))
        qx, qy = np.quantile(lx, [0.01, 0.99]), np.quantile(ly, [0.01, 0.99])
        gx = np.linspace(qx[0] - 0.1 * np.ptp(qx), qx[1] + 0.1 * np.ptp(qx), 160)
        gy = np.linspace(qy[0] - 0.1 * np.ptp(qy), qy[1] + 0.1 * np.ptp(qy), 160)
        GX, GY = np.meshgrid(gx, gy)
        Z = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
        ax.contour(10.0**GX, 10.0**GY, Z, levels=_kde_levels(Z), colors="tab:blue", linewidths=(2.6, 3.2), zorder=4)
    table, fit = binned_luminosity_line(lx, ly)
    if lims is None:
        both = np.concatenate([lx, ly])
        lo, hi = np.percentile(both, [0.5, 99.5])
        center, half = 0.5 * (lo + hi), 0.5 * (hi - lo) + 1.2
        lims = (10.0 ** (center - half), 10.0 ** (center + half))
    ax.plot(lims, lims, color="m", lw=2, zorder=8, label="model")
    ex = 0.4 * float(np.nanmedian(sd_x)) if sd_x is not None else 0.0
    ey = 0.4 * float(np.nanmedian(err_y)) if err_y is not None else 0.0
    if ex > 0 or ey > 0:
        llo, lhi = np.log10(lims[0]), np.log10(lims[1])
        cx, cy = 10.0 ** (lhi - 0.11 * (lhi - llo)), 10.0 ** (llo + 0.11 * (lhi - llo))
        ax.errorbar([cx], [cy], xerr=[[cx - cx * 10.0**-ex], [cx * 10.0**ex - cx]], yerr=[[cy - cy * 10.0**-ey], [cy * 10.0**ey - cy]],
                    fmt="o", color="k", ms=4, elinewidth=1.2, capsize=3, zorder=12, label="median error")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(L2500_YLABEL, fontsize=14)
    return table, fit


def write_eiv_l2500_figure(products, fit_mask, plot_path, *, title):
    """L2500 figure of the latent-lf model: L2500 from the magnitude, E[L | m, z], against the
    luminosity predicted from the variability, E[L | x, z, in sample] (the only x axis: the direct
    inversion M_pred is diluted as a predictor of L).  Writes EIV_L2500_FILENAME and l2500_eiv_binned.csv;
    returns the line fit of the binned means.  Under the model the expected slope is about 1 against the
    true luminosity; against the plotted E[L | m, z] it is slightly below 1 when sigma_M (the scatter in M at
    fixed x) is large (about 0.99 on a mock with sigma_M = 0.3 mag), because E[L | m, z] is itself shrunk.
    Objects without a finite prediction or luminosity are left out."""
    import matplotlib
    import matplotlib.collections

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit_mask = np.asarray(fit_mask, dtype=bool)
    fit_mask = fit_mask & np.isfinite(products["L_from_variability"]) & np.isfinite(products["L_hat_median"])
    with plt.style.context(STYLE_FILE):
        fig, ax = plt.subplots(figsize=(8, 6))
        table, fit = plot_l2500_against_prediction(
            ax, products["L_from_variability"][fit_mask], products["L_hat_median"][fit_mask],
            sd_x=products["sd_L_from_variability"][fit_mask], err_y=products["sd_L_given_m_meas"][fit_mask])
        leg = ax.legend(loc="upper left")
        for h in leg.legend_handles:
            if isinstance(h, matplotlib.collections.PathCollection):
                h.set_sizes([30])  # AGN marker larger in the legend only
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        text = f"{title}, N = {int(fit_mask.sum()):,} AGN"
        fig.text(0.01, 0.99, text, weight="bold", fontsize=min(11.0, 900.0 / max(len(text), 1)), ha="left", va="top")
        fig.savefig(os.path.join(plot_path, EIV_L2500_FILENAME))
        plt.close(fig)
    table.to_csv(os.path.join(plot_path, "l2500_eiv_binned.csv"), index=False)
    return fit
