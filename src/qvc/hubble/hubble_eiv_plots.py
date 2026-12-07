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
* the luminosity from the magnitude, E[L | m, z] (posterior median over at most
  ``max_draws`` evenly spaced draws);
* the luminosity predicted from the variability alone, p(L | x_i, z_i, in sample)
  (hubble_eiv_lf.eiv_luminosity_from_variability, at the posterior-median
  parameters);
* the fitted relation evaluated at the measured variability, M_relation =
  M0 + alpha s_obs + beta t_obs (posterior-median parameters).

The L2500 and binned M2500 figures come in two orientations.  INVERSION: the
fitted relation (y) against E[L | m, z] (x); the relation is a regression of
the variability on the luminosity, so E[M_relation | true M] = true M and the
means of y in bins of x lie on 1:1.  PREDICTOR: E[L | m, z] (y) against the
posterior predictor E[L | x, z, in sample] (x); the means of y in bins of x
lie on 1:1 because the predictor is a conditional mean.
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
    "L_hat_median": "posterior median of E[L | m, z, theta] (luminosity from the magnitude; x axis of the INVERSION figures, y axis of the PREDICTOR figures)",
    "sd_L_given_m": "sd(L | m, z) with the full magnitude variance (sigma_M, e_m, lensing, redshift error)",
    "sd_L_given_m_meas": "sd(L | m, z) with sigma_M = 0 (e_m, lensing, redshift error only)",
    "L_from_variability": "mean of p(L | x_obs, z, in sample): absolute magnitude predicted from the variability alone (posterior-median parameters; luminosity prior = the fit sample's p(L | m_j, z_j) near z, own object left out); x axis of the PREDICTOR figures",
    "sd_L_from_variability": "standard deviation of p(L | x_obs, z, in sample)",
    "M_relation": "M0 + alpha s_obs + beta t_obs at the posterior-median parameters: the fitted relation evaluated at the measured variability; unbiased against the true magnitude (E[M_relation | true M] = true M), not a per-object luminosity estimate; y axis of the INVERSION figures",
    "M_relation_err_lc": "light-curve error of M_relation, k sqrt(alpha^2 C_ss + beta^2 C_tt + 2 alpha beta C_st), k the fitted light-curve error scale (1 if not fitted); intrinsic scatter not included",
}
_EIV_OBJECT_INPUTS = ("z", "apparent_mag_2500", "apparent_mag_2500_err", "completeness_m_2500", "log_sigma_uv", "log_tau_uv_rf",
                      "log_sigma_uv_std_psd", "log_tau_uv_rf_std_psd", "log_sigma_uv_log_tau_uv_rf_cov_psd")
EIV_L2500_FILENAMES = {"inversion": "l2500_eiv_inversion.pdf", "predictor": "l2500_eiv_predictor.pdf"}
EIV_M2500_FILENAMES = {"inversion": "m2500_binned_eiv_inversion.pdf", "predictor": "m2500_binned_eiv_predictor.pdf"}
# Suberlak, Ivezić & MacLeod 2021 (ApJ 907, 96), Table 2 (SDSS-PS1): luminosity coefficients of SF_inf and tau,
# d log10(SF_inf) / dM_i = 0.118 +- 0.003 and d log10(tau) / dM_i = 0.035 +- 0.007. These are partial slopes at fixed
# black-hole mass and against M_i (their fit also has a log M_BH term), drawn here as the luminosity dependence alone.
SUBERLAK21_DLOGSIGMA_DM = (0.118, 0.003)
SUBERLAK21_DLOGTAU_DM = (0.035, 0.007)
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
    k_err = float(np.exp(med_params.get("eiv_log_err_scale", 0.0)))  # light-curve error scale k (1 unless --eiv-free-error-scale)
    out["M_relation_err_lc"] = k_err * np.sqrt(a * a * np.asarray(data["log_sigma_uv_std_psd"], dtype=float) ** 2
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
                              shift_to_agn_scale=True, sn_points=None, run_label=None):
    """Residual CSV, binned tables, summary, the Hubble diagram and the L2500 / binned M2500 figures
    (INVERSION and PREDICTOR orientations; ``run_label``, default ``label``, starts their title line).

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
    title = label if run_label is None else run_label
    l2500 = write_eiv_l2500_figures(products, fit_mask, plot_path, title=title)
    for kind, fit in l2500.items():
        summary[f"l2500_{kind}_binned_slope"] = (fit["slope"], fit["slope_err"])
        summary[f"l2500_{kind}_binned_offset_dex"] = (fit["offset"], fit["offset_err"])
    m2500 = write_eiv_m2500_binned_figures(products, fit_mask, plot_path, title=title)
    for kind, panels in m2500.items():
        summary[f"m2500_{kind}_median_panel_slope"] = float(panels["slope_y_on_x"].median())
        summary[f"m2500_{kind}_median_panel_chi2_nu"] = float(panels["chi2_nu"].median())
    pd.Series({k: (v if not isinstance(v, tuple) else "%.4f +- %.4f" % v) for k, v in summary.items()}).to_csv(
        os.path.join(plot_path, "eiv_hubble_summary.csv"), header=["value"])
    return csv_path, summary, (t_model, t_sn)


L2500_LABEL = r"$L_{2500\,\mathrm{\AA}}$ (erg s$^{-1}$)"
L2500_PREDICTOR_LABEL = r"$L_{2500\,\mathrm{\AA}}$ expected from $\sigma_\mathrm{uv}$, $\tau_\mathrm{uv,rf}$ (erg s$^{-1}$)"
# binned points in the style of the binned AGN of the Hubble diagram (plot_hubble)
BINNED_STYLE = dict(fmt="o", linestyle="none", mfc="red", mec="none", ecolor="red", elinewidth=2.2, capsize=3.5, alpha=0.98,
                    zorder=14)


def _kde_levels(Z, conf=(0.954, 0.683)):
    zs = np.sort(Z.ravel())
    cdf = np.cumsum(zs)
    cdf /= cdf[-1]
    return np.unique([zs[np.searchsorted(cdf, 1.0 - c)] for c in conf])


def binned_luminosity_line(x, y, *, n_bins=12, lo=1.0, hi=99.0, min_count=5):
    """Mean of y in bins of x and a straight-line fit of those means.

    Bin edges are the quantiles of x at ``n_bins + 1`` evenly spaced levels
    from the ``lo`` to the ``hi`` percentile (equal-count bins); bins with
    fewer than ``min_count`` objects are dropped.  Errors are std / sqrt(n).
    The line is an unweighted least-squares fit of the bin means.  Returns
    (table, fit) with fit = dict(slope, slope_err, offset, offset_err,
    max_abs_dev, n_bins); offset = fitted y minus x at the median x and
    max_abs_dev = the largest |y_mean - x_mean| of the bins (all in the units
    of x and y).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    edges = np.quantile(x, np.linspace(lo / 100.0, hi / 100.0, n_bins + 1)) if x.size else np.array([])
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (x >= a) & (x < b)
        if k.sum() >= max(min_count, 2):
            rows.append(dict(x_lo=a, x_hi=b, n=int(k.sum()), x_mean=float(x[k].mean()), y_mean=float(y[k].mean()),
                             y_mean_err=float(y[k].std(ddof=1) / np.sqrt(k.sum()))))
    table = pd.DataFrame(rows, columns=["x_lo", "x_hi", "n", "x_mean", "y_mean", "y_mean_err"])
    fit = dict(slope=np.nan, slope_err=np.nan, offset=np.nan, offset_err=np.nan, max_abs_dev=np.nan, n_bins=len(table))
    if len(table) >= 4:
        c, m = table["x_mean"].to_numpy(), table["y_mean"].to_numpy()
        (k1, k0), cov = np.polyfit(c, m, 1, cov=True)
        xm = float(np.median(x))
        fit.update(slope=float(k1), slope_err=float(np.sqrt(cov[0, 0])), offset=float(k0 + k1 * xm - xm),
                   offset_err=float(np.sqrt(xm * xm * cov[0, 0] + cov[1, 1] + 2 * xm * cov[0, 1])),
                   max_abs_dev=float(np.max(np.abs(m - c))))
    return table, fit


def suberlak21_relation_slope(alpha, beta, *, n_draws=500, seed=42):
    """Slope d M_relation / d M2500 implied by the Suberlak et al. 2021 luminosity dependence of sigma and tau.

    With log sigma and log tau changing by c_sigma and c_tau per magnitude, M_relation = M0 + alpha s + beta t
    changes by (a_L c_sigma + b_L c_tau) / (-0.4) per magnitude (a_L = -0.4 alpha, b_L = -0.4 beta: the
    exponents of the relation in luminosity).  Returns (central slope, ``n_draws`` slopes drawn from the
    published Gaussian errors) for the 16-84% band.
    """
    a_l, b_l = -0.4 * float(alpha), -0.4 * float(beta)
    (cs, es), (ct, et) = SUBERLAK21_DLOGSIGMA_DM, SUBERLAK21_DLOGTAU_DM
    rng = np.random.default_rng(seed)
    cs_draws, ct_draws = rng.normal(cs, es, n_draws), rng.normal(ct, et, n_draws)
    return (a_l * cs + b_l * ct) / -0.4, (a_l * cs_draws + b_l * ct_draws) / -0.4


def plot_l2500_comparison(ax, M_x, M_y, *, err_x=None, err_y=None, xlabel=L2500_LABEL, ylabel=L2500_LABEL, suberlak=None,
                          ylabel_fontsize=14):
    """Draw one L2500 against another: points, KDE contours, the 1:1 line (the model), the means of y in
    bins of x (red), one median error bar in the lower right corner and, if ``suberlak`` = (slope, slope
    draws) is given, the Suberlak et al. 2021 relation (cyan, 16-84% band) anchored on 1:1 at the mean x.

    Inputs are absolute magnitudes M_2500 (converted to erg/s here) with optional 1-sigma magnitude
    errors.  Both axes share one range centered on the data.  Returns (binned table, line fit) of
    :func:`binned_luminosity_line` in log10 L2500.
    """
    from scipy.stats import gaussian_kde

    lx = np.asarray(convert_M2500_to_logL2500(np.asarray(M_x, dtype=float)))
    ly = np.asarray(convert_M2500_to_logL2500(np.asarray(M_y, dtype=float)))
    both = np.concatenate([lx, ly])
    lo, hi = np.percentile(both, [0.5, 99.5])
    center, half = 0.5 * (lo + hi), 0.5 * (hi - lo) + 1.0
    lims = (10.0 ** (center - half), 10.0 ** (center + half))
    ax.scatter(10.0**lx, 10.0**ly, s=6, color=(0, 0, 0, 0.4), edgecolors="none", zorder=1, label="AGN", rasterized=True)
    if lx.size >= 20:
        kde = gaussian_kde(np.vstack([lx, ly]))
        qx, qy = np.quantile(lx, [0.01, 0.99]), np.quantile(ly, [0.01, 0.99])
        gx = np.linspace(qx[0] - 0.1 * np.ptp(qx), qx[1] + 0.1 * np.ptp(qx), 160)
        gy = np.linspace(qy[0] - 0.1 * np.ptp(qy), qy[1] + 0.1 * np.ptp(qy), 160)
        GX, GY = np.meshgrid(gx, gy)
        Z = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
        ax.contour(10.0**GX, 10.0**GY, Z, levels=_kde_levels(Z), colors="tab:blue", linewidths=(2.6, 3.2), zorder=4)
    ax.plot(lims, lims, color="m", lw=2, zorder=8, label="model")
    if suberlak is not None:
        slope, draws = suberlak
        xc = float(np.mean(lx))
        gg = np.linspace(np.log10(lims[0]), np.log10(lims[1]), 200)
        ax.plot(10.0**gg, 10.0 ** (xc + (gg - xc) * slope), color="c", lw=2, ls="--", zorder=10, label=r"Suberlak+2021 (fixed $M_{\rm BH}$)")
        band = np.percentile(xc + (gg[None, :] - xc) * np.asarray(draws)[:, None], [16, 84], axis=0)
        ax.fill_between(10.0**gg, 10.0 ** band[0], 10.0 ** band[1], color="c", alpha=0.25, zorder=7)
    table, fit = binned_luminosity_line(lx, ly)
    if len(table):
        bx, by, be = (table[c].to_numpy() for c in ("x_mean", "y_mean", "y_mean_err"))
        ax.errorbar(10.0**bx, 10.0**by, yerr=[10.0**by - 10.0 ** (by - be), 10.0 ** (by + be) - 10.0**by], markersize=5,
                    label="AGN (binned)", **BINNED_STYLE)
    ex = 0.4 * float(np.nanmedian(err_x)) if err_x is not None else 0.0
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
    ax.set_ylabel(ylabel, fontsize=ylabel_fontsize)
    return table, fit


def _relation_label(params, pivots):
    """The fitted relation in luminosity, L0 (sigma/sigma_p)^(-0.4 alpha) (tau/tau_p)^(-0.4 beta), with the run's pivots."""
    l0 = float(convert_M2500_to_logL2500(float(params["M0_agn"])))
    mantissa, exponent = f"{10.0**l0:.2e}".split("e")
    sp, tp = 10.0 ** float(pivots[0]), 10.0 ** float(pivots[1])
    return (rf"$({mantissa}\times10^{{{int(exponent)}}}\,\mathrm{{erg\,s^{{-1}}}})\,"
            rf"(\sigma_\mathrm{{uv}}/{sp:.3g}\,\mathrm{{mag}})^{{{-0.4 * float(params['alpha_agn']):.2f}}}"
            rf"(\tau_\mathrm{{uv,rf}}/{tp:.3g}\,\mathrm{{d}})^{{{-0.4 * float(params['beta_agn']):.2f}}}$")


def _figure_mask(products, fit_mask):
    mask = np.asarray(fit_mask, dtype=bool).copy()
    for col in ("L_hat_median", "sd_L_given_m_meas", "L_from_variability", "sd_L_from_variability", "M_relation",
                "M_relation_err_lc"):
        mask &= np.isfinite(np.asarray(products[col], dtype=float))
    return mask


def _title_text(fig, text, x=0.01, y=0.995, fontsize=10.0):
    fig.text(x, y, text, weight="bold", fontsize=min(fontsize, 1100.0 * fontsize / 10.0 / max(len(text), 1)), ha="left", va="top")


def write_eiv_l2500_figures(products, fit_mask, plot_path, *, title):
    """L2500 figures of the latent-lf model in two orientations (EIV_L2500_FILENAMES).

    INVERSION: x = L2500 from the magnitude, E[L | m, z]; y = the fitted relation at the measured sigma,
    tau (``M_relation``), with the Suberlak et al. 2021 relation.  The relation is a regression of the
    variability on the luminosity, so under the model E[y | true L] = L: the means of y in bins of x lie
    on 1:1 (slightly below when E[L | m, z] is itself shrunk).
    PREDICTOR: x = the luminosity predicted from the variability, E[L | x, z, in sample]; y = E[L | m, z].
    The predictor is a conditional mean, so the means of y in bins of x lie on 1:1.
    Writes the two PDFs and l2500_eiv_<kind>_binned.csv; returns {kind: line fit of the binned means}.
    Objects without finite inputs are left out.
    """
    import matplotlib
    import matplotlib.collections

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = _figure_mask(products, fit_mask)
    params = products["median_params"]
    actual, actual_err = products["L_hat_median"][mask], products["sd_L_given_m_meas"][mask]
    rel = suberlak21_relation_slope(params["alpha_agn"], params["beta_agn"])
    panels = {
        "inversion": dict(M_x=actual, err_x=actual_err, M_y=products["M_relation"][mask], err_y=products["M_relation_err_lc"][mask],
                          xlabel=L2500_LABEL, ylabel=_relation_label(params, products["pivots"]), suberlak=rel,
                          ylabel_fontsize=13),
        "predictor": dict(M_x=products["L_from_variability"][mask], err_x=products["sd_L_from_variability"][mask], M_y=actual,
                          err_y=actual_err, xlabel=L2500_PREDICTOR_LABEL, ylabel=L2500_LABEL),
    }
    fits = {}
    with plt.style.context(STYLE_FILE):
        for kind, kw in panels.items():
            fig, ax = plt.subplots(figsize=(8, 6))
            table, fits[kind] = plot_l2500_comparison(ax, **kw)
            leg = ax.legend(loc="upper left")
            for h in leg.legend_handles:
                if isinstance(h, matplotlib.collections.PathCollection):
                    h.set_sizes([30])  # AGN marker larger in the legend only
            _title_text(fig, f"{title}, N = {int(mask.sum()):,} AGN")
            ax.text(0.97, 0.20, kind.upper(), transform=ax.transAxes, color="red", fontsize=30, weight="bold", ha="right",
                    va="bottom", zorder=20)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(os.path.join(plot_path, EIV_L2500_FILENAMES[kind]))
            plt.close(fig)
            table.to_csv(os.path.join(plot_path, f"l2500_eiv_{kind}_binned.csv"), index=False)
    return fits


def _redshift_panel_edges(z, width=0.1):
    lo = np.floor(np.nanmin(z) / width + 1e-9) * width
    hi = (np.floor(np.nanmax(z) / width + 1e-9) + 1) * width
    return np.round(np.arange(lo, hi + 0.5 * width, width), 6)


def write_eiv_m2500_binned_figures(products, fit_mask, plot_path, *, title, z_width=0.1, ncols=4, lims=None):
    """Predicted-vs-actual M2500 in redshift panels (layout of the paper figure) in two orientations
    (EIV_M2500_FILENAMES), with ``z_width`` wide panels spanning the redshift range of the objects and
    axis limits ``lims`` = (faint, bright) (default: from the 0.5 and 99.5 percentiles of the actual M2500).

    INVERSION: x = actual M2500, E[M | m, z]; y = M_relation, with +-1 sigma lines at the median predictive
    sd in the panel, sqrt(M_relation_err_lc^2 + (alpha eta)^2), and the Suberlak et al. 2021 relation.
    PREDICTOR: x = posterior predictor E[M | x, z, in sample]; y = actual M2500; +-1 sigma = its median sd.
    Each panel: points, one median error bar, the means of y in bins of x (red), chi2_nu = mean of
    (pred - actual)^2 / (sd_pred^2 + sd_actual^2) and N.  Writes the PDFs and m2500_binned_eiv_<kind>.csv
    (per panel: n, chi2_nu, mean pred - actual, slope of a straight-line fit of y on x over all points);
    returns {kind: that table}.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qvc.hubble.hubble_eiv_lf import EIV_LOG_ETA_PARAM

    mask = _figure_mask(products, fit_mask)
    params = products["median_params"]
    a = float(params["alpha_agn"])
    eta = float(np.exp(params[EIV_LOG_ETA_PARAM]))
    z = np.asarray(products["z"], dtype=float)[mask]
    y, ey = products["L_hat_median"][mask], products["sd_L_given_m_meas"][mask]
    # chi2: E[M | m, z] differs from the true M by sd(L | m, z) including sigma_M; the drawn error bar stays the measurement part
    ey_chi = products["sd_L_given_m"][mask] if "sd_L_given_m" in products else ey
    n_all = int(mask.sum())
    pred = {"inversion": (products["M_relation"][mask], np.sqrt(products["M_relation_err_lc"][mask] ** 2 + (a * eta) ** 2)),
            "predictor": (products["L_from_variability"][mask], products["sd_L_from_variability"][mask])}
    slope, draws = suberlak21_relation_slope(a, params["beta_agn"])
    mean_actual = float(np.mean(y))
    edges = _redshift_panel_edges(z, z_width)
    n_panels = len(edges) - 1
    nrows = int(np.ceil(n_panels / ncols))
    if lims is None:  # from the actual magnitudes, room at the faint end for the error bar; faint on the left
        faint, bright = np.percentile(y, [99.5, 0.5])
        lims = (float(np.ceil((faint + 2.4) * 10) / 10), float(np.floor(bright * 10) / 10))
    lim = tuple(float(v) for v in lims)
    span = lim[1] - lim[0]
    out = {}
    with plt.style.context(STYLE_FILE):
        for kind, (xp, ex) in pred.items():
            height = 26.0 / 7.0 * nrows
            fig, axs = plt.subplots(nrows, ncols, figsize=(16, height), sharex=True, sharey=True, squeeze=False)
            rows = []
            for i, ax in enumerate(axs.ravel()):
                if i >= n_panels:
                    ax.set_axis_off()
                    continue
                k = (z >= edges[i]) & (z < edges[i + 1])
                n = int(k.sum())
                H, V = (y[k], xp[k]) if kind == "inversion" else (xp[k], y[k])
                eH, eV = (ey[k], ex[k]) if kind == "inversion" else (ex[k], ey[k])
                ax.scatter(H, V, s=7, color=(0, 0, 0, 0.45), edgecolors="none", rasterized=True)
                sig = float(np.median(ex[k])) if n else np.nan
                xx = np.array(lim)
                if kind == "inversion":
                    gg = np.linspace(*sorted(lim), 100)
                    ax.plot(gg, mean_actual + slope * (gg - mean_actual), color="c", lw=2, ls="--", zorder=10,
                            label=r"Suberlak+2021 (fixed $M_{\rm BH}$)" if i == 0 else None)
                    band = np.percentile(mean_actual + np.asarray(draws)[:, None] * (gg[None, :] - mean_actual), [16, 84], axis=0)
                    ax.fill_between(gg, band[0], band[1], color="c", alpha=0.25, zorder=7)
                ax.plot(xx, xx, color="m", lw=2.2, zorder=9)
                ax.plot(xx, xx - sig, "m--", lw=1.5, alpha=0.7)
                ax.plot(xx, xx + sig, "m--", lw=1.5, alpha=0.7)
                if n >= 40:
                    qe = np.quantile(H, np.linspace(0.02, 0.98, 7))
                    bm = []
                    for b0, b1 in zip(qe[:-1], qe[1:]):
                        j = (H >= b0) & (H < b1)
                        if j.sum() >= 10:
                            bm.append((H[j].mean(), V[j].mean(), V[j].std(ddof=1) / np.sqrt(j.sum())))
                    if bm:
                        bm = np.array(bm)
                        ax.errorbar(bm[:, 0], bm[:, 1], yerr=bm[:, 2], markersize=6, label="AGN (binned)" if i == 0 else None,
                                    **BINNED_STYLE)
                if n:
                    cx, cy = lim[0] + 0.14 * span, lim[0] + 0.17 * span
                    ax.errorbar([cx], [cy], xerr=[[np.median(eH)]], yerr=[[np.median(eV)]], fmt="o", color="k", ms=3, capsize=2,
                                elinewidth=1, zorder=12)
                chi = float(np.mean((xp[k] - y[k]) ** 2 / (ex[k] ** 2 + ey_chi[k] ** 2))) if n > 1 else np.nan
                rows.append(dict(z_lo=edges[i], z_hi=edges[i + 1], n=n, chi2_nu=chi,
                                 mean_pred_minus_actual=float(np.mean(xp[k] - y[k])) if n else np.nan,
                                 slope_y_on_x=float(np.polyfit(H, V, 1)[0]) if n > 2 else np.nan))
                ax.set_xlim(lim)
                ax.set_ylim(lim)
                ax.text(0.04, 0.96, rf"${edges[i]:.1f} \leq z < {edges[i + 1]:.1f}$", transform=ax.transAxes, fontsize=17, va="top")
                ax.text(0.96, 0.06, rf"$\chi^2_\nu = {chi:.2f}$" + "\n" + f"N = {n}", transform=ax.transAxes, fontsize=16, ha="right",
                        va="bottom")
            if axs[0, 0].get_legend_handles_labels()[0]:
                axs[0, 0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=11, frameon=False)
            xl, yl = ((r"Actual $M_{2500}$", r"Predicted $M_{2500}$") if kind == "inversion"
                      else (r"Expected $M_{2500}$", r"Actual $M_{2500}$"))
            for i in range(ncols):
                col = [r for r in range(nrows) if r * ncols + i < n_panels]
                if col:
                    axs[col[-1], i].set_xlabel(xl, fontsize=19)
                    axs[col[-1], i].xaxis.set_tick_params(labelbottom=True)
            for ax in axs[:, 0]:
                ax.set_ylabel(yl, fontsize=19)
            fig.subplots_adjust(hspace=0, wspace=0, top=1.0 - 0.65 / height)
            fig.text(0.99, 0.995, kind.upper(), color="red", fontsize=34, weight="bold", ha="right", va="top")
            what = "fitted relation vs actual (inversion)" if kind == "inversion" else "actual vs posterior predictor"
            _title_text(fig, f"{title}, {what}, N = {n_all:,} AGN", fontsize=15)
            fig.savefig(os.path.join(plot_path, EIV_M2500_FILENAMES[kind]), dpi=200)
            plt.close(fig)
            out[kind] = pd.DataFrame(rows)
            out[kind].to_csv(os.path.join(plot_path, f"m2500_binned_eiv_{kind}.csv"), index=False)
    return out
