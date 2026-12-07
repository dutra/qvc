"""Per-object Hubble residuals (resid_debiased = E[L | m, z] - M_pred, numpy eiv_object_terms of the capturing code) at the
posterior medians of a GPU nested-sampling run, and the inverse-variance (1/err_total^2) binned residual against redshift in
20 equal-count bins, chi2 against zero. Diagnostic only.
usage (PYTHONPATH=qvc_evidence/src, QVC_EIV_TAU_Z_FIXED=0): islands_resid.py CAPTURE.pkl NSS.json OUT.csv [ISLAND_IDS.csv]
With ISLAND_IDS: also the chi2 with those objects left out of the binning (same fit)."""
import json
import pickle
import sys

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

from qvc.hubble import hubble_eiv_lf as E
from qvc.hubble.hubble_likelihood import sigma_lens_from_dc, sigma_mu_from_z_err

H0 = 73.6


def binned(z, r, e, nb=20):
    o = np.argsort(z); rows = []
    for k in np.array_split(o, nb):
        w = 1 / e[k] ** 2
        m = (w * r[k]).sum() / w.sum(); s = 1 / np.sqrt(w.sum())
        rows.append((z[k].mean(), m, s, len(k)))
    b = np.array(rows)
    return b, float(((b[:, 1] / b[:, 2]) ** 2).sum())


def main():
    cap, nss, out = sys.argv[1], sys.argv[2], sys.argv[3]
    isl = sys.argv[4] if len(sys.argv) > 4 else None
    kw = pickle.load(open(cap, "rb"))["logl_kwargs"]
    agn = kw["agn_data"]
    med = {k: v["median"] for k, v in json.load(open(nss))["posterior"].items()}
    med["H0"] = H0; med.setdefault("eiv_tau_z", 0.0)
    print("pivot", E.EIV_TAU_LUM_PIVOT, "tau_z fixed", E.EIV_TAU_Z_FIXED, "N", len(agn["z"]))
    cosmo = FlatLambdaCDM(H0=H0, Om0=med["Om0"])
    z = np.asarray(agn["z"], float)
    mu = cosmo.distmod(z).value
    sl = sigma_lens_from_dc(z, cosmo)
    sz = sigma_mu_from_z_err(z, np.asarray(agn["z_err"], float), cosmo)
    t = E.eiv_object_terms(med, agn, mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=kw["agn_pivot_context"].values)
    d = pd.DataFrame(dict(object_id=[str(v) for v in agn["object_id"]], z=z, mu=mu, M_pred=t["M_pred"], L_hat=t["L_hat"],
                          resid_debiased=t["resid_debiased"], resid_biased=t["resid_biased"], err_total=t["err_total"],
                          err_meas=t["err_meas"]))
    d.to_csv(out, index=False)
    b, chi2 = binned(z, d.resid_debiased.to_numpy(), d.err_total.to_numpy())
    print(f"all {len(d)} objects: chi2 vs zero {chi2:.1f} / 20 bins")
    res = dict(n=len(d), chi2=chi2, bins=b.tolist())
    if isl:
        ids = set(pd.read_csv(isl, dtype={"object_id": str}).object_id)
        keep = ~d.object_id.isin(ids).to_numpy()
        b2, chi2b = binned(z[keep], d.resid_debiased.to_numpy()[keep], d.err_total.to_numpy()[keep])
        print(f"islands left out of the binning only ({keep.sum()} objects): chi2 vs zero {chi2b:.1f} / 20 bins")
        res.update(n_keep=int(keep.sum()), chi2_without_islands_in_plot=chi2b, bins_without_islands=b2.tolist())
    json.dump(res, open(out.replace(".csv", "_binned.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
