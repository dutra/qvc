"""Measured minus model log sigma and log tau in 14 equal-width bins of measured L2500, as l2500_arch_split.py
(hubble_wrelax22k_dec06/l2500_eiv_corrected/scripts): r_s = s_obs - (L_hat - M0 - beta tbar(L_hat)) / alpha, r_t = t_obs - tbar(L_hat),
tbar(L) = tau0 + tau_L (L - L_pivot) + tau_z zeta; L_hat = E[L | m, z] under the run's own LF (latent prior x magnitude likelihood),
bins: 14 equal-width bins of y = m - mu(z) between its 1st and 99th percentiles, >= 50 objects; error = std / sqrt(n);
chi2 about the weighted mean. CPU (JAX_PLATFORMS=cpu).
usage: residuals.py CAPTURE.pkl PARAMS.json|POSTERIOR.h5 PIVOT OUT.npz [REF_RESIDUALS.csv]
PARAMS.json: an nss result json (posterior medians); POSTERIOR.h5: a hubble_fit posterior (medians of flat + hyper samples).
"""
import json
import sys

import numpy as np

import jax
import jax.numpy as jnp

from qvc.hubble import hubble_eiv_jax_gpu as G
from qvc.hubble import hubble_eiv_lf as E

ZP = 1.5


def main():
    cap, par_fn, piv, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    ref_csv = sys.argv[5] if len(sys.argv) > 5 else None
    c = G.load_capture(cap)
    st, kw = c["static"], c["kw"]
    ids = np.array([str(v) for v in np.asarray(kw["agn_data"]["object_id"])])
    if par_fn.endswith(".h5"):
        import h5py
        with h5py.File(par_fn, "r") as h:
            lab = [x.decode() for x in h["model_labels"][()]] + [x.decode() for x in h["eiv_hyper_labels"][()]]
            med = dict(zip(lab, np.median(np.column_stack([h["flat_samples"][()], h["eiv_hyper_samples"][()]]), axis=0)))
    else:
        med = {k: v["median"] for k, v in json.load(open(par_fn))["posterior"].items()}
    med.setdefault("H0", 73.6)
    med.setdefault("eiv_tau_z", 0.0)
    labels = ["log_f", "Om0", "H0"] + [k for k in ("w0", "wa") if k in med]
    L = G.BatchedLogL(st, c["cosmo_model"], labels, {}, precision="f64")
    lhat, sdl, mu = (np.asarray(v) for v in jax.jit(L.latent_summary)(jnp.asarray([med[k] for k in labels])))
    z = st["z"]; zeta = np.log10((1 + z) / (1 + ZP))
    y = st["m"] - mu
    a, b, M0 = med["alpha_agn"], med["beta_agn"], med["M0_agn"]
    tbar = med["eiv_tau0"] + med["eiv_tau_lum"] * (lhat - piv) + med["eiv_tau_z"] * zeta
    sexp = (lhat - M0 - b * tbar) / a
    r = dict(s=st["s_obs"] - sexp, t=st["t_obs"] - tbar)
    edges = np.linspace(*np.percentile(y, [1, 99]), 15)
    res = dict(edges=edges, ids=ids, lhat=lhat, y=y)
    for w in ("s", "t"):
        xm, n, m, e = [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (y >= lo) & (y < hi)
            if k.sum() >= 50:
                xm.append(y[k].mean()); n.append(k.sum()); m.append(r[w][k].mean()); e.append(r[w][k].std(ddof=1) / np.sqrt(k.sum()))
        m, e = np.array(m), np.array(e); W = 1 / e ** 2; off = (W * m).sum() / W.sum()
        chi2 = float((((m - off) / e) ** 2).sum())
        res.update({f"{w}_x": np.array(xm), f"{w}_n": np.array(n), f"{w}_mean": m, f"{w}_err": e, f"{w}_chi2": chi2, f"{w}_offset": off})
        print(f"[resid] r_{w}: {len(m)} bins, chi2 about a constant {chi2:.2f} (offset {off:+.4f} dex); means " +
              " ".join(f"{v:+.4f}" for v in m), flush=True)
    print(f"[resid] N = {len(y)}; params " + ", ".join(f"{k}={med[k]:.4f}" for k in sorted(med)), flush=True)
    if ref_csv:
        import pandas as pd
        d = pd.read_csv(ref_csv, dtype={"object_id": str}).set_index("object_id")
        d = d.loc[ids]
        print(f"[resid] check vs {ref_csv}: max |L_hat - L_hat_median| {np.max(np.abs(lhat - d.L_hat_median.to_numpy())):.2e}, "
              f"median {np.median(np.abs(lhat - d.L_hat_median.to_numpy())):.2e}; max |mu - mu_model_median| "
              f"{np.max(np.abs(mu - d.mu_model_median.to_numpy())):.2e}; max |sd - sd_L_given_m| "
              f"{np.max(np.abs(sdl - d.sd_L_given_m.to_numpy())):.2e}", flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main()
