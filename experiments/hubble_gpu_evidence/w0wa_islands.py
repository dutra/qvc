"""w0wa with / without islands: lnZ vs LambdaCDM, posteriors, Savage-Dickey at (w0, wa) = (-1, 0) (hubble_nuts.savage_dickey)."""
import json
import os

import numpy as np

from qvc.hubble.hubble_nuts import savage_dickey

W = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_gpu_dec07/work_lf")
for name, d in (("full sample", "wang"), ("without islands", "wang_noisland")):
    lc = json.load(open(f"{W}/{d}/nss_lcdm_mixed_n500_k250_s18_seed1.json"))
    ww = json.load(open(f"{W}/{d}/nss_w0wa_mixed_n500_k250_s22_seed1.json"))
    meta = json.load(open(f"{W}/{d}/meta_w0wa.json"))
    dz = lc["lnZ"] - ww["lnZ"]; e = np.hypot(lc["lnZ_err"], ww["lnZ_err"])
    print(f"== {name} (N {meta['n_obj']}): lnZ LCDM {lc['lnZ']:.3f} +- {lc['lnZ_err']:.3f}, w0wa {ww['lnZ']:.3f} +- {ww['lnZ_err']:.3f} "
          f"({ww['status']}, {ww['wall_s']:.0f} s); Delta lnZ (LCDM - w0wa) = {dz:+.3f} +- {e:.3f}, sigma_eq {np.sqrt(2 * abs(dz)):.2f}, "
          f"preferred {'LCDM' if dz > 0 else 'w0wa'}")
    for k in ("Om0", "w0", "wa", "alpha_agn", "beta_agn", "M0_agn"):
        p = ww["posterior"][k]
        print(f"   {k}: {p['median']:.4f} [{p['q16']:.4f}, {p['q84']:.4f}]")
    post = np.load(f"{W}/{d}/nss_w0wa_mixed_n500_k250_s22_seed1.npz")["post"]
    lab = meta["labels"]
    x = post[:, [lab.index("w0"), lab.index("wa")]][None, :, :]
    bounds = {k: tuple(v) for k, v in meta["bounds"].items()}
    sd = savage_dickey(x, ["w0", "wa"], {"w0": -1.0, "wa": 0.0}, bounds)
    print("   Savage-Dickey:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in sd.items() if not isinstance(v, (list, dict))}))
