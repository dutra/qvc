"""Step 3: float32 / mixed vs float64 at the 800 check points (numbers only).
usage: f32_analysis.py lcdm|w0wa
"""
import json
import os
import sys

import numpy as np

B = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_gpu_dec07")
WORK = os.environ.get("GPU_WORK", B + "/work")
tag = sys.argv[1]
r = np.load(f"{WORK}/llcheck_{tag}.npz")
labels = json.load(open(f"{WORK}/meta_{tag}.json"))["labels"]
X = r["points"]
f64 = r["gpu_f64"]
out = {}
rng = np.random.default_rng(0)
for prec in ("f32", "mixed"):
    e = r[f"gpu_{prec}"] - f64
    for nm, sel in (("prior", slice(0, 400)), ("posterior", slice(400, 800))):
        ee = e[sel]; xx = X[sel]; vv = f64[sel]
        ok = np.isfinite(ee)
        ee, xx, vv = ee[ok], xx[ok], vv[ok]
        rel = np.abs(ee) / np.maximum(np.abs(vv), 1.0)
        i, j = rng.integers(0, len(ee), (2, 20000))
        m = i != j
        de = ee[i[m]] - ee[j[m]]
        # systematic part: linear regression of e on parameters
        A = np.column_stack([np.ones(len(ee)), (xx - xx.mean(0)) / np.maximum(xx.std(0), 1e-300)])
        coef, *_ = np.linalg.lstsq(A, ee, rcond=None)
        resid = ee - A @ coef
        r2 = 1 - resid.var() / ee.var() if ee.var() > 0 else 0.0
        top = sorted(zip(labels, np.abs(coef[1:])), key=lambda t: -t[1])[:3]
        d = dict(n=int(ok.sum()), mean=float(ee.mean()), std=float(ee.std()), max_abs=float(np.abs(ee).max()),
                 p95_abs=float(np.percentile(np.abs(ee), 95)), median_rel=float(np.median(rel)),
                 diff_std=float(de.std()), diff_p95_abs=float(np.percentile(np.abs(de), 95)),
                 diff_max_abs=float(np.abs(de).max()), linear_r2=float(r2),
                 top_linear_terms=[(a, float(b)) for a, b in top])
        if nm == "posterior":
            # error vs ln L level: does the error drift with ln L (systematic) ?
            c = np.corrcoef(vv, ee)[0, 1]
            d["corr_with_lnL"] = float(c)
            d["slope_per_100_lnL"] = float(np.polyfit(vv, ee, 1)[0] * 100)
        out[f"{prec}_{nm}"] = d
        print(f"[{tag}] {prec:5s} {nm:9s} " + json.dumps(d), flush=True)
json.dump(out, open(f"{WORK}/f32_analysis_{tag}.json", "w"), indent=1)
