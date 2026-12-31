"""numpy likelihood of the capturing code (run with PYTHONPATH=src) at the llcheck points vs the GPU float64 values.
usage: numpy_check.py CAPTURE.pkl LLCHECK.npz N"""
import pickle
import sys
import time

import numpy as np

from qvc.hubble import hubble_likelihood as HL
from qvc.hubble import hubble_eiv_lf as E

cap = pickle.load(open(sys.argv[1], "rb"))
kw = cap["logl_kwargs"]
r = np.load(sys.argv[2])
n = int(sys.argv[3])
print("pivot", E.EIV_TAU_LUM_PIVOT, "tau_z fixed", E.EIV_TAU_Z_FIXED, "fixed_h0", kw.get("fixed_h0"), "labels", cap["labels"])
idx = np.r_[np.arange(n), 400 + np.arange(n)]
out = []
t0 = time.time()
for i in idx:
    x = r["points"][i]
    if "H0" in cap["labels"]:
        x = np.insert(x, cap["labels"].index("H0"), 73.6)
    v = HL.log_likelihood(x, **kw)
    out.append(float(v[0] if isinstance(v, tuple) else v))
out = np.array(out)
g = r["gpu_f64"][idx]
for nm, sl in (("prior", slice(0, n)), ("posterior", slice(n, 2 * n))):
    d = out[sl] - g[sl]
    print(f"{nm}: numpy finite {np.isfinite(out[sl]).sum()}/{n}; max|numpy - gpu_f64| {np.nanmax(np.abs(d)):.3e}, median {np.nanmedian(np.abs(d)):.3e}; lnL range {np.nanmin(g[sl]):.1f}..{np.nanmax(g[sl]):.1f}")
print(f"{(time.time() - t0) / len(idx) * 1e3:.0f} ms per call")
