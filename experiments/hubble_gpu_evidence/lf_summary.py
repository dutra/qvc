"""ln Z and posterior summaries of the LF runs (work_lf/<lf>/nss_*.json)."""
import glob
import json
import os

import numpy as np

B = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_gpu_dec07/work_lf")
LFS = ("wang", "palanque", "liu", "shen", "shent1att", "shent1int")
P = ["Om0", "w0", "wa", "alpha_agn", "beta_agn", "eiv_tau0", "eiv_tau_lum", "eiv_log_eta", "eiv_log_tau_std", "log_f", "M0_agn"]
res = {}
for lf in LFS:
    for fn in sorted(glob.glob(f"{B}/{lf}/nss_*.json")):
        r = json.load(open(fn))
        key = (lf, r["target"]); res.setdefault(key, []).append(r)
        post = r["posterior"]
        print(f"{lf:9s} {r['target']} seed {r['seed']}: lnZ {r['lnZ']:.3f} +- {r['lnZ_err']:.3f} (f64 re-eval {r['lnZ_f64_reeval']:.3f}); "
              f"wall {r['wall_s']:.0f} s; evals {r['n_evals_approx']}; {r['status']}; max lnL {r['max_logl']:.2f}")
        print("     " + "; ".join(f"{k} {post[k]['median']:.4f} [{post[k]['q16']:.4f}, {post[k]['q84']:.4f}]" for k in P if k in post))
print()
for model in ("lcdm", "w0wa"):
    m = {}
    for lf in LFS:
        rs = res.get((lf, model), [])
        if rs:
            z = np.array([r["lnZ"] for r in rs]); e = np.array([r["lnZ_err"] for r in rs])
            w = 1 / e ** 2; m[lf] = ((w * z).sum() / w.sum(), 1 / np.sqrt(w.sum()), len(rs))
            print(f"{model} {lf}: combined lnZ {m[lf][0]:.3f} +- {m[lf][1]:.3f} ({len(rs)} runs)")
    for lf in LFS[1:]:
        if lf in m and "wang" in m:
            d = m[lf][0] - m["wang"][0]; e = np.hypot(m[lf][1], m["wang"][1])
            print(f"{model}: Delta lnZ ({lf} - wang) = {d:+.3f} +- {e:.3f}; sigma_eq = {np.sqrt(2 * abs(d)):.2f}, preferred: {lf if d > 0 else 'wang'}")
