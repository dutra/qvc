"""Compare GPU sampler results with the dynesty reference posteriors (medium, tau_z = 0, H0 free: Wrelax22k_tauz0_dec07)
and, when finished, the evidence queue runs (tau_z = 0, H0 = 73.6: Wrelax22k_evidence_dec07).
usage: compare.py
"""
import glob
import json
import os

import h5py
import numpy as np

B = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_gpu_dec07")
WORK = os.environ.get("GPU_WORK", B + "/work")
REF = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_tauz0_dec07/work/wrelax22k_medium_{}_agn_tauz0_fast/results/hubble_posteriors/*/*_agn.h5")
EVQ = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_evidence_dec07/work/wrelax22k_evid_{}_agn_*_tauz0_" + os.environ.get("GPU_REFSFX", "n400") + "/results/hubble_posteriors/*/*_agn.h5")
SHOW = ["Om0", "alpha_agn", "beta_agn", "w0", "wa", "eiv_log_eta", "eiv_tau_lum", "log_f"]


def ref_summary(path):
    with h5py.File(path, "r") as f:
        lab = [v.decode() for v in f["model_labels"][()]] + [v.decode() for v in f["eiv_hyper_labels"][()]]
        x = np.column_stack([f["flat_samples"][()], f["eiv_hyper_samples"][()]])
        lz = float(np.ravel(f["logZ"][()])[-1]) if "logZ" in f else np.nan
        lze = float(np.ravel(f["logZerr"][()])[-1]) if "logZerr" in f else np.nan
    return dict(logZ=lz, logZerr=lze, post={l: (float(np.median(x[:, i])), float(np.std(x[:, i]))) for i, l in enumerate(lab)})


rows = []
for tag in ("lcdm", "w0wa"):
    refs = {}
    for p in glob.glob(REF.format(tag)):
        refs["medium_H0free"] = ref_summary(p)
    for p in sorted(glob.glob(EVQ.format(tag))):
        if os.path.exists(p.split("/work/")[0] + "/logs/" + p.split("/work/")[1].split("/")[0] + ".log.done"):
            refs[p.split("/work/")[1].split("/")[0]] = ref_summary(p)
    print(f"=== {tag} ===")
    for k, r in refs.items():
        print(f"[ref] {k}: lnZ {r['logZ']:.3f} +- {r['logZerr']:.3f}; " + "; ".join(
            f"{l} {r['post'][l][0]:.4f}+-{r['post'][l][1]:.4f}" for l in SHOW if l in r["post"]))
    for fn in sorted(glob.glob(f"{WORK}/nss_{tag}_*.json") + glob.glob(f"{WORK}/smc_{tag}_*.json")):
        r = json.load(open(fn))
        post = r["posterior"]
        extra = f" (f64 re-eval {r['lnZ_f64_reeval']:.3f})" if r.get("lnZ_f64_reeval") is not None else ""
        err = f" +- {r['lnZ_err']:.3f}" if r.get("lnZ_err") is not None else ""
        print(f"[gpu] {os.path.basename(fn)[:-5]}: lnZ {r['lnZ']:.3f}{err}{extra}, wall {r['wall_s']:.0f} s, "
              f"evals {r.get('n_evals_approx', r.get('n_evals'))}, {r['status']}; " + "; ".join(
                  f"{l} {post[l]['median']:.4f}+-{post[l]['std']:.4f}" for l in SHOW if l in post))
        rows.append(dict(model=tag, file=os.path.basename(fn), lnZ=r["lnZ"], lnZ_err=r.get("lnZ_err"), wall_s=r["wall_s"],
                         lnZ_f64_reeval=r.get("lnZ_f64_reeval")))
json.dump(rows, open(f"{WORK}/compare_summary.json", "w"), indent=1)
