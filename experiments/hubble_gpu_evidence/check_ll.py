"""Step 2/3: GPU batched ln L vs CPU JAX and numpy, f64 / f32 / mixed, at 400 prior + 400 near-posterior points.
usage: check_ll.py lcdm|w0wa   (env.sh sourced: QVC_EIV_TAU_Z_FIXED=0, CPU threads capped)
Writes work/static_<m>.npz, work/meta_<m>.json, work/map_<m>.json, work/llcheck_<m>.npz.
"""
import glob
import json
import os
import sys
import time

import h5py
import numpy as np

import jax
import jax.numpy as jnp

from qvc.hubble import hubble_eiv_jax as J
from qvc.hubble import hubble_eiv_lf as E
from qvc.hubble import hubble_eiv_jax_gpu as G

WORK = os.environ.get("GPU_WORK", "work")
CAP = os.environ.get("GPU_CAPTURE", os.path.join(WORK, "capture_{}", "capture.pkl"))
IDS = os.environ.get("GPU_IDS")
NUTS = os.environ.get("GPU_NUTS", os.path.join(WORK, "posterior_{}.h5"))
H0_FIXED = 73.6


def main():
    tag = sys.argv[1]
    os.makedirs(WORK, exist_ok=True)
    assert E.EIV_TAU_Z_FIXED == 0.0, E.EIV_TAU_Z_FIXED
    print(f"[check] devices {jax.devices()} tau_z_fixed {E.EIV_TAU_Z_FIXED}", flush=True)
    c = G.load_capture(CAP.format(tag))
    static, kw = c["static"], c["kw"]
    ids = [str(v) for v in np.asarray(kw["agn_data"]["object_id"])]
    print(f"[check] captured sample: {len(ids)} objects; EIV_TAU_LUM_PIVOT {E.EIV_TAU_LUM_PIVOT}; fixed_h0 {kw.get('fixed_h0')}", flush=True)
    if IDS:
        import pandas as pd
        want = [str(v) for v in pd.read_csv(IDS)["object_id"]]
        assert len(ids) == len(want) and set(ids) == set(want), (len(ids), len(want), len(set(ids) & set(want)))
        print(f"[check] sample equals {IDS} ({len(want)} ids)", flush=True)
    labels = [l for l in c["labels"] if l not in ("H0", E.EIV_TAU_Z_PARAM)]
    bounds = {l: c["priors"][l] for l in labels}
    meta = dict(model=c["cosmo_model"], early_de_guard=c["early_de_guard"], labels=labels, bounds=bounds,
                fixed={"H0": H0_FIXED, "eiv_tau_z": 0.0}, n_obj=int(static["z"].size),
                prior_profile=kw.get("prior_profile"), capture_labels=c["labels"])
    print("[check] meta", json.dumps(meta), flush=True)
    np.savetxt(f"{WORK}/ids_{tag}.txt", np.asarray(ids, dtype=str), fmt="%s")
    np.savez(f"{WORK}/static_{tag}.npz", **static)
    json.dump(meta, open(f"{WORK}/meta_{tag}.json", "w"), indent=1)
    prior = G.BoxPrior(bounds)
    fixed = {"H0": H0_FIXED}
    mk = lambda prec: G.BatchedLogL(static, c["cosmo_model"], labels, fixed, early_de_guard=c["early_de_guard"], precision=prec)
    L64 = mk("f64")
    f64_single = jax.jit(L64.single)
    vg = jax.jit(jax.value_and_grad(L64.single))

    # --- MAP from the NUTS posterior median (tau_z free / H0 free there: start only) ---
    with h5py.File(glob.glob(NUTS.format(tag))[0], "r") as f:
        lab = [v.decode() for v in f["model_labels"][()]] + [v.decode() for v in f["eiv_hyper_labels"][()]]
        post = np.column_stack([f["flat_samples"][()], f["eiv_hyper_samples"][()]])
    med = dict(zip(lab, np.median(post, axis=0)))
    x0 = np.array([med[l] for l in labels])
    from scipy.optimize import minimize
    fun = lambda x: tuple(np.asarray(v, dtype=float) * -1 for v in vg(jnp.asarray(x)))
    t0 = time.time()
    rng = np.random.default_rng(0)
    starts = [x0, *np.clip(x0 + 0.015 * prior.width * rng.normal(size=(3, len(labels))), prior.lo, prior.hi)]
    attempts = []
    for i, start in enumerate(starts):
        r = minimize(fun, start, jac=True, method="L-BFGS-B", bounds=list(zip(prior.lo, prior.hi)),
                     options=dict(maxiter=3000, ftol=1e-13, gtol=1e-7))
        attempts.append(dict(start=start.tolist(), solution=r.x.tolist(), logl=float(-r.fun),
                             success=bool(r.success), nit=int(r.nit), message=str(r.message)))
        print(f"[map] start {i}: lnL {-r.fun:.4f} nit {r.nit} {r.message}", flush=True)
    good = [i for i,a in enumerate(attempts) if a["success"] and np.isfinite(a["logl"])]
    chosen = max(good, key=lambda i: attempts[i]["logl"], default=None)
    with open(f"{WORK}/starts_{tag}.json", "w") as out:
        json.dump(dict(attempts=attempts, chosen=chosen), out, indent=1)
    if chosen is None:
        raise RuntimeError("No converged MAP start")
    xmap = np.asarray(attempts[chosen]["solution"])
    H = np.asarray(jax.jit(jax.hessian(L64.single))(jnp.asarray(xmap)))
    try:
        cov = np.linalg.inv(-H)
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov = np.diag(1.0 / np.abs(np.diag(H)))
        print("[map] Hessian not negative definite: diagonal used", flush=True)
    sig = np.sqrt(np.diag(cov))
    print(f"[map] {time.time() - t0:.1f} s; MAP " + ", ".join(f"{l}={v:.4f}+-{s:.4f}" for l, v, s in zip(labels, xmap, sig)), flush=True)
    json.dump(dict(labels=labels, map=xmap.tolist(), lnL=attempts[chosen]["logl"], cov=cov.tolist()), open(f"{WORK}/map_{tag}.json", "w"), indent=1)

    # --- points ---
    rng = np.random.default_rng(1)
    pr = prior.lo + rng.random((400, len(labels))) * prior.width
    pts = []
    Lc = np.linalg.cholesky(cov)
    while len(pts) < 400:
        x = xmap + Lc @ rng.standard_normal(len(labels))
        if np.all((x > prior.lo) & (x < prior.hi)):
            pts.append(x)
    po = np.array(pts)
    allp = np.vstack([pr, po])

    # --- numpy reference ---
    from qvc.hubble import hubble_likelihood as HL
    np_labels = [l for l in c["labels"] if l != E.EIV_TAU_Z_PARAM]
    def to_np(x):
        d = dict(zip(labels, x)); d["H0"] = H0_FIXED  # used only if H0 is among the captured labels
        return np.array([d[l] for l in np_labels])
    t0 = time.time()
    v_np = []
    for x in allp:
        v = HL.log_likelihood(to_np(x), **kw)
        v_np.append(float(v[0] if isinstance(v, tuple) else v))
    v_np = np.array(v_np)
    t_np = (time.time() - t0) / len(allp)
    print(f"[numpy] {len(allp)} points, {1e3 * t_np:.1f} ms per call (2 threads)", flush=True)

    # --- CPU JAX reference (EivJaxLikelihood, validated path) ---
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        ref = J.EivJaxLikelihood(static, c["cosmo_model"], early_de_guard=c["early_de_guard"])
        fref = jax.jit(lambda t: ref.loglike({**{l: t[i] for i, l in enumerate(labels)}, "H0": H0_FIXED}))
        t0 = time.time()
        v_cpu = np.array([float(fref(jax.device_put(jnp.asarray(x), cpu))) for x in allp])
        t_cpu = (time.time() - t0) / len(allp)
    print(f"[cpu-jax] {1e3 * t_cpu:.1f} ms per value (2 threads, incl. compile)", flush=True)

    # --- GPU batched ---
    res = dict(points=allp, numpy=v_np, cpu_jax=v_cpu, xmap=xmap)
    for prec in G.PRECISIONS:
        Lb = mk(prec)
        fb = jax.jit(Lb.batch)
        out = []
        for i in range(0, len(allp), 200):
            out.append(np.asarray(fb(jnp.asarray(allp[i:i + 200]))))
        res[f"gpu_{prec}"] = np.concatenate(out)
    np.savez(f"{WORK}/llcheck_{tag}.npz", **res)

    def stats(a, b, sel, name):
        fa, fb_ = np.isfinite(a[sel]), np.isfinite(b[sel])
        agree = np.all(fa == fb_)
        ok = fa & fb_
        d = (a[sel] - b[sel])[ok]
        if d.size == 0:
            print(f"  {name}: no finite points; -inf pattern agrees {agree}")
            return
        print(f"  {name}: finite {ok.sum()}/{sel.sum()} (-inf pattern agrees: {agree}); max|d| {np.max(np.abs(d)):.3e} "
              f"median|d| {np.median(np.abs(d)):.3e} mean d {np.mean(d):+.3e}", flush=True)

    for nm, sel in (("prior", np.arange(800) < 400), ("posterior", np.arange(800) >= 400)):
        print(f"[compare] {nm} points: lnL range {np.nanmin(np.where(np.isfinite(v_np[sel]), v_np[sel], np.nan)):.1f} .. {np.nanmax(v_np[sel]):.1f}")
        stats(v_np, v_cpu, sel, "numpy - cpu_jax")
        stats(v_np, res["gpu_f64"], sel, "numpy - gpu_f64")
        stats(v_cpu, res["gpu_f64"], sel, "cpu_jax - gpu_f64")
        stats(res["gpu_f64"], res["gpu_f32"], sel, "gpu_f64 - gpu_f32")
        stats(res["gpu_f64"], res["gpu_mixed"], sel, "gpu_f64 - gpu_mixed")
    print("[check] DONE", flush=True)


if __name__ == "__main__":
    main()
