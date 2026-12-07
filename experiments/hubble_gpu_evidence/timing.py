"""Step 2 timing: batched ln L (value, value+gradient) at posterior-like points.
usage: timing.py lcdm|w0wa gpu|cpu PRECISION [chunk]
Median of repeats after JIT warm-up; peak device memory from memory_stats (GPU).
"""
import json
import os
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp

from qvc.hubble import hubble_eiv_jax_gpu as G

B = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_gpu_dec07")
WORK = os.environ.get("GPU_WORK", B + "/work")


def main():
    tag, dev, prec = sys.argv[1], sys.argv[2], sys.argv[3]
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else None
    meta = json.load(open(f"{WORK}/meta_{tag}.json"))
    st = dict(np.load(f"{WORK}/static_{tag}.npz"))
    static = {k: (float(v) if v.ndim == 0 else v) for k, v in st.items()}
    pts = np.load(f"{WORK}/llcheck_{tag}.npz")["points"][400:]
    device = jax.devices("cpu")[0] if dev == "cpu" else jax.devices()[0]
    out = []
    with jax.default_device(device):
        L = G.BatchedLogL(static, meta["model"], meta["labels"], {"H0": 73.6}, early_de_guard=meta["early_de_guard"],
                          precision=prec, chunk=chunk)
        f1 = jax.jit(L.single)
        g1 = jax.jit(jax.value_and_grad(L.single))
        fb = jax.jit(L.batch)
        if chunk is None:
            gb = jax.jit(jax.vmap(jax.value_and_grad(L.single)))
        else:
            gb = jax.jit(lambda t: jax.lax.map(jax.value_and_grad(L.single), t, batch_size=chunk))
        sizes = [int(v) for v in os.environ["TIMING_SIZES"].split(",")] if os.environ.get("TIMING_SIZES") else ([1, 400, 1600] if dev == "gpu" else [1, 16])
        for n in sizes:
            for kind in ("value", "value+grad"):
                if n == 1:
                    fn = f1 if kind == "value" else g1
                    x = [jnp.asarray(pts[i]) for i in range(8)]
                else:
                    fn = fb if kind == "value" else gb
                    reps = np.resize(np.arange(400), n)
                    x = [jnp.asarray(pts[reps] + 1e-9 * i) for i in range(4)]
                try:
                    t0 = time.perf_counter(); jax.block_until_ready(fn(x[0])); tc = time.perf_counter() - t0
                    ts = []
                    nrep = 20 if n == 1 else 5
                    for i in range(nrep):
                        t0 = time.perf_counter(); jax.block_until_ready(fn(x[i % len(x)])); ts.append(time.perf_counter() - t0)
                    tm = float(np.median(ts))
                    mem = None
                    if dev == "gpu":
                        ms = device.memory_stats() or {}
                        mem = ms.get("peak_bytes_in_use", 0) / 2**30
                    r = dict(model=tag, device=dev, precision=prec, chunk=chunk, n=n, kind=kind, compile_s=tc,
                             median_s=tm, points_per_s=n / tm, peak_gb=mem)
                except Exception as e:  # noqa: BLE001
                    r = dict(model=tag, device=dev, precision=prec, chunk=chunk, n=n, kind=kind, error=str(e)[:200])
                print("[timing] " + json.dumps(r), flush=True)
                out.append(r)
    with open(f"{WORK}/timing_{tag}_{dev}_{prec}_{chunk}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
