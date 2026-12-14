"""Capture the real Hubble-fit likelihood inputs (fast-likelihood work, 7 Dec 2026).

Called by run_att_wrelax*.sh with MODE=map MAPSCRIPT=fast_capture.py, so it receives exactly the hubble_fit argv of the
baseline run.  Same mechanism as Wrelax22k_tauz_dec06/scripts/tauz_capture.py: seeded default_rng, serial stand-in for
the spawn pool, stops where the dynesty sampler is built (no sampling).  Saves the captured loglike kwargs, labels and
ndim to <out>/capture.pkl (pickle), so later checks can evaluate the same likelihood inputs with any code version.
usage: fast_capture.py --seed S --out OUT --nproc N -- hubble_fit.py [flags...] LC.h5
"""
import multiprocessing
import os
import pickle
import runpy
import sys

import numpy as np


class Captured(Exception):
    pass


def main():
    k = sys.argv.index("--")
    args = sys.argv[1:k]
    seed = int(args[args.index("--seed") + 1])
    out = args[args.index("--out") + 1]
    orig = np.random.default_rng
    count = {"n": 0}

    def seeded(s=None, *a, **kw):
        if s is None and not a:
            v = seed + count["n"]; count["n"] += 1
            return orig(v)
        return orig(s, *a, **kw)
    np.random.default_rng = seeded

    class FakePool:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def map(self, f, it): return list(map(f, it))

    class FakeCtx:
        def Pool(self, *a, **kw): return FakePool()
    orig_ctx = multiprocessing.get_context
    multiprocessing.get_context = lambda method=None: FakeCtx() if method == "spawn" else orig_ctx(method)

    cap = {}

    class Stub:
        def __init__(self, loglike, ptform, ndim, logl_kwargs=None, ptform_kwargs=None, **kw):
            cap.update(loglike=loglike, ndim=ndim, logl_kwargs=logl_kwargs, labels=list(ptform_kwargs["model_labels"]),
                       priors=ptform_kwargs["priors"], sampler_kw={k: v for k, v in kw.items() if k not in ("pool", "rstate")})
            raise Captured()
    import dynesty
    dynesty.DynamicNestedSampler = Stub
    shen_mode = os.environ.get("QVC_CAPTURE_EIV_SHEN_MODE", "").strip()
    if shen_mode:
        # [gpu copy] capture-only override: the EIV prior path (hubble_eiv_lf.build_eiv_lf_table) calls
        # build_completeness_lf without shen_lf_mode; fill it in for those calls only (explicit callers keep theirs).
        import qvc.hubble.completeness_mock_catalog as CMC
        _orig_bcl = CMC.build_completeness_lf

        def _bcl(lf_model, *a, **kw2):
            if str(lf_model).strip().lower() == "shen" and "shen_lf_mode" not in kw2:
                kw2["shen_lf_mode"] = shen_mode
                print(f"[capture] EIV LF table: shen_lf_mode override -> {shen_mode}", flush=True)
            return _orig_bcl(lf_model, *a, **kw2)
        CMC.build_completeness_lf = _bcl
    sys.argv = sys.argv[k + 1:]
    try:
        runpy.run_module("qvc.hubble.hubble_fit", run_name="__main__", alter_sys=True)
    except Captured:
        pass
    if not cap:
        print("[capture] FAILED: sampler never constructed"); sys.exit(1)
    os.makedirs(out, exist_ok=True)
    kw = dict(cap["logl_kwargs"])  # [gpu copy] plain dict: the evidence-settings code passes a lazily pickled mapping
    kw["agn_data"] = {k: np.asarray(v) for k, v in dict(kw["agn_data"]).items()}
    print("[capture] logl_kwargs type", type(cap["logl_kwargs"]).__name__, "agn_data type", type(cap["logl_kwargs"]["agn_data"]).__name__, "lf", kw.get("eiv_lf_model"))
    print(f"[capture] loglike {cap['loglike']!r}; ndim {cap['ndim']}; labels {cap['labels']}")
    print(f"[capture] sampler kwargs {cap['sampler_kw']}")
    print(f"[capture] logl_kwargs keys {sorted(kw)}")
    agn = kw["agn_data"]
    print(f"[capture] agn_data type {type(agn).__name__}, {len(agn)} columns, N = {len(agn['z'])}")
    sizes = {}
    for key, v in agn.items():
        try:
            sizes[key] = len(pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception as exc:  # noqa: BLE001
            sizes[key] = -1
    tot = len(pickle.dumps(kw, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"[capture] pickled logl_kwargs: {tot / 1e6:.2f} MB; agn_data columns by size (MB): "
          + ", ".join(f"{k}={s / 1e6:.2f}" for k, s in sorted(sizes.items(), key=lambda t: -t[1])[:25]))
    fn = os.path.join(out, "capture.pkl")
    with open(fn, "wb") as f:
        pickle.dump(dict(logl_kwargs=kw, labels=cap["labels"], ndim=cap["ndim"], priors=cap["priors"],
                         loglike_repr=repr(cap["loglike"])), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[capture] saved {fn} ({os.path.getsize(fn) / 1e6:.1f} MB)")
    print("[capture] DONE")


if __name__ == "__main__":
    main()
