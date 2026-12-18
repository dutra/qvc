"""Nested slice sampling (blackjax.nss, blackjax 1.7.1) on the GPU: ln Z, its error, posterior summary.
usage: run_nss.py TARGET --nlive N --ndel K --steps S --seed SEED [--prec f64|mixed|f32] [--maxmin 30] [--tag T]
Termination: ln(Z_dead + Z_live) - ln Z_dead < 0.01 (as dynesty's dlogz 0.01).
ln Z and error: blackjax.ns.utils.log_weights on dead + final live points, 200 simulated volume sequences.
"""
import argparse
import json
import os
import time

import numpy as np

import jax
import jax.numpy as jnp

import targets as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--nlive", type=int, default=500)
    ap.add_argument("--ndel", type=int, default=250)
    ap.add_argument("--steps", type=int, default=0, help="inner slice steps (0: 2*d)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prec", default="f64")
    ap.add_argument("--maxmin", type=float, default=30.0)
    ap.add_argument("--dlogz", type=float, default=0.01)
    ap.add_argument("--tag", default="")
    ap.add_argument("--agn-relation", choices=("straight", "logcosh"), default="straight")
    mode = ap.add_argument_group("AGN-only selection prediction (uses float64)")
    mode.add_argument("--predict-selection", metavar="OFF.npz", help="Reuse a selection-off posterior to estimate the selected posterior and evidence")
    mode.add_argument("--selection-table", help="Gate probability NPZ for prediction, defaults to QVC_EIV_SELECTION_TABLE")
    mode.add_argument("--training", type=int, default=160)
    mode.add_argument("--candidates", type=int, default=32768)
    mode.add_argument("--checks", type=int, default=640)
    mode.add_argument("--omega-shape", type=float, default=1., help="Beta(1,b) proposal shape on the Om0 prior interval")
    a = ap.parse_args()
    if a.predict_selection:
        from selection_prediction import predict
        a.selection_table = a.selection_table or os.environ.get("QVC_EIV_SELECTION_TABLE")
        if not a.selection_table:
            ap.error("--predict-selection requires --selection-table or QVC_EIV_SELECTION_TABLE")
        predict(a, T.WORK)
        return
    if a.selection_table:
        ap.error("--selection-table requires --predict-selection")

    import blackjax
    from blackjax.ns import utils as nsu
    from blackjax.ns.base import NSInfo
    from selection_prediction import fingerprint
    hashes = fingerprint(T.WORK, a.target) if a.target in ("lcdm", "w0wa") else None
    if a.agn_relation == "logcosh":
        a.tag += "_logcosh"
    tgt = T.build(a.target, a.prec, a.agn_relation)
    d = tgt["d"]
    steps = a.steps or 2 * d
    ll = T.cube_loglike(tgt)
    algo = blackjax.nss(logprior_fn=T.cube_logprior, loglikelihood_fn=ll, num_inner_steps=steps, num_delete=a.ndel)
    key = jax.random.PRNGKey(a.seed)
    key, k0, k1 = jax.random.split(key, 3)
    u0 = jax.random.uniform(k0, (a.nlive, d), dtype=jnp.float64)
    t0 = time.time()
    state = jax.jit(algo.init)(u0, k1)
    step = jax.jit(algo.step)
    dead = []
    n_evals = a.nlive
    n_iter = 0
    stop_crit = float(np.log(np.expm1(a.dlogz)))
    t_first = None
    status = "converged"
    while True:
        key, sk = jax.random.split(key)
        state, info = step(sk, state)
        if t_first is None:
            jax.block_until_ready(state); t_first = time.time() - t0
        ui = info.update_info
        n_evals += int(np.sum(2 + np.asarray(ui.num_expansions) + np.asarray(ui.num_shrink)))
        dead.append(NSInfo(info.particles, None))
        n_iter += 1
        lz, lzl = float(state.integrator.logZ), float(state.integrator.logZ_live)
        if n_iter % 20 == 0:
            print(f"[nss] it {n_iter} dead {n_iter * a.ndel} logZ {lz:.3f} logZ_live {lzl:.3f} "
                  f"L* {float(info.particles.loglikelihood.max()):.3f} evals {n_evals} t {time.time() - t0:.0f}s", flush=True)
        if np.isfinite(lz) and lzl - lz < stop_crit:
            break
        if time.time() - t0 > 60 * a.maxmin:
            status = "stopped_time_limit"
            break
    wall = time.time() - t0
    final = nsu.finalise(state, dead, update_info=False)
    lw = nsu.log_weights(jax.random.PRNGKey(a.seed + 100), final, shape=200)
    lz_samples = np.asarray(jax.scipy.special.logsumexp(lw, axis=0))
    lnz, lnz_err = float(np.mean(lz_samples)), float(np.std(lz_samples))
    lnz_re = None
    if a.prec != "f64" and tgt["truth"] is None:
        # re-evaluate every dead / live point in float64 and redo the volume integral with the same random volumes
        t64 = T.build(a.target, "f64", a.agn_relation)
        f64b = jax.jit(jax.vmap(T.cube_loglike(t64)))
        pu = np.asarray(final.particles.position)
        l64 = np.concatenate([np.asarray(f64b(jnp.asarray(pu[i:i + 400]))) for i in range(0, len(pu), 400)])
        lmix = np.asarray(final.particles.loglikelihood)
        fin = final._replace(particles=final.particles._replace(
            loglikelihood=jnp.asarray(l64),
            loglikelihood_birth=jnp.asarray(np.asarray(final.particles.loglikelihood_birth))))
        lw64 = nsu.log_weights(jax.random.PRNGKey(a.seed + 100), fin, shape=200)
        lnz_re = float(np.mean(np.asarray(jax.scipy.special.logsumexp(lw64, axis=0))))
        ok = np.isfinite(l64) & np.isfinite(lmix)
        top = ok & (l64 > np.max(l64[ok]) - 60)
        print(f"[nss] float64 re-evaluation: lnZ {lnz_re:.4f} (mixed {lnz:.4f}); |dlnL| over points within 60 of max: "
              f"max {np.max(np.abs(l64 - lmix)[top]):.2e} mean {np.mean((lmix - l64)[top]):+.2e}", flush=True)
    # posterior
    w = np.asarray(lw.mean(axis=-1)); w = np.exp(w - w.max()); w /= w.sum()
    pos_u = np.asarray(final.particles.position)
    ess = float(1.0 / np.sum(w ** 2))
    idx = np.random.default_rng(a.seed).choice(len(w), size=4000, p=w)
    post = np.asarray(tgt["prior"].from_unit(jnp.asarray(pos_u[idx])))
    summ = {l: dict(median=float(np.median(post[:, i])), std=float(np.std(post[:, i])),
                    q16=float(np.percentile(post[:, i], 16)), q84=float(np.percentile(post[:, i], 84)))
            for i, l in enumerate(tgt["labels"])}
    res = dict(sampler="blackjax.nss", target=a.target, precision=a.prec, nlive=a.nlive, ndel=a.ndel, steps=steps,
               seed=a.seed, status=status, iterations=n_iter, n_dead=n_iter * a.ndel, n_evals_approx=n_evals,
               wall_s=wall, first_step_s=t_first, lnZ=lnz, lnZ_err=lnz_err, lnZ_f64_reeval=lnz_re, truth=tgt["truth"],
               lnZ_minus_truth=(lnz - tgt["truth"]) if tgt["truth"] is not None else None, ess=ess,
               max_logl=float(np.max(np.asarray(final.particles.loglikelihood))), posterior=summ)
    if hashes is not None:
        res.update(input_sha256=hashes, labels=tgt["labels"], info=tgt["info"])
    print("[nss] RESULT " + json.dumps({k: v for k, v in res.items() if k != "posterior"}), flush=True)
    for l, s in summ.items():
        print(f"[nss]   {l}: {s['median']:.4f} +- {s['std']:.4f}", flush=True)
    out = os.path.join(T.WORK, f"nss_{a.target}_{a.prec}_n{a.nlive}_k{a.ndel}_s{steps}_seed{a.seed}{a.tag}")
    json.dump(res, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", post=post)


if __name__ == "__main__":
    main()
