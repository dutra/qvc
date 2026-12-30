"""Adaptive tempered SMC (blackjax 1.7.1 adaptive_tempered kernel) on the GPU: ln Z from the tempering increments.
usage: run_smc.py TARGET --n N --mcmc M --ess 0.5 --seed SEED [--prec f64|mixed|f32] [--maxmin 30]
Inner kernel: random-walk Metropolis on the unit cube with a Gaussian proposal 2.38/sqrt(d) * scale * chol(cov),
cov = weighted covariance of the current particles (recomputed every stage), scale adapted between stages towards
an acceptance rate of 0.25. Systematic resampling. ln Z = sum of info.log_likelihood_increment.
"""
import argparse
import json
import os
import time
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from blackjax.smc import adaptive_tempered, resampling
from blackjax.smc import tempered

import targets as T


class RWState(NamedTuple):
    position: jnp.ndarray
    logdensity: jnp.ndarray


class RWInfo(NamedTuple):
    acceptance_rate: jnp.ndarray


def rw_init(position, logdensity_fn):
    return RWState(position, logdensity_fn(position))


def rw_step(rng_key, state, logdensity_fn, chol):
    k1, k2 = jax.random.split(rng_key)
    prop = state.position + chol @ jax.random.normal(k1, state.position.shape, dtype=state.position.dtype)
    lp = logdensity_fn(prop)
    log_a = jnp.where(jnp.isfinite(lp), lp - state.logdensity, -jnp.inf)
    acc = jnp.log(jax.random.uniform(k2)) < log_a
    new = RWState(jnp.where(acc, prop, state.position), jnp.where(acc, lp, state.logdensity))
    return new, RWInfo(acc.astype(jnp.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--mcmc", type=int, default=30)
    ap.add_argument("--ess", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prec", default="f64")
    ap.add_argument("--maxmin", type=float, default=30.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--agn-relation", choices=("straight", "logcosh"), default="straight")
    ap.add_argument("--batch", type=int, default=250, help="particles per lax.map batch (0: one vmap)")
    a = ap.parse_args()
    if a.agn_relation == "logcosh":
        a.tag += "_logcosh"
    tgt = T.build(a.target, a.prec, a.agn_relation)
    d = tgt["d"]
    f = tgt["loglike"]

    def loglike(u):  # finite everywhere (lambda * -inf at lambda = 0 would give nan); the prior handles the box
        v = f(jnp.clip(u, 0.0, 1.0))
        return jnp.where(jnp.isfinite(v), v, -1e300)

    kernel = adaptive_tempered.build_kernel(T.cube_logprior, loglike, rw_step, rw_init,
                                            resampling.systematic, a.ess, batch_size=a.batch)
    kernel = jax.jit(kernel, static_argnums=(2,))
    key = jax.random.PRNGKey(a.seed)
    key, k0 = jax.random.split(key)
    state = tempered.init(jax.random.uniform(k0, (a.n, d), dtype=jnp.float64))
    scale = 1.0
    lnz = 0.0
    t0 = time.time()
    stage = 0
    n_evals = a.n
    status = "converged"
    hist = []
    while float(state.tempering_param) < 1.0:
        x = np.asarray(state.particles); w = np.asarray(state.weights)
        mean = w @ x
        cov = (x - mean).T @ ((x - mean) * w[:, None]) + 1e-12 * np.eye(d)
        chol = (2.38 / np.sqrt(d)) * scale * np.linalg.cholesky(cov)
        key, sk = jax.random.split(key)
        state, info = kernel(sk, state, a.mcmc, {"chol": jnp.asarray(chol)[None]})
        inc = float(info.log_likelihood_increment)
        lnz += inc
        acc = float(np.mean(np.asarray(info.update_info.acceptance_rate)))
        scale *= float(np.exp(2.0 * (acc - 0.25)))
        n_evals += a.n * (a.mcmc + 1)
        stage += 1
        hist.append(dict(stage=stage, lam=float(state.tempering_param), inc=inc, acc=acc, scale=scale))
        if stage % 5 == 0 or float(state.tempering_param) >= 1.0:
            print(f"[smc] stage {stage} lambda {float(state.tempering_param):.3e} lnZ {lnz:.3f} acc {acc:.3f} "
                  f"scale {scale:.3f} t {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > 60 * a.maxmin:
            status = "stopped_time_limit"
            break
    wall = time.time() - t0
    x = np.asarray(state.particles); w = np.asarray(state.weights)
    idx = np.random.default_rng(a.seed).choice(len(w), size=4000, p=w / w.sum())
    post = np.asarray(tgt["prior"].from_unit(jnp.asarray(x[idx])))
    n_unique = int(len(np.unique(x, axis=0)))
    summ = {l: dict(median=float(np.median(post[:, i])), std=float(np.std(post[:, i])),
                    q16=float(np.percentile(post[:, i], 16)), q84=float(np.percentile(post[:, i], 84)))
            for i, l in enumerate(tgt["labels"])}
    res = dict(sampler="blackjax.adaptive_tempered_smc+RWM", target=a.target, precision=a.prec, n=a.n, mcmc=a.mcmc,
               target_ess=a.ess, batch=a.batch, seed=a.seed, status=status, stages=stage, n_evals=n_evals, wall_s=wall, lnZ=lnz,
               truth=tgt["truth"], lnZ_minus_truth=(lnz - tgt["truth"]) if tgt["truth"] is not None else None,
               final_unique_particles=n_unique, history=hist, posterior=summ)
    print("[smc] RESULT " + json.dumps({k: v for k, v in res.items() if k not in ("posterior", "history")}), flush=True)
    for l, s in summ.items():
        print(f"[smc]   {l}: {s['median']:.4f} +- {s['std']:.4f}", flush=True)
    res.update(labels=tgt["labels"], info=tgt["info"])
    out = os.path.join(T.WORK, f"smc_{a.target}_{a.prec}_n{a.n}_m{a.mcmc}_seed{a.seed}{a.tag}")
    json.dump(res, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", post=post)


if __name__ == "__main__":
    main()
