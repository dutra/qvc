"""NUTS (NumPyro) sampling of the latent-lf EIV Hubble fit, and Savage-Dickey ratios for nested models.

Selected with the environment variable ``QVC_HUBBLE_SAMPLER=nuts`` (unset, empty or ``dynesty``: the default
dynesty sampler, unchanged). ``hubble_fit`` then builds :class:`NutsDynestyAdapter` where it would build the
dynesty ``DynamicNestedSampler``: the adapter receives the same log-likelihood keyword arguments (the same data,
cuts, pivots, luminosity-function table and prior bounds), samples the posterior with NUTS on the JAX port of
the likelihood (:mod:`qvc.hubble.hubble_eiv_jax`) and returns a dynesty-like ``results`` object holding the NUTS
draws as equal-weight samples. Everything downstream in ``hubble_fit`` (equal-weight resampling, per-object
summaries, checkpoint file, figures) then runs unchanged. It requires ``QVC_HUBBLE_BLOBS=recompute`` (the per-object
values are recomputed with the numpy likelihood at the posterior points, which also compares the numpy and JAX
log-likelihoods at every distinct posterior point). There is no evidence: logZ is stored as NaN, and nested
models are compared with the Savage-Dickey density ratio (:func:`savage_dickey`).

Priors: the dynesty priors exactly (uniform in every sampled coordinate, bounds from ``get_model_params``),
sampled in unconstrained space through NumPyro's transforms (Jacobians included). AGN-only fits have an exact
degeneracy: a change of H0 shifts every latent luminosity by delta = 5 log10(H0 / 70), compensated by
M0 -> M0 + delta and tau0 -> tau0 - tau_L delta. The sampler therefore uses M0' = M0 - delta and
tau0' = tau0 + tau_L delta (the likelihood at H0 = 70) with the factor ln w(M0', tau0', tau_L), where w is the H0
length allowed by the three prior boxes, and draws H0 afterwards from its exact conditional (uniform on the allowed
interval). The implied joint prior of (M0, tau0, H0, ...) is the dynesty one, box edges included.

Settings (environment variables, all optional):
  QVC_NUTS_CHAINS (4), QVC_NUTS_WARMUP (1000), QVC_NUTS_SAMPLES (1000, per chain), QVC_NUTS_TARGET_ACCEPT (0.9),
  QVC_NUTS_MAX_TREE_DEPTH (10), QVC_NUTS_DENSE_MASS (1), QVC_NUTS_THREADS_PER_CHAIN (default NUM_CORES // chains,
  at least 1), QVC_NUTS_PARALLEL (1: one spawn process per chain pinned to its own cores; 0: chains in turn in this
  process), QVC_NUTS_INIT_DRAWS (64), QVC_NUTS_INIT_OPT (4), QVC_NUTS_SEED (default: from the fit's seeded rng),
  QVC_NUTS_REPARAM_H0 (auto | 0 | 1).
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

SAMPLER_ENV = "QVC_HUBBLE_SAMPLER"
H0_REF = 70.0
REPARAM_SUFFIX = "_h70"


# ---------------------------------------------------------------------------
# Selection hook
# ---------------------------------------------------------------------------
def sampler_name_from_env():
    raw = os.environ.get(SAMPLER_ENV, "").strip().lower()
    if raw in ("", "dynesty"):
        return "dynesty"
    if raw == "nuts":
        return "nuts"
    raise ValueError(f"{SAMPLER_ENV} must be unset, 'dynesty' or 'nuts', got {raw!r}.")


def sampler_class_from_env(default):
    """The sampler class hubble_fit builds: ``default`` (dynesty) unless QVC_HUBBLE_SAMPLER=nuts."""
    return NutsDynestyAdapter if sampler_name_from_env() == "nuts" else default


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


def _env_float(name, default):
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else float(default)


def nuts_settings_from_env(num_cores=None):
    chains = _env_int("QVC_NUTS_CHAINS", 4)
    if num_cores is None:
        num_cores = _env_int("NUM_CORES", os.cpu_count() or 1)
    threads = _env_int("QVC_NUTS_THREADS_PER_CHAIN", max(1, int(num_cores) // max(1, chains)))
    reparam = os.environ.get("QVC_NUTS_REPARAM_H0", "auto").strip().lower() or "auto"
    if reparam not in ("auto", "0", "1"):
        raise ValueError(f"QVC_NUTS_REPARAM_H0 must be auto, 0 or 1, got {reparam!r}.")
    seed_raw = os.environ.get("QVC_NUTS_SEED", "").strip()
    return dict(
        chains=chains,
        warmup=_env_int("QVC_NUTS_WARMUP", 1000),
        samples=_env_int("QVC_NUTS_SAMPLES", 1000),
        target_accept=_env_float("QVC_NUTS_TARGET_ACCEPT", 0.9),
        max_tree_depth=_env_int("QVC_NUTS_MAX_TREE_DEPTH", 10),
        dense_mass=bool(_env_int("QVC_NUTS_DENSE_MASS", 1)),
        threads_per_chain=threads,
        parallel=bool(_env_int("QVC_NUTS_PARALLEL", 1)),
        init_draws=_env_int("QVC_NUTS_INIT_DRAWS", 64),
        init_opt=_env_int("QVC_NUTS_INIT_OPT", 4),
        seed=None if not seed_raw else int(seed_raw),
        reparam_h0=reparam,
    )


# ---------------------------------------------------------------------------
# H0 reparametrization (AGN only)
# ---------------------------------------------------------------------------
def h0_delta_bounds(h0_bounds, h0_ref=H0_REF):
    lo, hi = (float(v) for v in h0_bounds)
    return 5.0 * math.log10(lo / h0_ref), 5.0 * math.log10(hi / h0_ref)


def reparam_boxes(priors):
    """Bounding boxes of M0' = M0 - delta and tau0' = tau0 + tau_L delta (the sampler's uniform priors)."""
    d_lo, d_hi = h0_delta_bounds(priors["H0"])
    m_lo, m_hi = priors["M0_agn"]
    t_lo, t_hi = priors["eiv_tau0"]
    l_lo, l_hi = priors["eiv_tau_lum"]
    span = max(abs(l_lo), abs(l_hi)) * max(abs(d_lo), abs(d_hi))
    return (m_lo - d_hi, m_hi - d_lo), (t_lo - span, t_hi + span)


def h0_delta_interval(m0p, tau0p, tau_l, priors, xp=np):
    """Interval [lo, hi] of delta = 5 log10(H0/70) allowed by the H0, M0 and tau0 boxes at (M0', tau0', tau_L)."""
    d_lo, d_hi = h0_delta_bounds(priors["H0"])
    m_lo, m_hi = priors["M0_agn"]
    c, d = priors["eiv_tau0"]
    lo = xp.maximum(d_lo, m_lo - m0p)
    hi = xp.minimum(d_hi, m_hi - m0p)
    # c <= tau0' - tau_L delta <= d  <=>  tau_L delta in [tau0' - d, tau0' - c]
    tiny = 1e-300
    safe = xp.where(xp.abs(tau_l) > tiny, tau_l, 1.0)
    a1 = (tau0p - d) / safe
    a2 = (tau0p - c) / safe
    t_lo = xp.where(tau_l > tiny, a1, xp.where(tau_l < -tiny, a2, -xp.inf))
    t_hi = xp.where(tau_l > tiny, a2, xp.where(tau_l < -tiny, a1, xp.inf))
    inside = xp.logical_and(xp.asarray(tau0p) - d <= 0.0, xp.asarray(tau0p) - c >= 0.0)
    t_lo = xp.where(xp.logical_and(xp.abs(tau_l) <= tiny, xp.logical_not(inside)), xp.inf, t_lo)
    lo = xp.maximum(lo, t_lo)
    hi = xp.minimum(hi, t_hi)
    return lo, hi


def log_h0_width(m0p, tau0p, tau_l, priors, xp=np, h0_ref=H0_REF):
    """ln of the H0 length allowed at (M0', tau0', tau_L); -inf where empty."""
    lo, hi = h0_delta_interval(m0p, tau0p, tau_l, priors, xp=xp)
    w = h0_ref * (10.0 ** (hi / 5.0) - 10.0 ** (xp.minimum(lo, hi) / 5.0))
    return xp.where(hi > lo, xp.log(xp.where(hi > lo, w, 1.0)), -xp.inf)


def draw_h0_given(m0p, tau0p, tau_l, priors, rng, h0_ref=H0_REF):
    """Exact conditional draw of H0 (uniform on its allowed interval); returns (H0, M0, tau0)."""
    lo, hi = h0_delta_interval(np.asarray(m0p), np.asarray(tau0p), np.asarray(tau_l), priors, xp=np)
    if np.any(~(hi > lo)):
        raise RuntimeError("H0 reparametrization: a sample has an empty H0 interval.")
    h_lo = h0_ref * 10.0 ** (lo / 5.0)
    h_hi = h0_ref * 10.0 ** (hi / 5.0)
    h0 = h_lo + (h_hi - h_lo) * rng.random(np.shape(m0p))
    delta = 5.0 * np.log10(h0 / h0_ref)
    return h0, m0p + delta, tau0p - tau_l * delta


# ---------------------------------------------------------------------------
# NumPyro model
# ---------------------------------------------------------------------------
def build_numpyro_model(loglike, priors, labels, *, reparam_h0):
    """NumPyro model with the dynesty priors; loglike(dict) -> scalar (JAX)."""
    import numpyro
    import numpyro.distributions as dist

    labels = list(labels)
    if reparam_h0:
        (mp_lo, mp_hi), (tp_lo, tp_hi) = reparam_boxes(priors)

    def model():
        p = {}
        for lab in labels:
            lo, hi = (float(v) for v in priors[lab])
            if lo == hi:
                p[lab] = lo
            elif reparam_h0 and lab == "H0":
                p[lab] = H0_REF
            elif reparam_h0 and lab == "M0_agn":
                p[lab] = numpyro.sample("M0_agn" + REPARAM_SUFFIX, dist.Uniform(mp_lo, mp_hi))
            elif reparam_h0 and lab == "eiv_tau0":
                p[lab] = numpyro.sample("eiv_tau0" + REPARAM_SUFFIX, dist.Uniform(tp_lo, tp_hi))
            else:
                p[lab] = numpyro.sample(lab, dist.Uniform(lo, hi))
        if reparam_h0:
            import jax.numpy as jnp

            numpyro.factor("h0_width", log_h0_width(p["M0_agn"], p["eiv_tau0"], p["eiv_tau_lum"], priors, xp=jnp))
        numpyro.factor("loglike", loglike(p))

    return model


def sampled_site_names(priors, labels, *, reparam_h0):
    out = []
    for lab in labels:
        lo, hi = priors[lab]
        if lo == hi or (reparam_h0 and lab == "H0"):
            continue
        out.append(lab + REPARAM_SUFFIX if reparam_h0 and lab in ("M0_agn", "eiv_tau0") else lab)
    return out


def to_original(site_samples, priors, labels, *, reparam_h0, rng):
    """(n, ndim) array in ``labels`` order from the sampled sites (H0 drawn from its conditional if reparam)."""
    n = len(next(iter(site_samples.values())))
    out = np.empty((n, len(labels)))
    if reparam_h0:
        h0, m0, tau0 = draw_h0_given(
            np.asarray(site_samples["M0_agn" + REPARAM_SUFFIX]),
            np.asarray(site_samples["eiv_tau0" + REPARAM_SUFFIX]),
            np.asarray(site_samples["eiv_tau_lum"]),
            priors,
            rng,
        )
        derived = {"H0": h0, "M0_agn": m0, "eiv_tau0": tau0}
    for i, lab in enumerate(labels):
        lo, hi = priors[lab]
        if reparam_h0 and lab in derived:
            out[:, i] = derived[lab]
        elif lo == hi:
            out[:, i] = float(lo)
        else:
            out[:, i] = np.asarray(site_samples[lab])
    return out


# ---------------------------------------------------------------------------
# One chain
# ---------------------------------------------------------------------------
def _log(msg, chain=None):
    tag = "[nuts]" if chain is None else f"[nuts chain {chain}]"
    print(f"{tag} {msg}", flush=True)


def _build_likelihood(payload):
    from qvc.hubble.hubble_eiv_jax import EivJaxLikelihood

    return EivJaxLikelihood(
        payload["static"],
        payload["cosmo_model"],
        early_de_guard=payload["early_de_guard"],
        tau_z_fixed=payload.get("tau_z_fixed"),
        err_scale_fixed=payload.get("err_scale_fixed"),
        distance_mode=payload.get("distance_mode", "exact"),
    )


def run_one_chain(payload):
    """Initialize (random draws + L-BFGS in unconstrained space, used only as a start) and run one NUTS chain."""
    cpus = payload.get("cpus")
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.util import initialize_model
    from scipy.optimize import minimize

    chain = int(payload["chain"])
    s = payload["settings"]
    priors = payload["priors"]
    labels = payload["labels"]
    reparam = payload["reparam_h0"]
    t_start = time.time()
    lik = _build_likelihood(payload)
    model = build_numpyro_model(lik.loglike, priors, labels, reparam_h0=reparam)
    key = jax.random.PRNGKey(int(payload["seed"]))
    key, k_init, k_draw, k_warm = jax.random.split(key, 4)
    info = initialize_model(k_init, model, dynamic_args=False)
    z0 = info.param_info.z
    flat0, unravel = ravel_pytree(z0)
    dim = flat0.size
    potential = jax.jit(lambda x: info.potential_fn(unravel(x)))
    vg = jax.jit(jax.value_and_grad(lambda x: info.potential_fn(unravel(x))))

    # timing of one log-likelihood + gradient evaluation (after compilation)
    t0 = time.time()
    jax.block_until_ready(vg(flat0))
    t_compile = time.time() - t0
    n_rep = 5
    t0 = time.time()
    for _ in range(n_rep):
        jax.block_until_ready(vg(flat0 + 1e-6 * _))
    t_grad = (time.time() - t0) / n_rep
    _log(f"threads (cpus) {len(cpus) if cpus else 'all'}; compile {t_compile:.1f} s; one value+gradient {1e3 * t_grad:.1f} ms", chain)

    # initialization: random unconstrained draws, best few polished with L-BFGS
    draws = jax.random.uniform(k_draw, (int(s["init_draws"]), dim), minval=-2.0, maxval=2.0)
    pe = np.array([float(potential(d)) for d in draws])
    pe = np.where(np.isfinite(pe), pe, np.inf)
    order = np.argsort(pe)[: max(1, int(s["init_opt"]))]
    n_eval_opt = len(draws)
    best = None
    opt_values = []
    for idx in order:
        def fun(x):
            v, g = vg(jnp.asarray(x))
            v = float(v)
            g = np.asarray(g, dtype=float)
            if not np.isfinite(v) or not np.all(np.isfinite(g)):
                return 1e300, np.zeros_like(g)
            return v, g

        res = minimize(fun, np.asarray(draws[idx], dtype=float), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=2000, maxfun=4000))
        n_eval_opt += int(res.nfev)
        opt_values.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res
    _log(f"init: {len(draws)} random draws, {len(order)} polished; potential at the optima {sorted(opt_values)}; "
         f"{n_eval_opt} evaluations; {time.time() - t_start:.1f} s so far", chain)
    init_params = unravel(jnp.asarray(best.x))

    kernel = NUTS(model, dense_mass=bool(s["dense_mass"]), target_accept_prob=float(s["target_accept"]),
                  max_tree_depth=int(s["max_tree_depth"]))
    mcmc = MCMC(kernel, num_warmup=int(s["warmup"]), num_samples=int(s["samples"]), num_chains=1,
                progress_bar=False)
    t_w = time.time()
    mcmc.warmup(k_warm, init_params=init_params, extra_fields=("num_steps", "diverging"), collect_warmup=True)
    ef_w = mcmc.get_extra_fields()
    t_warm = time.time() - t_w
    n_grad_warm = int(np.sum(np.asarray(ef_w["num_steps"])))
    n_div_warm = int(np.sum(np.asarray(ef_w["diverging"])))
    _log(f"warmup {s['warmup']} iterations in {t_warm:.1f} s; {n_grad_warm} gradient evaluations; "
         f"{n_div_warm} divergences during warmup; step size {float(mcmc.post_warmup_state.adapt_state.step_size):.4g}", chain)
    t_s = time.time()
    mcmc.run(mcmc.post_warmup_state.rng_key,
             extra_fields=("num_steps", "diverging", "potential_energy", "accept_prob"))
    t_samp = time.time() - t_s
    ef = mcmc.get_extra_fields()
    sites = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    num_steps = np.asarray(ef["num_steps"])
    div = np.asarray(ef["diverging"])
    tree_depth = np.floor(np.log2(np.maximum(num_steps, 1))).astype(int)
    _log(f"sampling {s['samples']} draws in {t_samp:.1f} s; {int(num_steps.sum())} gradient evaluations; "
         f"{int(div.sum())} divergences; mean accept {float(np.mean(ef['accept_prob'])):.3f}; "
         f"max tree depth hit {int(np.sum(num_steps >= 2 ** int(s['max_tree_depth']) - 1))} times", chain)

    # original parameterization and the log-likelihood at every draw
    rng = np.random.default_rng(int(payload["seed"]) + 7919)
    theta = to_original(sites, priors, labels, reparam_h0=reparam, rng=rng)
    f_ll = lik.loglike_vector(labels)
    logl = np.asarray(jax.lax.map(f_ll, jnp.asarray(theta)))
    t_total = time.time() - t_start
    return dict(
        chain=chain,
        theta=theta,
        logl=logl,
        sites=sites,
        diverging=div.astype(bool),
        num_steps=num_steps.astype(int),
        accept_prob=np.asarray(ef["accept_prob"], dtype=float),
        potential_energy=np.asarray(ef["potential_energy"], dtype=float),
        tree_depth=tree_depth,
        n_grad_warmup=n_grad_warm,
        n_div_warmup=n_div_warm,
        n_eval_init=n_eval_opt,
        init_potentials=sorted(opt_values),
        step_size=float(mcmc.post_warmup_state.adapt_state.step_size),
        seconds=dict(total=t_total, compile=t_compile, warmup=t_warm, sampling=t_samp),
        seconds_per_grad=t_grad,
        cpus=list(cpus) if cpus else None,
    )


# ---------------------------------------------------------------------------
# Several chains
# ---------------------------------------------------------------------------
def _cpu_sets(n_chains, threads_per_chain):
    if not hasattr(os, "sched_getaffinity"):
        return [None] * n_chains
    avail = sorted(os.sched_getaffinity(0))
    need = n_chains * threads_per_chain
    if need > len(avail):
        raise ValueError(f"NUTS: {n_chains} chains x {threads_per_chain} threads = {need} > {len(avail)} allowed CPUs.")
    return [avail[c * threads_per_chain:(c + 1) * threads_per_chain] for c in range(n_chains)]


def run_nuts(static, cosmo_model, priors, labels, *, early_de_guard=False, only_agn=True, settings=None, seed=0,
             tau_z_fixed=None, err_scale_fixed=None, distance_mode="exact"):
    """Run the chains; return dict with per-chain results, stacked arrays and diagnostics."""
    s = dict(nuts_settings_from_env() if settings is None else settings)
    priors = OrderedDict((k, (float(v[0]), float(v[1]))) for k, v in priors.items())
    labels = list(labels)
    h0_free = "H0" in labels and priors["H0"][0] < priors["H0"][1]
    if s["reparam_h0"] == "auto":
        reparam = bool(only_agn and h0_free and "M0_agn" in labels and "eiv_tau0" in labels)
    else:
        reparam = s["reparam_h0"] == "1"
        if reparam and not (only_agn and h0_free):
            raise ValueError("QVC_NUTS_REPARAM_H0=1 needs an AGN-only fit with a free H0.")
    n_chains = int(s["chains"])
    cpus = _cpu_sets(n_chains, int(s["threads_per_chain"]))
    base = dict(static=static, cosmo_model=cosmo_model, priors=dict(priors), labels=labels,
                early_de_guard=bool(early_de_guard), reparam_h0=reparam, settings=s,
                tau_z_fixed=tau_z_fixed, err_scale_fixed=err_scale_fixed, distance_mode=distance_mode)
    payloads = [dict(base, chain=c, seed=int(seed) * 1000 + c, cpus=cpus[c]) for c in range(n_chains)]
    _log(f"{cosmo_model}: {n_chains} chains x ({s['warmup']} warmup + {s['samples']} draws), dense mass "
         f"{s['dense_mass']}, target accept {s['target_accept']}, max tree depth {s['max_tree_depth']}, "
         f"{s['threads_per_chain']} thread(s) per chain, parallel {s['parallel']}, H0 reparametrization {reparam}, "
         f"N = {np.asarray(static['z']).size} objects, seed {seed}")
    t0 = time.time()
    if s["parallel"] and n_chains > 1:
        with multiprocessing.get_context("spawn").Pool(processes=n_chains) as pool:
            chains = pool.map(run_one_chain, payloads)
    else:
        chains = [run_one_chain(p) for p in payloads]
    wall = time.time() - t0
    chains = sorted(chains, key=lambda r: r["chain"])
    site_names = sampled_site_names(priors, labels, reparam_h0=reparam)
    diag = chain_diagnostics(
        {**{lab: np.stack([c["theta"][:, i] for c in chains]) for i, lab in enumerate(labels)
            if priors[lab][0] < priors[lab][1]},
         **{nm: np.stack([c["sites"][nm] for c in chains]) for nm in site_names if nm.endswith(REPARAM_SUFFIX)}}
    )
    n_grad = int(sum(c["n_grad_warmup"] + int(c["num_steps"].sum()) for c in chains))
    n_init = int(sum(c["n_eval_init"] for c in chains))
    summary = dict(
        sampler="nuts",
        cosmo_model=cosmo_model,
        labels=labels,
        sampled_sites=site_names,
        reparam_h0=reparam,
        settings=s,
        seed=int(seed),
        wall_seconds=wall,
        chain_seconds=[c["seconds"] for c in chains],
        seconds_per_grad=[c["seconds_per_grad"] for c in chains],
        n_grad_evaluations=n_grad,
        n_init_evaluations=n_init,
        n_divergences=int(sum(int(c["diverging"].sum()) for c in chains)),
        n_divergences_warmup=int(sum(c["n_div_warmup"] for c in chains)),
        divergences_per_chain=[int(c["diverging"].sum()) for c in chains],
        max_tree_depth_hits=int(sum(int(np.sum(c["num_steps"] >= 2 ** int(s["max_tree_depth"]) - 1)) for c in chains)),
        mean_accept=[float(np.mean(c["accept_prob"])) for c in chains],
        step_size=[c["step_size"] for c in chains],
        init_potentials=[c["init_potentials"] for c in chains],
        diagnostics=diag,
    )
    _log(f"done in {wall:.1f} s wall; {n_grad} gradient evaluations in NUTS (+{n_init} for the starts); "
         f"{summary['n_divergences']} divergences after warmup")
    for name, d in diag.items():
        _log(f"  {name:24s} median {d['median']:+.5g}  16-84% [{d['q16']:+.5g}, {d['q84']:+.5g}]  "
             f"R-hat {d['rhat']:.4f}  ESS bulk {d['ess']:.0f}")
    return dict(chains=chains, summary=summary)


def chain_diagnostics(arrays):
    """Split R-hat and effective sample size (NumPyro's estimators) of (n_chains, n_draws) arrays."""
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    out = OrderedDict()
    for name, x in arrays.items():
        x = np.asarray(x, dtype=float)
        flat = x.reshape(-1)
        q16, q50, q84 = np.percentile(flat, [16, 50, 84])
        rhat = float(split_gelman_rubin(x)) if x.shape[1] >= 4 else float("nan")
        ess = float(effective_sample_size(x)) if x.shape[1] >= 4 else float("nan")
        out[name] = dict(median=float(q50), q16=float(q16), q84=float(q84), mean=float(flat.mean()),
                         std=float(flat.std()), rhat=rhat, ess=ess)
    return out


# ---------------------------------------------------------------------------
# Savage-Dickey density ratio
# ---------------------------------------------------------------------------
def uniform_prior_log_density(point, bounds, guard=None, n_grid=200001):
    """ln prior density at ``point`` of independent uniforms on ``bounds``, truncated by ``guard``.

    ``guard`` (optional) is a vectorized function of a dict of arrays returning True where allowed, depending on at
    most two of the parameters; the truncated box is renormalized (the allowed fraction is integrated numerically
    on a fine grid in the first parameter, the second exactly when the guard is a half-plane a.x < c).
    """
    names = list(point)
    logvol = float(sum(np.log(bounds[k][1] - bounds[k][0]) for k in names))
    if guard is None:
        return -logvol, 1.0
    if not bool(guard({k: np.asarray([v]) for k, v in point.items()})[0]):
        return -np.inf, float("nan")
    if len(names) == 1:
        x = np.linspace(*bounds[names[0]], n_grid)
        frac = float(np.mean(guard({names[0]: x})))
    else:
        a, b = names[:2]
        xa = np.linspace(*bounds[a], 4001)
        xb = np.linspace(*bounds[b], 4001)
        A, B = np.meshgrid(xa, xb, indexing="ij")
        frac = float(np.mean(guard({a: A, b: B})))
    return -logvol - np.log(frac), frac


def _kde_reflect_log_density(samples, point, bounds, bw_factor=1.0):
    """Gaussian KDE (Scott bandwidth x bw_factor, full covariance) with reflection at the box edges."""
    x = np.asarray(samples, dtype=float)
    n, d = x.shape
    p = np.asarray(point, dtype=float)
    cov = np.atleast_2d(np.cov(x, rowvar=False))
    h = bw_factor * n ** (-1.0 / (d + 4))
    H = cov * h * h
    Hinv = np.linalg.inv(H)
    logdet = np.linalg.slogdet(2 * np.pi * H)[1]
    copies = [x]
    for j in range(d):
        lo, hi = bounds[j]
        new = []
        for c in copies:
            for edge in (lo, hi):
                r = c.copy()
                r[:, j] = 2 * edge - r[:, j]
                new.append(r)
        copies = copies + new
    allx = np.concatenate(copies)
    diff = allx - p[None, :]
    q = np.einsum("ij,jk,ik->i", diff, Hinv, diff)
    lk = -0.5 * q - 0.5 * logdet
    m = lk.max()
    return float(m + np.log(np.sum(np.exp(lk - m))) - np.log(n)), float(h)


def _kde_logit_log_density(samples, point, bounds, bw_factor=1.0):
    """Gaussian KDE in logit-transformed coordinates, mapped back with the Jacobian."""
    x = np.asarray(samples, dtype=float)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    u = np.clip((x - lo) / (hi - lo), 1e-12, 1 - 1e-12)
    y = np.log(u) - np.log1p(-u)
    up = (np.asarray(point, dtype=float) - lo) / (hi - lo)
    yp = np.log(up) - np.log1p(-up)
    n, d = y.shape
    cov = np.atleast_2d(np.cov(y, rowvar=False))
    h = bw_factor * n ** (-1.0 / (d + 4))
    H = cov * h * h
    Hinv = np.linalg.inv(H)
    logdet = np.linalg.slogdet(2 * np.pi * H)[1]
    diff = y - yp[None, :]
    q = np.einsum("ij,jk,ik->i", diff, Hinv, diff)
    lk = -0.5 * q - 0.5 * logdet
    m = lk.max()
    logf_y = m + np.log(np.mean(np.exp(lk - m)))
    log_jac = float(np.sum(-np.log(hi - lo) - np.log(up) - np.log1p(-up)))
    return float(logf_y + log_jac)


def savage_dickey(chain_samples, names, point, bounds, *, guard=None, n_batches=10, n_boot=300, seed=0,
                  bw_factors=(0.5, 1.0, 2.0)):
    """Savage-Dickey ln Bayes factor of the nested model (parameters fixed at ``point``) against the full model.

    chain_samples: (n_chains, n_draws, len(names)) posterior draws of the full model (marginal in ``names``).
    bounds: uniform prior bounds of ``names``; guard: optional truncation (see uniform_prior_log_density).
    ln B_nested,full = ln p(point | D) - ln p(point). Density from a reflection-corrected Gaussian KDE (main) and a
    logit-space KDE (check); error from a block bootstrap (each chain split into n_batches contiguous batches,
    batches resampled with replacement), which accounts for autocorrelation. Reliability: the number of draws
    within one kernel width (Mahalanobis distance 1 in bandwidth units) of the point is reported; fewer than 50
    flags the estimate as unreliable.
    """
    x = np.asarray(chain_samples, dtype=float)
    if x.ndim == 2:
        x = x[:, :, None]
    n_chains, n_draws, d = x.shape
    flat = x.reshape(-1, d)
    p = np.array([point[k] for k in names], dtype=float)
    b = [tuple(bounds[k]) for k in names]
    log_prior, frac = uniform_prior_log_density({k: point[k] for k in names}, {k: bounds[k] for k in names}, guard)
    log_post, h = _kde_reflect_log_density(flat, p, b)
    log_post_logit = _kde_logit_log_density(flat, p, b)
    by_bw = {f"{f:g}": _kde_reflect_log_density(flat, p, b, f)[0] - log_prior for f in bw_factors}
    # block bootstrap
    rng = np.random.default_rng(seed)
    blen = n_draws // n_batches
    blocks = [x[c, i * blen:(i + 1) * blen] for c in range(n_chains) for i in range(n_batches)]
    boot = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(blocks), len(blocks))
        bs = np.concatenate([blocks[i] for i in pick])
        boot.append(_kde_reflect_log_density(bs, p, b)[0])
    boot = np.asarray(boot)
    cov = np.atleast_2d(np.cov(flat, rowvar=False)) * h * h
    diff = flat - p[None, :]
    maha = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff)
    n_near = int(np.sum(maha <= 1.0))
    ln_b = log_post - log_prior
    return dict(
        names=list(names),
        point={k: float(point[k]) for k in names},
        log_prior_density=float(log_prior),
        guard_allowed_fraction=frac,
        log_posterior_density=float(log_post),
        log_posterior_density_logit_kde=float(log_post_logit),
        ln_B_nested_vs_full=float(ln_b),
        ln_B_nested_vs_full_err=float(np.std(boot)),
        ln_B_nested_vs_full_logit_kde=float(log_post_logit - log_prior),
        ln_B_by_bandwidth_factor=by_bw,
        bandwidth_scott_factor=float(h),
        n_draws=int(flat.shape[0]),
        n_within_one_kernel_width=n_near,
        reliable=bool(n_near >= 50),
        sigma_eq=float(np.sqrt(2.0 * abs(ln_b))),
        preferred=("nested" if ln_b > 0 else "full"),
    )


def early_de_guard_fn(params):
    return np.asarray(params["w0"]) + np.asarray(params["wa"]) < 0.0


def nested_comparisons(theta, labels, priors, cosmo_model, *, early_de_guard, n_chains):
    """Savage-Dickey for the nested points available in this model (LCDM in wCDM / w0waCDM; k = 1 if k is free)."""
    from qvc.hubble.hubble_eiv_lf import EIV_LOG_ERR_SCALE_PARAM

    theta = np.asarray(theta)
    x = theta.reshape(n_chains, -1, theta.shape[-1])
    out = OrderedDict()
    idx = {lab: i for i, lab in enumerate(labels)}
    if cosmo_model == "FlatwCDM":
        out["LCDM_vs_wCDM"] = savage_dickey(x[:, :, [idx["w0"]]], ["w0"], {"w0": -1.0}, priors)
        out["LCDM_vs_wCDM"]["note"] = "the early-DE guard acts on Flatw0waCDM only; no truncation in wCDM"
    if cosmo_model == "Flatw0waCDM":
        guard = early_de_guard_fn if early_de_guard else None
        out["LCDM_vs_w0waCDM"] = savage_dickey(
            x[:, :, [idx["w0"], idx["wa"]]], ["w0", "wa"], {"w0": -1.0, "wa": 0.0}, priors, guard=guard
        )
    if EIV_LOG_ERR_SCALE_PARAM in idx and priors[EIV_LOG_ERR_SCALE_PARAM][0] < priors[EIV_LOG_ERR_SCALE_PARAM][1]:
        out["k1_vs_free_k"] = savage_dickey(
            x[:, :, [idx[EIV_LOG_ERR_SCALE_PARAM]]], [EIV_LOG_ERR_SCALE_PARAM], {EIV_LOG_ERR_SCALE_PARAM: 0.0}, priors
        )
    for name, r in out.items():
        _log(f"Savage-Dickey {name}: ln B(nested vs full) = {r['ln_B_nested_vs_full']:+.3f} +- "
             f"{r['ln_B_nested_vs_full_err']:.3f} (logit KDE {r['ln_B_nested_vs_full_logit_kde']:+.3f}; bandwidth x0.5/1/2: "
             + ", ".join(f"{v:+.3f}" for v in r["ln_B_by_bandwidth_factor"].values())
             + f"); sigma_eq {r['sigma_eq']:.2f}, preferred: {r['preferred']} model; draws within one kernel width "
             f"{r['n_within_one_kernel_width']} ({'reliable' if r['reliable'] else 'UNRELIABLE'})")
    return out


# ---------------------------------------------------------------------------
# dynesty-compatible adapter used by hubble_fit
# ---------------------------------------------------------------------------
class NutsDynestyAdapter:
    """Stands in for dynesty.DynamicNestedSampler in hubble_fit (QVC_HUBBLE_SAMPLER=nuts)."""

    sampler_name = "nuts"

    def __init__(self, loglikelihood, prior_transform, ndim, *, logl_kwargs=None, ptform_kwargs=None, rstate=None,
                 blob=False, **_ignored):
        from qvc.hubble.hubble_eiv_lf import eiv_is_active

        if blob:
            raise ValueError("QVC_HUBBLE_SAMPLER=nuts needs QVC_HUBBLE_BLOBS=recompute (the NUTS path stores no blobs).")
        kw = dict(logl_kwargs or {})
        if not eiv_is_active(kw.get("eiv_mode", "none")):
            raise NotImplementedError("QVC_HUBBLE_SAMPLER=nuts supports only --eiv-mode latent-lf.")
        if not kw.get("only_agn", False):
            raise NotImplementedError("QVC_HUBBLE_SAMPLER=nuts supports only AGN-only fits (--only_agn).")
        if kw.get("agn_calibrators_data") is not None:
            raise NotImplementedError("QVC_HUBBLE_SAMPLER=nuts does not support --agn_calibrators.")
        self.loglikelihood = loglikelihood
        self.logl_kwargs = kw
        self.priors = OrderedDict(ptform_kwargs["priors"])
        self.labels = list(ptform_kwargs["model_labels"])
        if len(self.labels) != int(ndim):
            raise ValueError("ndim does not match the model labels.")
        self.rstate = rstate
        self.results = None
        self.checkpoint_extra = {}
        self.evidence_override = (float("nan"), float("nan"))

    def run_nested(self, **_ignored):
        from qvc.hubble import hubble_eiv_lf as E
        from qvc.hubble.hubble_eiv_jax import eiv_static_inputs

        kw = self.logl_kwargs
        settings = nuts_settings_from_env()
        if settings["seed"] is None:
            settings["seed"] = int(self.rstate.integers(0, 2**31 - 1)) if self.rstate is not None else 0
        priors = OrderedDict((k, self.priors[k]) for k in self.labels)
        static = eiv_static_inputs(kw["agn_data"], kw["agn_pivot_context"].values)
        out = run_nuts(static, kw["cosmo_model"], priors, self.labels, early_de_guard=bool(kw.get("early_de_guard")),
                       only_agn=True, settings=settings, seed=settings["seed"],
                       tau_z_fixed=E.EIV_TAU_Z_FIXED, err_scale_fixed=E.EIV_ERR_SCALE_FIXED)
        chains = out["chains"]
        summary = out["summary"]
        theta = np.concatenate([c["theta"] for c in chains])
        logl = np.concatenate([c["logl"] for c in chains])
        if not np.all(np.isfinite(logl)):
            raise RuntimeError("NUTS: non-finite log-likelihood at a posterior draw.")
        # numpy likelihood at a few draws (full check at every point: QVC_HUBBLE_BLOBS=recompute)
        rng = np.random.default_rng(settings["seed"] + 1)
        check_idx = [int(np.argmax(logl))] + list(rng.choice(len(logl), size=min(4, len(logl)), replace=False))
        diffs = []
        for i in check_idx:
            ll_np = self.loglikelihood(theta[i], **kw)
            ll_np = float(ll_np[0] if isinstance(ll_np, tuple) else ll_np)
            diffs.append(ll_np - float(logl[i]))
        _log(f"numpy minus JAX log-likelihood at {len(diffs)} draws: {['%.3e' % d for d in diffs]}")
        if np.max(np.abs(diffs)) > 1e-2:
            raise RuntimeError(f"NUTS: the JAX and numpy log-likelihoods differ by {np.max(np.abs(diffs)):.3g}.")
        sd = nested_comparisons(theta, self.labels, priors, kw["cosmo_model"],
                                early_de_guard=bool(kw.get("early_de_guard")), n_chains=len(chains))
        summary["savage_dickey"] = sd
        summary["numpy_minus_jax_logl_checks"] = diffs
        # equal-weight "results": highest-likelihood draw first (hubble_fit takes argmax(weights) = row 0 as its
        # highest-weight row; uniform priors, so this is the highest-posterior draw)
        order = np.argsort(-logl, kind="stable")
        first = order[0]
        perm = np.concatenate([[first], np.delete(np.arange(len(logl)), first)])
        n = len(logl)
        self.results = SimpleNamespace(
            samples=theta[perm],
            logl=logl[perm],
            logwt=np.full(n, -np.log(n)),
            logz=np.array([0.0]),  # placeholder so that hubble_fit's weights are 1/n; logZ itself is NaN
            logzerr=np.array([np.nan]),
            blob=None,
        )
        _log("no evidence from NUTS: logZ is stored as NaN; nested models via Savage-Dickey above")
        self.summary = summary
        self.checkpoint_extra = dict(
            sampler="nuts",
            nuts_summary_json=json.dumps(summary, default=_json_default),
            nuts_chain_samples=np.stack([c["theta"] for c in chains]),
            nuts_chain_logl=np.stack([c["logl"] for c in chains]),
            nuts_chain_diverging=np.stack([c["diverging"] for c in chains]),
            nuts_chain_num_steps=np.stack([c["num_steps"] for c in chains]),
            nuts_labels=np.asarray(self.labels, dtype=str),
        )
        out_dir = os.environ.get("QVC_NUTS_OUTPUT_DIR", "").strip()
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            tag = kw["cosmo_model"]
            with open(os.path.join(out_dir, f"nuts_summary_{tag}.json"), "w") as f:
                json.dump(summary, f, indent=1, default=_json_default)
            np.savez(os.path.join(out_dir, f"nuts_chains_{tag}.npz"), labels=np.asarray(self.labels),
                     **{k: v for k, v in self.checkpoint_extra.items() if isinstance(v, np.ndarray)})
            _log(f"summary and chains written to {out_dir}")
        return self.results


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
