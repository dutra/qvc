"""Targets for the GPU evidence samplers, all on the unit cube with a uniform prior (ln Z on the cube = ln Z on the box).
toy_lcdm / toy_w0wa: correlated Gaussian likelihood with the Laplace covariance of the real fit mapped to the cube
(log_f replaced by an independent std 0.1; every std capped at 0.1 keeping the correlations), centred at 0.5,
offset C = 4920: ln Z = C + ln P(box) = C to < 1e-6.
lcdm / w0wa: the real AGN-only likelihood (tau_z = 0, H0 = 73.6) in a chosen precision.
"""
import json
import os

import numpy as np

import jax
import jax.numpy as jnp

from qvc.hubble import hubble_eiv_jax_gpu as G

B = os.path.expanduser("~/claude_qvc_lcforced/evidence/Wrelax22k_gpu_dec07")
WORK = os.environ.get("GPU_WORK", B + "/work")
TOY_C = 4920.0


def _inside(u):
    return jnp.all((u >= 0.0) & (u <= 1.0))


def build(name, precision="f64", agn_relation="straight"):
    tag = name.split("_")[-1]
    meta = json.load(open(f"{WORK}/meta_{tag}.json"))
    if name.startswith("toy") and agn_relation != "straight":
        raise ValueError("Toy covariance is defined only for the straight model")
    meta = G.relation_meta(meta, agn_relation)
    labels = meta["labels"]
    if list(meta["bounds"]) != labels:
        raise ValueError("Prior bounds must follow parameter order")
    prior = G.BoxPrior({k: tuple(v) for k, v in meta["bounds"].items()})
    d = len(labels)
    if name.startswith("toy"):
        mp = json.load(open(f"{WORK}/map_{tag}.json"))
        cov = np.array(mp["cov"]) / np.outer(prior.width, prior.width)
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        i = labels.index("log_f")
        corr[i, :] = 0.0; corr[:, i] = 0.0; corr[i, i] = 1.0
        sd = np.minimum(sd, 0.1); sd[i] = 0.1
        cov = corr * np.outer(sd, sd)
        prec = np.linalg.inv(cov)
        logdet = np.linalg.slogdet(2 * np.pi * cov)[1]
        P = jnp.asarray(prec)
        const = TOY_C - 0.5 * logdet

        def ll(u):
            r = u - 0.5
            return const - 0.5 * r @ P @ r
        return dict(name=name, d=d, labels=labels, prior=prior, loglike=ll, truth=TOY_C,
                    info=dict(unit_sd=sd.tolist()))
    fixed = {"H0": 73.6}
    fix_logf = os.environ.get("GPU_FIX_LOGF", "").strip()
    if fix_logf:  # sigma_M fixed (e.g. -inf: sigma_M^2 = 0 exactly), log_f removed from the sampled parameters
        labels = [l for l in labels if l != "log_f"]
        prior = G.BoxPrior({k: tuple(v) for k, v in meta["bounds"].items() if k != "log_f"})
        d = len(labels)
        fixed["log_f"] = float(fix_logf)
    st = dict(np.load(f"{WORK}/static_{tag}.npz"))
    static = {k: (float(v) if v.ndim == 0 else v) for k, v in st.items()}
    L = G.BatchedLogL(static, meta["model"], labels, fixed, early_de_guard=meta["early_de_guard"],
                      precision=precision)

    def ll(u):
        return L.single(prior.from_unit(jnp.clip(u, 0.0, 1.0)))
    return dict(name=name, d=d, labels=labels, prior=prior, loglike=ll, truth=None, info=dict(precision=precision, fixed=fixed,
                agn_relation=agn_relation, bounds={k: meta["bounds"][k] for k in labels}))


def cube_loglike(tgt):
    """-inf outside the cube (for nested sampling, where the prior box is enforced through the likelihood)."""
    f = tgt["loglike"]
    return lambda u: jnp.where(_inside(u), f(u), -jnp.inf)


def cube_logprior(u):
    return jnp.where(_inside(u), 0.0, -jnp.inf)
