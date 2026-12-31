"""Optional nested slice sampler (BlackJAX ``nss``) for the AGN-only latent-lf Hubble fit; off by default.

Selection: the environment variable ``QVC_HUBBLE_SAMPLER``.  Unset, empty or ``dynesty``: the default dynesty
sampler, unchanged.  ``nss``: ``hubble_fit`` builds :class:`NssDynestyAdapter` where it would build dynesty's
``DynamicNestedSampler``.  The adapter receives the same arguments (log-likelihood keyword arguments, prior bounds,
model labels, seeded random state), runs nested slice sampling (BlackJAX ``blackjax.nss``) on the JAX port of
the latent-lf likelihood (:mod:`qvc.hubble.hubble_eiv_jax`), on a GPU when JAX has one, and returns a
dynesty-like ``results`` object.  Everything downstream in ``hubble_fit`` (equal-weight resampling, per-object
summaries, checkpoint file, figures) runs unchanged:

* ``results.logz[-1]`` and ``results.logzerr[-1]`` hold ln Z and its error (the fields dynesty fills).  ln Z is the
  mean, and the error the standard deviation, of the evidence over simulated prior-volume sequences
  (``blackjax.ns.utils.log_weights``), which contains the statistical error of nested sampling.
* ``results.samples`` are the distinct points of a multinomial resampling of the weighted dead points, with
  ``results.logwt`` = ln Z + ln(multiplicity / number of draws), so that dynesty's equal-weight resampling in
  ``hubble_fit`` reproduces the posterior; the most frequent point is the highest-weight row.
* ``results.blob`` (the per-object values) and ``results.logl`` are computed with the numpy likelihood
  (``hubble_likelihood.log_likelihood``) at those points.  This also compares the numpy and JAX log-likelihoods at
  every posterior point; a difference above ``QVC_NSS_LOGL_CHECK_TOL`` stops the fit.

Scope: AGN-only fits (``--only_agn``) with the latent-lf errors-in-variables likelihood and the flat LambdaCDM,
wCDM or w0waCDM models.  Every other configuration (supernovae included, ``--eiv-mode none``, calibrators, extra
AGN terms, light-curve posterior draws, warm starts) stops with an error.

Prior: the dynesty prior exactly, uniform on the box of ``get_model_params``; parameters with a zero-width box
(e.g. a fixed H0) are held constant.  AGN-only fits have an exact degeneracy: a change of H0 shifts every latent
luminosity by delta = 5 log10(H0 / 70), compensated by M0 -> M0 + delta and tau0 -> tau0 - tau_L delta (the
distance-dependent error terms do not depend on H0).  With ``QVC_NSS_REPARAM_H0=auto`` (default) the sampler
therefore uses M0' = M0 - delta and tau0' = tau0 + tau_L delta (the likelihood at H0 = 70), with the prior density
proportional to w(M0', tau0', tau_L), the H0 length allowed by the H0, M0 and tau0 boxes (the Jacobian of the map
is one).  The initial live points are drawn from the original box and mapped, so the evidence is that of the
dynesty prior; H0 is drawn afterwards from its exact conditional (uniform on the allowed interval) and M0, tau0
follow.  ``QVC_NSS_REPARAM_H0=0`` samples H0, M0 and tau0 directly in the box.

Settings (environment variables, all optional):
  QVC_HUBBLE_PRECISION   float64 (default) | mixed  (see hubble_eiv_jax: float32 objects x nodes arrays)
  QVC_NSS_NLIVE          live points (500)
  QVC_NSS_NDELETE        points deleted and replaced per step (default: half the live points)
  QVC_NSS_INNER_STEPS    slice steps per new point (default: max(5, 2 x number of sampled parameters))
  QVC_NSS_DLOGZ          stop when ln(Z_dead + Z_live) - ln Z_dead < DLOGZ (0.01); Z_live is BlackJAX's mean
                         live-point likelihood times the remaining volume, so this dlogz-style criterion is less
                         conservative than dynesty's (which uses the maximum live likelihood)
  QVC_NSS_MAX_STEPS      stop after this many steps (0: no limit); a run stopped this way, before the dlogz
                         criterion, is an error unless QVC_NSS_ALLOW_MAX_STEPS=1, which keeps the result, prints
                         a warning and sets logZ_is_approximate in the checkpoint
  QVC_NSS_SEED           random seed (default: drawn from the fit's seeded random state)
  QVC_NSS_VOLUME_SAMPLES simulated prior-volume sequences for ln Z and its error (200)
  QVC_NSS_POSTERIOR_DRAWS multinomial posterior draws (4000)
  QVC_NSS_DEVICE         auto (default: first GPU if JAX has one, else CPU) | cpu | gpu
  QVC_NSS_REPARAM_H0     auto (default) | 0 | 1
  QVC_NSS_LOGL_CHECK_TOL largest allowed |numpy - JAX| ln L at the posterior points (0.05)

Dependencies: BlackJAX >= 1.6 (the first release with ``blackjax.nss``), imported only when this sampler runs.
BlackJAX >= 1.4 declares jax >= 0.9, while this project pins jax 0.6.2; see the README for the environment.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

SAMPLER_ENV = "QVC_HUBBLE_SAMPLER"
PRECISION_ENV = "QVC_HUBBLE_PRECISION"
SAMPLERS = ("dynesty", "nss", "nuts")
H0_REF = 70.0
REPARAM_SUFFIX = "_h70"
NSS_COSMO_MODELS = ("FlatLambdaCDM", "FlatwCDM", "Flatw0waCDM")
_UNSUPPORTED_TERMS = (
    "use_alpha_lambda_term",
    "use_eta_sigma_term",
    "use_redshift_mean_term",
    "use_f_agn_psf_2500_sigmoid_term",
    "use_f_agn_psf_2500_flux_fraction_term",
    "use_redshift_log_f_term",
)


# ---------------------------------------------------------------------------
# Selection hook
# ---------------------------------------------------------------------------
def sampler_name_from_env(environ=None):
    environ = os.environ if environ is None else environ
    raw = str(environ.get(SAMPLER_ENV, "")).strip().lower()
    if raw in ("", "dynesty"):
        return "dynesty"
    if raw in SAMPLERS:
        return raw
    raise ValueError(f"{SAMPLER_ENV} must be unset, 'dynesty', 'nss' or 'nuts', got {raw!r}.")


def sampler_class_from_env(default, environ=None):
    """The sampler class hubble_fit builds: ``default`` (dynesty) unless nss or nuts was requested."""
    name = sampler_name_from_env(environ)
    if name == "nuts":
        from qvc.hubble.hubble_nuts import NutsDynestyAdapter
        return NutsDynestyAdapter
    return NssDynestyAdapter if name == "nss" else default


def precision_from_env(environ=None):
    environ = os.environ if environ is None else environ
    raw = str(environ.get(PRECISION_ENV, "")).strip().lower()
    if raw in ("", "float64", "f64", "double"):
        return "float64"
    if raw == "mixed":
        return "mixed"
    raise ValueError(f"{PRECISION_ENV} must be unset, 'float64' or 'mixed', got {raw!r}.")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def _env_int(environ, name, default):
    raw = str(environ.get(name, "")).strip()
    return int(raw) if raw else default


def _env_float(environ, name, default):
    raw = str(environ.get(name, "")).strip()
    return float(raw) if raw else default


def nss_settings_from_env(environ=None):
    """Sampler settings; ``num_delete`` and ``inner_steps`` None mean the defaults resolved by resolve_settings."""
    environ = os.environ if environ is None else environ
    device = str(environ.get("QVC_NSS_DEVICE", "auto")).strip().lower() or "auto"
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"QVC_NSS_DEVICE must be auto, cpu or gpu, got {device!r}.")
    reparam = str(environ.get("QVC_NSS_REPARAM_H0", "auto")).strip().lower() or "auto"
    if reparam not in ("auto", "0", "1"):
        raise ValueError(f"QVC_NSS_REPARAM_H0 must be auto, 0 or 1, got {reparam!r}.")
    return dict(
        precision=precision_from_env(environ),
        nlive=_env_int(environ, "QVC_NSS_NLIVE", 500),
        num_delete=_env_int(environ, "QVC_NSS_NDELETE", None),
        inner_steps=_env_int(environ, "QVC_NSS_INNER_STEPS", None),
        dlogz=_env_float(environ, "QVC_NSS_DLOGZ", 0.01),
        max_steps=_env_int(environ, "QVC_NSS_MAX_STEPS", 0),
        allow_max_steps=bool(_env_int(environ, "QVC_NSS_ALLOW_MAX_STEPS", 0)),
        seed=_env_int(environ, "QVC_NSS_SEED", None),
        volume_samples=_env_int(environ, "QVC_NSS_VOLUME_SAMPLES", 200),
        posterior_draws=_env_int(environ, "QVC_NSS_POSTERIOR_DRAWS", 4000),
        device=device,
        reparam_h0=reparam,
        logl_check_tol=_env_float(environ, "QVC_NSS_LOGL_CHECK_TOL", 0.05),
    )


def resolve_settings(settings, ndim_sampled):
    s = dict(settings)
    if s["num_delete"] is None:
        s["num_delete"] = max(1, int(s["nlive"]) // 2)
    if s["inner_steps"] is None:
        s["inner_steps"] = max(5, 2 * int(ndim_sampled))
    if not (int(s["nlive"]) >= 2 and 1 <= int(s["num_delete"]) < int(s["nlive"])):
        raise ValueError(f"nested slice sampling needs nlive >= 2 and 1 <= num_delete < nlive, got {s}.")
    if int(s["inner_steps"]) < 1 or not float(s["dlogz"]) > 0.0:
        raise ValueError(f"nested slice sampling needs inner_steps >= 1 and dlogz > 0, got {s}.")
    if int(s["volume_samples"]) < 2 or int(s["posterior_draws"]) < 1:
        raise ValueError(f"volume_samples must be >= 2 and posterior_draws >= 1, got {s}.")
    return s


# ---------------------------------------------------------------------------
# Prior: the dynesty box, optionally with the AGN-only H0 reparametrization
# ---------------------------------------------------------------------------
def h0_delta_bounds(h0_bounds, h0_ref=H0_REF):
    lo, hi = (float(v) for v in h0_bounds)
    return 5.0 * math.log10(lo / h0_ref), 5.0 * math.log10(hi / h0_ref)


def reparam_boxes(priors):
    """Bounding boxes of M0' = M0 - delta and tau0' = tau0 + tau_L delta."""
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
    return xp.maximum(lo, t_lo), xp.minimum(hi, t_hi)


def log_h0_width(m0p, tau0p, tau_l, priors, xp=np, h0_ref=H0_REF):
    """ln of the H0 length allowed at (M0', tau0', tau_L); -inf where empty."""
    lo, hi = h0_delta_interval(m0p, tau0p, tau_l, priors, xp=xp)
    w = h0_ref * (10.0 ** (hi / 5.0) - 10.0 ** (xp.minimum(lo, hi) / 5.0))
    return xp.where(hi > lo, xp.log(xp.where(hi > lo, w, 1.0)), -xp.inf)


class SampledSpace:
    """Map between the sampler's unit cube and the model parameters (``labels`` order, dynesty prior box)."""

    def __init__(self, priors, labels, *, reparam_h0=False):
        self.labels = list(labels)
        self.priors = OrderedDict((k, (float(priors[k][0]), float(priors[k][1]))) for k in self.labels)
        for k, (lo, hi) in self.priors.items():
            if not (np.isfinite(lo) and np.isfinite(hi) and hi >= lo):
                raise ValueError(f"Prior box of {k!r} must be finite with hi >= lo, got {(lo, hi)}.")
        self.reparam_h0 = bool(reparam_h0)
        if self.reparam_h0:
            for k in ("H0", "M0_agn", "eiv_tau0", "eiv_tau_lum"):
                if k not in self.priors or not self.priors[k][1] > self.priors[k][0]:
                    raise ValueError(f"The H0 reparametrization needs a free {k!r}.")
        self.fixed = OrderedDict((k, lo) for k, (lo, hi) in self.priors.items() if lo == hi)
        names, boxes = [], []
        if self.reparam_h0:
            m_box, t_box = reparam_boxes(self.priors)
        for k, (lo, hi) in self.priors.items():
            if k in self.fixed or (self.reparam_h0 and k == "H0"):
                continue
            if self.reparam_h0 and k == "M0_agn":
                names.append(k + REPARAM_SUFFIX)
                boxes.append(m_box)
            elif self.reparam_h0 and k == "eiv_tau0":
                names.append(k + REPARAM_SUFFIX)
                boxes.append(t_box)
            else:
                names.append(k)
                boxes.append((lo, hi))
        if not names:
            raise ValueError("No free parameter to sample.")
        self.names = names
        self.ndim = len(names)
        self.lo = np.array([b[0] for b in boxes], dtype=float)
        self.width = np.array([b[1] - b[0] for b in boxes], dtype=float)

    # -- JAX side ------------------------------------------------------------
    def params(self, u):
        """Likelihood parameters (dict of JAX scalars) at the unit-cube point u (H0 = 70 if reparametrized)."""
        import jax.numpy as jnp

        x = jnp.asarray(self.lo) + u * jnp.asarray(self.width)
        p = {}
        for i, nm in enumerate(self.names):
            p[nm[: -len(REPARAM_SUFFIX)] if nm.endswith(REPARAM_SUFFIX) else nm] = x[i]
        for k, v in self.fixed.items():
            p[k] = v
        if self.reparam_h0:
            p["H0"] = H0_REF
        return p

    def log_prior(self, u):
        """ln prior density on the unit cube, up to a constant: 0 (or ln w under the reparametrization) inside."""
        import jax.numpy as jnp

        inside = jnp.all((u >= 0.0) & (u <= 1.0))
        if not self.reparam_h0:
            return jnp.where(inside, 0.0, -jnp.inf)
        p = self.params(jnp.clip(u, 0.0, 1.0))
        lw = log_h0_width(p["M0_agn"], p["eiv_tau0"], p["eiv_tau_lum"], self.priors, xp=jnp)
        return jnp.where(inside, lw, -jnp.inf)

    def cube_loglike(self, loglike_params):
        """u -> ln L(params(u)), -inf outside the unit cube."""
        import jax.numpy as jnp

        def f(u):
            inside = jnp.all((u >= 0.0) & (u <= 1.0))
            val = loglike_params(self.params(jnp.clip(u, 0.0, 1.0)))
            return jnp.where(inside, val, -jnp.inf)

        return f

    # -- numpy side ----------------------------------------------------------
    def draw_prior_unit(self, rng, n):
        """n unit-cube points distributed as the dynesty prior (drawn in the original box and mapped)."""
        theta = np.empty((n, len(self.labels)))
        for j, k in enumerate(self.labels):
            lo, hi = self.priors[k]
            theta[:, j] = lo + (hi - lo) * rng.random(n)
        return self.unit_from_original(theta)

    def unit_from_original(self, theta):
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        col = {k: theta[:, j] for j, k in enumerate(self.labels)}
        if self.reparam_h0:
            delta = 5.0 * np.log10(col["H0"] / H0_REF)
            col = dict(col)
            col["M0_agn" + REPARAM_SUFFIX] = col["M0_agn"] - delta
            col["eiv_tau0" + REPARAM_SUFFIX] = col["eiv_tau0"] + col["eiv_tau_lum"] * delta
        x = np.column_stack([col[nm] for nm in self.names])
        return (x - self.lo[None, :]) / self.width[None, :]

    def original_from_unit(self, u, rng):
        """(n, len(labels)) parameters; under the reparametrization H0 is drawn from its conditional."""
        u = np.atleast_2d(np.asarray(u, dtype=float))
        x = self.lo[None, :] + u * self.width[None, :]
        col = {nm: x[:, i] for i, nm in enumerate(self.names)}
        out = np.empty((u.shape[0], len(self.labels)))
        if self.reparam_h0:
            m0p = col["M0_agn" + REPARAM_SUFFIX]
            tau0p = col["eiv_tau0" + REPARAM_SUFFIX]
            tau_l = col["eiv_tau_lum"]
            lo, hi = h0_delta_interval(m0p, tau0p, tau_l, self.priors, xp=np)
            if np.any(~(hi > lo)):
                raise RuntimeError("H0 reparametrization: a sampled point has an empty H0 interval.")
            h_lo = H0_REF * 10.0 ** (lo / 5.0)
            h_hi = H0_REF * 10.0 ** (hi / 5.0)
            h0 = h_lo + (h_hi - h_lo) * rng.random(u.shape[0])
            delta = 5.0 * np.log10(h0 / H0_REF)
            col = dict(col, H0=h0, M0_agn=m0p + delta, eiv_tau0=tau0p - tau_l * delta)
        for j, k in enumerate(self.labels):
            out[:, j] = self.fixed[k] if k in self.fixed else col[k]
        return out


# ---------------------------------------------------------------------------
# Nested slice sampling on the unit cube
# ---------------------------------------------------------------------------
def _log(msg):
    print(f"[nss] {msg}", flush=True)


def import_blackjax():
    try:
        import blackjax
        from blackjax.ns import utils as ns_utils
    except ImportError as exc:
        raise ImportError(
            f"{SAMPLER_ENV}=nss needs BlackJAX >= 1.6 (blackjax.nss), which is not installed. It is an optional "
            "dependency; see the README section on the nested slice sampler for the environment."
        ) from exc
    if not hasattr(blackjax, "nss"):
        raise ImportError(
            f"{SAMPLER_ENV}=nss needs BlackJAX >= 1.6 (blackjax.nss); the installed BlackJAX "
            f"{getattr(blackjax, '__version__', '?')} has no nested slice sampler."
        )
    return blackjax, ns_utils


def run_nested_slice(loglike_u, logprior_u, init_u, *, num_delete, inner_steps, dlogz, seed, max_steps=0,
                     volume_samples=200, log_every=20):
    """Run blackjax.nss from the live points ``init_u`` (n_live, d) until ln(Z + Z_live) - ln Z < dlogz.

    Returns a dict with every dead point and the final live points (unit-cube positions, ln L), the mean log
    weight of each point, ln Z and its error from ``volume_samples`` simulated volume sequences, and counters.
    """
    import jax
    import jax.numpy as jnp

    blackjax, nsu = import_blackjax()
    from blackjax.ns.base import NSInfo
    algo = blackjax.nss(logprior_fn=logprior_u, loglikelihood_fn=loglike_u, num_inner_steps=int(inner_steps),
                        num_delete=int(num_delete))
    init_u = jnp.asarray(np.asarray(init_u, dtype=float))
    key = jax.random.PRNGKey(int(seed))
    key, k_init = jax.random.split(key)
    t0 = time.time()
    state = jax.jit(algo.init)(init_u, k_init)
    step = jax.jit(algo.step)
    stop = float(np.log(np.expm1(float(dlogz))))
    dead = []
    n_evals = int(init_u.shape[0])
    n_steps = 0
    status = "converged"
    t_first = None
    while True:
        key, k_step = jax.random.split(key)
        state, info = step(k_step, state)
        if t_first is None:
            jax.block_until_ready(state)
            t_first = time.time() - t0
        ui = info.update_info
        n_evals += int(np.sum(2 + np.asarray(ui.num_expansions) + np.asarray(ui.num_shrink)))
        dead.append(NSInfo(info.particles, None))
        n_steps += 1
        lz = float(state.integrator.logZ)
        lz_live = float(state.integrator.logZ_live)
        if log_every and n_steps % int(log_every) == 0:
            _log(f"step {n_steps}: {n_steps * int(num_delete)} dead, ln Z {lz:.3f}, ln Z_live {lz_live:.3f}, "
                 f"max ln L {float(jnp.max(state.particles.loglikelihood)):.3f}, ~{n_evals} likelihood evaluations, "
                 f"{time.time() - t0:.0f} s")
        if np.isfinite(lz) and lz_live - lz < stop:
            break
        if max_steps and n_steps >= int(max_steps):
            status = "stopped_at_max_steps"
            break
    wall = time.time() - t0
    final = nsu.finalise(state, dead, update_info=False)
    log_w = nsu.log_weights(jax.random.PRNGKey(int(seed) + 1), final, shape=int(volume_samples))
    lnz_samples = np.asarray(jax.scipy.special.logsumexp(log_w, axis=0))
    mean_log_w = np.asarray(jnp.mean(log_w, axis=-1))
    integ = state.integrator
    return dict(
        positions=np.asarray(final.particles.position),
        logl=np.asarray(final.particles.loglikelihood),
        logl_birth=np.asarray(final.particles.loglikelihood_birth),
        mean_log_weight=mean_log_w,
        lnz_samples=lnz_samples,
        lnZ=float(np.mean(lnz_samples)),
        lnZ_err=float(np.std(lnz_samples)),
        lnZ_integrator=float(jnp.logaddexp(integ.logZ, integ.logZ_live)),
        n_steps=n_steps,
        n_dead=n_steps * int(num_delete),
        n_likelihood_evaluations=n_evals,
        status=status,
        wall_seconds=wall,
        first_step_seconds=t_first,
    )


def posterior_resample(mean_log_weight, n_draws, rng):
    """Multinomial draws from the normalized weights: (distinct indices, multiplicities), and the Kish ESS."""
    lw = np.asarray(mean_log_weight, dtype=float)
    w = np.exp(lw - np.max(lw))
    w = w / w.sum()
    idx = rng.choice(w.size, size=int(n_draws), p=w)
    uniq, counts = np.unique(idx, return_counts=True)
    return uniq, counts, float(1.0 / np.sum(w * w))


def _select_device(name):
    import jax

    if name in ("auto", "gpu"):
        try:
            gpus = jax.devices("gpu")
        except RuntimeError:
            gpus = []
        if gpus:
            return gpus[0]
        if name == "gpu":
            raise RuntimeError("QVC_NSS_DEVICE=gpu but JAX has no GPU backend (install a CUDA build of jax).")
    return jax.devices("cpu")[0]


# ---------------------------------------------------------------------------
# dynesty-compatible adapter used by hubble_fit
# ---------------------------------------------------------------------------
def check_sigma_clip_second_pass(apply_two_pass, second_pass_mode, environ=None):
    """Refuse the warm-start second sigma-clipping pass with NSS and NUTS (called before pass 1).

    The warm second pass seeds dynesty's live points with the pass-1 posterior, which nested slice sampling does
    not support; the fresh second pass is an ordinary run and works.  Dynesty (variable unset): no effect.
    """
    name = sampler_name_from_env(environ)
    if name == "dynesty" or not apply_two_pass:
        return
    if str(second_pass_mode).strip().lower() == "warm":
        raise NotImplementedError(
            f"{SAMPLER_ENV}={name} does not support the warm-start second sigma-clipping pass (the default). "
            "Use --sigma_clip_second_pass_mode fresh (two full runs) or --disable_sigma_clip_pass "
            "(one pass)."
        )


def check_supported(logl_kwargs, ndim, labels, *, sampler="nss"):
    """Raise for every configuration the nested slice sampler does not reproduce."""
    from qvc.hubble.hubble_eiv_lf import EIV_MODE_LATENT_LF, resolve_eiv_mode

    kw = logl_kwargs
    prefix = f"{SAMPLER_ENV}={sampler}"
    if kw.get("only_sna", False) or not kw.get("only_agn", False):
        raise NotImplementedError(f"{prefix} supports only AGN-only fits (--only_agn); unset it for supernova fits.")
    if kw.get("agn_calibrators_data") is not None:
        raise NotImplementedError(f"{prefix} does not support AGN distance calibrators.")
    mode = resolve_eiv_mode(kw.get("eiv_mode"), only_sna=False)
    if mode != EIV_MODE_LATENT_LF:
        raise NotImplementedError(f"{prefix} supports only --eiv-mode latent-lf, got {mode!r}.")
    if kw.get("cosmo_model") not in NSS_COSMO_MODELS:
        raise NotImplementedError(f"{prefix} supports the cosmology models {NSS_COSMO_MODELS}, got "
                                  f"{kw.get('cosmo_model')!r}.")
    active = [k for k in _UNSUPPORTED_TERMS if kw.get(k, False)]
    if active:
        raise NotImplementedError(f"{prefix} does not support {active}.")
    lc_mode = str(kw.get("light_curve_uncertainty_mode", "covariance")).strip().lower().replace("_", "-")
    if lc_mode != "covariance":
        raise NotImplementedError(f"{prefix} supports only the light-curve covariance uncertainty mode.")
    if kw.get("agn_data") is None or kw.get("agn_pivot_context") is None:
        raise ValueError(f"{prefix} needs agn_data and agn_pivot_context in the log-likelihood arguments.")
    if len(labels) != int(ndim):
        raise ValueError("ndim does not match the model labels.")


class NssDynestyAdapter:
    """Stands in for dynesty.DynamicNestedSampler in hubble_fit (QVC_HUBBLE_SAMPLER=nss)."""

    sampler_name = "nss"

    def __init__(self, loglikelihood, prior_transform, ndim, *, logl_kwargs=None, ptform_kwargs=None, rstate=None,
                 pool=None, **_ignored):
        kw = dict(logl_kwargs or {})
        labels = list((ptform_kwargs or {}).get("model_labels", ()))
        check_supported(kw, ndim, labels)
        self.loglikelihood = loglikelihood
        self.logl_kwargs = kw
        self.labels = labels
        self.priors = OrderedDict((k, tuple(ptform_kwargs["priors"][k])) for k in labels)
        self.rstate = rstate
        self.pool = pool
        self.settings = nss_settings_from_env()
        self.results = None
        self.summary = None
        self.checkpoint_extra = {}

    def run_nested(self, live_points=None, **ignored):
        import jax

        from qvc.hubble import hubble_eiv_lf
        from qvc.hubble.hubble_eiv_jax import EivJaxLikelihood, eiv_static_inputs, selection_from_env

        if live_points is not None:
            raise NotImplementedError(f"{SAMPLER_ENV}=nss does not support warm-start live points.")
        kw = self.logl_kwargs
        s = dict(self.settings)
        if s["seed"] is None:
            s["seed"] = int(self.rstate.integers(0, 2**31 - 1)) if self.rstate is not None else 0
        h0_free = self.priors.get("H0", (0.0, 0.0))[1] > self.priors.get("H0", (0.0, 0.0))[0]
        can_reparam = h0_free and all(
            k in self.priors and self.priors[k][1] > self.priors[k][0] for k in ("M0_agn", "eiv_tau0", "eiv_tau_lum")
        )
        if s["reparam_h0"] == "1" and not can_reparam:
            raise ValueError("QVC_NSS_REPARAM_H0=1 needs a free H0, M0_agn, eiv_tau0 and eiv_tau_lum.")
        reparam = can_reparam if s["reparam_h0"] == "auto" else s["reparam_h0"] == "1"
        space = SampledSpace(self.priors, self.labels, reparam_h0=reparam)
        s = resolve_settings(s, space.ndim)
        if ignored:
            _log(f"dynesty settings not used by nested slice sampling: {sorted(ignored)}")
        device = _select_device(s["device"])
        _log(f"{kw['cosmo_model']}: N = {len(np.asarray(kw['agn_data']['z']))} AGN, {space.ndim} sampled parameters "
             f"{space.names}; fixed {dict(space.fixed)}; H0 reparametrization {reparam}; precision {s['precision']}; "
             f"device {device}; {s['nlive']} live points, {s['num_delete']} deleted per step, {s['inner_steps']} "
             f"slice steps, dlogz {s['dlogz']}, seed {s['seed']}")
        rng = np.random.default_rng(int(s["seed"]))
        with jax.default_device(device):
            static = eiv_static_inputs(kw["agn_data"], kw["agn_pivot_context"].values)
            selection = selection_from_env(kw["agn_data"]["object_id"])  # QVC_EIV_SELECTION_TABLE, off by default
            if selection is not None:
                _log(f"variability-selection term on: table {selection['path']}, numerator "
                     f"{hubble_eiv_lf.EIV_SELECTION_NUMERATOR}, quadrature {hubble_eiv_lf.EIV_SELECTION_QUAD}")
            lik = EivJaxLikelihood(static, kw["cosmo_model"], early_de_guard=bool(kw.get("early_de_guard", False)),
                                   precision=s["precision"], selection=selection, sel_lmode="nodes")
            init_u = space.draw_prior_unit(rng, int(s["nlive"]))
            run = run_nested_slice(space.cube_loglike(lik.loglike), space.log_prior, init_u,
                                   num_delete=s["num_delete"], inner_steps=s["inner_steps"], dlogz=s["dlogz"],
                                   seed=s["seed"], max_steps=s["max_steps"], volume_samples=s["volume_samples"])
        _log(f"{run['status']} after {run['n_steps']} steps ({run['n_dead']} dead points, ~"
             f"{run['n_likelihood_evaluations']} likelihood evaluations) in {run['wall_seconds']:.1f} s; "
             f"ln Z = {run['lnZ']:.3f} +- {run['lnZ_err']:.3f}")
        converged = run["status"] == "converged"
        if not converged and not s["allow_max_steps"]:
            raise RuntimeError(
                f"{SAMPLER_ENV}=nss stopped at QVC_NSS_MAX_STEPS={s['max_steps']} before the dlogz criterion: the "
                "evidence and posterior are incomplete. Raise or unset QVC_NSS_MAX_STEPS, or set "
                "QVC_NSS_ALLOW_MAX_STEPS=1 to keep an approximate result."
            )
        if not converged:
            _log(f"WARNING: stopped at QVC_NSS_MAX_STEPS={s['max_steps']} before the dlogz criterion "
                 "(QVC_NSS_ALLOW_MAX_STEPS=1): ln Z and the posterior are APPROXIMATE; logZ_is_approximate is set.")
        # every point in the original parameters (H0 drawn from its conditional under the reparametrization)
        theta_all = space.original_from_unit(run["positions"], rng)
        uniq, counts, ess = posterior_resample(run["mean_log_weight"], s["posterior_draws"], rng)
        theta = theta_all[uniq]
        jax_logl = run["logl"][uniq]
        logl, blobs = self._numpy_points(theta)
        diff = logl - jax_logl
        max_diff = float(np.max(np.abs(diff)))
        _log(f"posterior: {s['posterior_draws']} draws, {uniq.size} distinct points, Kish ESS {ess:.0f}; numpy minus "
             f"JAX ln L at those points: mean {float(np.mean(diff)):+.2e}, max |.| {max_diff:.2e}")
        if not np.all(np.isfinite(logl)) or max_diff > float(s["logl_check_tol"]):
            raise RuntimeError(f"{SAMPLER_ENV}=nss: the numpy and JAX log-likelihoods differ by up to {max_diff:.3g} "
                               f"at the posterior points (tolerance QVC_NSS_LOGL_CHECK_TOL={s['logl_check_tol']}).")
        order = np.lexsort((-logl, -counts))  # most frequent point first (hubble_fit's highest-weight row)
        lnz = run["lnZ"]
        self.results = SimpleNamespace(
            samples=theta[order],
            logl=logl[order],
            logwt=lnz + np.log(counts[order] / float(np.sum(counts))),
            logz=np.array([lnz]),
            logzerr=np.array([run["lnZ_err"]]),
            blob=None if blobs is None else blobs[order],
        )
        self.summary = dict(
            sampler="blackjax.nss",
            blackjax_version=_blackjax_version(),
            jax_version=jax.__version__,
            device=str(device),
            cosmo_model=kw["cosmo_model"],
            labels=self.labels,
            sampled_names=space.names,
            fixed=dict(space.fixed),
            reparam_h0=reparam,
            settings=s,
            lnZ=lnz,
            lnZ_err=run["lnZ_err"],
            lnZ_integrator=run["lnZ_integrator"],
            status=run["status"],
            n_steps=run["n_steps"],
            n_dead=run["n_dead"],
            n_likelihood_evaluations=run["n_likelihood_evaluations"],
            wall_seconds=run["wall_seconds"],
            first_step_seconds=run["first_step_seconds"],
            kish_ess=ess,
            n_posterior_points=int(uniq.size),
            numpy_minus_jax_logl_mean=float(np.mean(diff)),
            numpy_minus_jax_logl_max_abs=max_diff,
        )
        self.checkpoint_extra = dict(
            sampler="nss",
            nss_converged=bool(converged),
            nss_summary_json=json.dumps(self.summary, default=_json_default),
            nss_labels=np.asarray(self.labels, dtype=str),
            nss_points=theta_all,
            nss_points_logl=run["logl"],
            nss_points_mean_log_weight=run["mean_log_weight"],
            nss_lnz_samples=run["lnz_samples"],
        )
        if not converged:
            self.checkpoint_extra["logZ_is_approximate"] = True  # overrides hubble_fit's flag in the checkpoint
        return self.results

    def _numpy_points(self, theta):
        """ln L and blob of the numpy likelihood at each row of theta (in the dynesty worker pool if given)."""
        from functools import partial

        f = partial(self.loglikelihood, **self.logl_kwargs)
        pool = self.pool
        if pool is not None and hasattr(pool, "map") and len(theta) > 1:
            n_workers = max(1, int(getattr(pool, "_processes", 1) or 1))
            out = pool.map(f, list(theta), chunksize=max(1, int(np.ceil(len(theta) / (4 * n_workers)))))
        else:
            out = [f(t) for t in theta]
        if all(np.ndim(o) == 0 for o in out):  # ln L only (QVC_HUBBLE_BLOBS=recompute): no stored blob
            return np.array([float(o) for o in out]), None
        logl = np.array([float(o[0]) for o in out])
        blobs = np.stack([np.asarray(o[1], dtype=float) for o in out])
        return logl, blobs


def _blackjax_version():
    try:
        import blackjax

        return str(getattr(blackjax, "__version__", "?"))
    except ImportError:  # pragma: no cover
        return "?"


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
