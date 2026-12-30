"""Host-fraction cut in the conditional EIV likelihood.

An AGN is kept when its measured host fraction h is below a limit h_c.
Given the latent variability q and the quantities x the likelihood already
conditions on (measured magnitude, redshift, survey, cadence), the chance of
being kept is

    a(q, x) = P(h < h_c | q, x),

and the likelihood of the light curve D of a kept AGN is

    p(D | x, kept) = int a p(D|q) p(q|x) dq / int a p(targeting|q) p(q|x) dq.

The same a enters both integrals because h comes from the spectrum and SED,
not from the light curve. If a does not depend on q it cancels exactly.
The measured magnitude is part of x, so correlated errors between host
fraction and magnitude are allowed. An AGN whose spectral fit failed has no
measured h. It is missing, not rejected, and must be left out of the training.

Four forms of a are available. They share one linear predictor in (x, q).

gaussian      h ~ N(eta, s^2). It puts probability outside 0 < h < 1.
logistic      P(h < h_c) = expit(eta). No distribution for h, needs only the
              pass or fail label.
logit_normal  logit h ~ N(eta, s^2), with every h below `floor` treated as
              "below the floor" only.
floor_beta    P(h > floor) = expit(eta0), and a beta distribution with mean
              expit(eta) and constant concentration between floor and 1.

The floor matters because fitted host fractions pile up near zero over many
decades, where their exact value reflects the prior of the spectral fit.
"""
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betainc, betaln, log_ndtr, logsumexp
from scipy.optimize import minimize

from qvc.hubble.conditional_eiv import Nodes

FAMILIES = ("gaussian", "logistic", "logit_normal", "floor_beta")
_EXTRA = dict(gaussian=1, logistic=0, logit_normal=1, floor_beta=1)
_LOG_PASS_MIN = -700.0


def _require_float64():
    if not jax.config.jax_enable_x64:
        raise RuntimeError("The host cut needs jax_enable_x64")


def host_status(host, limit):
    """Return (measured, passed). Missing host fractions never count as failures."""
    host = np.asarray(host, float)
    measured = np.isfinite(host)
    if ((host[measured] < 0) | (host[measured] > 1)).any():
        raise ValueError("Host fractions must lie between 0 and 1")
    return measured, measured & (np.where(measured, host, 1.0) < limit)


def _logit(h):
    return jnp.log(h) - jnp.log1p(-h)


def _unpack(theta, family, n_design, n_latent):
    size = n_design + n_latent
    first = theta[:size]
    second = theta[size:2 * size] if family == "floor_beta" else None
    extra = theta[len(theta) - _EXTRA[family]:]
    return first, second, extra


def _eta(coefficients, x, q):
    k = x.shape[1]
    return (x @ coefficients[:k])[:, None] + q @ coefficients[k:]


def _log_pass(theta, family, x, q, limit, floor):
    first, second, extra = _unpack(theta, family, x.shape[1], q.shape[2])
    eta = _eta(first, x, q)
    if family == "logistic":
        return jax.nn.log_sigmoid(eta)
    scale = jnp.exp(extra[0])
    if family == "gaussian":
        return log_ndtr((limit - eta) / scale)
    if family == "logit_normal":
        return log_ndtr((_logit(limit) - eta) / scale)
    above = jax.nn.sigmoid(eta)
    mean = jax.nn.sigmoid(_eta(second, x, q))
    cut = (limit - floor) / (1.0 - floor)
    return jnp.log1p(-above * betainc((1 - mean) * scale, mean * scale, 1.0 - cut))


def _log_density(theta, family, x, q, host, passed, floor):
    """Log probability of what is observed about h, at every latent node."""
    first, second, extra = _unpack(theta, family, x.shape[1], q.shape[2])
    eta = _eta(first, x, q)
    if family == "logistic":
        return jax.nn.log_sigmoid(jnp.where(passed, 1.0, -1.0)[:, None] * eta)
    scale = jnp.exp(extra[0])
    h = host[:, None]
    if family == "gaussian":
        return -0.5 * ((h - eta) / scale) ** 2 - extra[0]
    low = h <= floor
    h = jnp.minimum(h, 1 - 1e-9)
    safe = jnp.where(low, 0.5, h)
    if family == "logit_normal":
        inside = -0.5 * ((_logit(safe) - eta) / scale) ** 2 - extra[0]
        return jnp.where(low, log_ndtr((_logit(floor) - eta) / scale), inside)
    mean = jax.nn.sigmoid(_eta(second, x, q))
    a, b = mean * scale, (1 - mean) * scale
    y = (safe - floor) / (1 - floor)
    beta = (a - 1) * jnp.log(y) + (b - 1) * jnp.log1p(-y) - betaln(a, b)
    return jnp.where(low, jax.nn.log_sigmoid(-eta), jax.nn.log_sigmoid(eta) + beta)


@dataclass(frozen=True)
class HostGate:
    """A fitted pass probability. `latent_effect=False` removes the q dependence."""

    family: str
    theta: np.ndarray
    n_design: int
    n_latent: int
    limit: float
    floor: float
    fit: dict

    def log_pass(self, x, q):
        """x is (n, design), q is (n, nodes, latent). Returns (n, nodes)."""
        _require_float64()
        x, q = np.asarray(x, float), np.asarray(q, float)
        if x.shape[1] != self.n_design or q.shape[0] != len(x) or q.shape[2] != self.n_latent:
            raise ValueError("Design or latent nodes do not match the fitted gate")
        out = _jit_log_pass(self.theta, self.family, x, q, self.limit, self.floor)
        out = np.clip(np.asarray(out), _LOG_PASS_MIN, 0.0)
        if not np.isfinite(out).all():
            raise FloatingPointError("Invalid pass probability")
        return out

    def without_latent(self):
        """The same gate with every q coefficient set to zero. It must cancel."""
        theta, size = np.array(self.theta), self.n_design + self.n_latent
        for block in range(2 if self.family == "floor_beta" else 1):
            theta[block * size + self.n_design:(block + 1) * size] = 0.0
        return replace(self, theta=theta)


_jit_log_pass = jax.jit(_log_pass, static_argnums=1)


def _loss(theta, family, x, q, log_w, host, passed, floor, penalty):
    per_node = _log_density(theta, family, x, q, host, passed, floor)
    size = x.shape[1] + q.shape[2]
    blocks = 2 if family == "floor_beta" else 1
    ridge = sum((theta[b * size + 1:(b + 1) * size] ** 2).sum() for b in range(blocks))
    # Gaussian coefficients are in units of h, so measure them against its scatter.
    if family == "gaussian":
        ridge = ridge / jnp.exp(2 * theta[-1])
    return -logsumexp(log_w + per_node, axis=1).sum() + 0.5 * penalty * ridge


_value_grad = jax.jit(jax.value_and_grad(_loss), static_argnums=1)


def fit_gate(family, x, q, host, *, weights=None, limit=0.2, floor=0.01,
             penalty=1.0, starts=4, seed=0):
    """Fit P(h < limit | q, x) to every AGN with a measured h, kept and rejected.

    x: (n, design) with a leading column of ones. q: (n, draws, latent), draws
    from each AGN's latent posterior under the uncut population. The latent
    uncertainty is averaged inside the logarithm.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family}")
    _require_float64()
    x, q, host = (np.asarray(v, float) for v in (x, q, host))
    measured, passed = host_status(host, limit)
    if not measured.all():
        raise ValueError("Remove AGNs without a measured host fraction before training")
    if not 0 < passed.sum() < len(host):
        raise ValueError("Training needs AGNs on both sides of the cut")
    if q.shape[0] != len(x) or not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("Invalid design or latent draws")
    if not (x[:, 0] == 1).all():
        raise ValueError("The first design column must be one")
    if not 0 < floor < limit < 1:
        raise ValueError("Expected 0 < floor < limit < 1")
    if weights is None:
        weights = np.full(q.shape[:2], 1.0 / q.shape[1])
    if weights.shape != q.shape[:2] or (weights < 0).any() or not np.allclose(weights.sum(1), 1):
        raise ValueError("Latent weights must be normalized per AGN")
    with np.errstate(divide="ignore"):
        log_w = np.log(weights)
    size = x.shape[1] + q.shape[2]
    base = np.zeros(size * (2 if family == "floor_beta" else 1) + _EXTRA[family])
    p = passed.mean()
    if family == "gaussian":
        base[0], base[-1] = host.mean(), np.log(host.std())
    elif family == "logistic":
        base[0] = np.log(p / (1 - p))
    elif family == "logit_normal":
        base[0], base[-1] = -5.0, np.log(2.0)
    else:
        base[size], base[-1] = -2.0, np.log(5.0)

    def objective(t):
        value, grad = _value_grad(t, family, x, q, log_w, host, passed, floor, penalty)
        return float(value), np.asarray(grad)

    rng, records = np.random.default_rng(seed), []
    for k in range(starts):
        jitter = rng.normal(0, 0.02 if family == "gaussian" else 0.1, len(base)) * (k > 0)
        r = minimize(objective, base + jitter, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=2000, maxfun=4000, maxcor=30, ftol=1e-14, gtol=1e-6))
        records.append(dict(start=(base + jitter).tolist(), theta=r.x.tolist(),
                            loss=float(r.fun), grad=float(np.abs(r.jac).max())))
    best = int(np.argmin([r["loss"] for r in records]))
    agree = sum(r["loss"] - records[best]["loss"] < 1e-3 for r in records)
    if agree < min(2, starts):
        raise RuntimeError(f"Gate optimizations disagree: {[r['loss'] for r in records]}")
    info = dict(starts=records, best=best, agree=agree, n=len(host), passed=int(passed.sum()),
                penalty=penalty)
    return HostGate(family, np.array(records[best]["theta"]), x.shape[1], q.shape[2],
                    float(limit), float(floor), info)


def condition_nodes(nodes, log_pass):
    """Multiply an integration table by the pass probability at its nodes."""
    log_pass = np.asarray(log_pass, float)
    if log_pass.shape != nodes.log_weight.shape or (log_pass > 0).any():
        raise ValueError("Expected one log probability per node")
    return Nodes(nodes.x, nodes.log_weight + log_pass)


def condition_packed(light_curve, targeting, log_pass_lc, log_pass_targeting):
    """The same for packed linear weights, (AGN, nodes) each.

    The two tables may use different nodes. One shared scale per AGN keeps
    the ratio of the two integrals. Never rescale them separately.
    """
    logs = []
    for w, lp in ((light_curve, log_pass_lc), (targeting, log_pass_targeting)):
        w, lp = np.asarray(w, float), np.asarray(lp, float)
        if w.ndim != 2 or w.shape != lp.shape or (w < 0).any() or not (lp <= 0).all():
            raise ValueError("Expected nonnegative weights and one log probability per node")
        logs.append((w, np.where(w > 0, lp, -np.inf)))
    if len(logs[0][0]) != len(logs[1][0]):
        raise ValueError("Both tables must cover the same AGNs")
    shift = np.maximum(logs[0][1].max(1), logs[1][1].max(1))[:, None]
    out = [w * np.exp(lp - shift) for w, lp in logs]
    if not all((v.max(1) > 0).all() for v in out):
        raise FloatingPointError("The cut leaves no integration support")
    return out
