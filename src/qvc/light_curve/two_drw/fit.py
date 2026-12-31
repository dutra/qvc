"""Independent object fit and compressed likelihood handoff to population inference."""

from pathlib import Path
import tempfile
import warnings

import numpy as np
from scipy.special import expit, logsumexp, ndtri, softmax
from scipy.stats import qmc

from .likelihood import Likelihood
from .priors import (
    DEFAULT_MODEL, LN10, MODELS, continuum, prior,
    stored_prior_digest, require_current_prior,
)
from . import sampler
from .reference import (
    DIRECT_REFERENCE, FIXED_DIRECT_REFERENCE, HISTORICAL_DIRECT_REFERENCE,
    TAU_POPULATION_DAYS, TAU_POPULATION_DEX, reference_log_prior,
)


def diagnostics(log_mass, ancestors=None):
    """Two independent scrambles. Resampled copies count as one original parent."""
    if (
        log_mass.ndim != 2
        or log_mass.shape[0] != 2
        or not np.all(np.isfinite(logsumexp(log_mass, axis=1)))
    ):
        raise ValueError("expected mass in each of two independent streams")
    prob = softmax(log_mass, axis=1)
    if ancestors is not None:
        ancestors = np.asarray(ancestors)
        if (
            not np.issubdtype(ancestors.dtype, np.integer)
            or ancestors.shape != prob.shape
            or np.min(ancestors) < 0
            or np.max(ancestors) >= prob.shape[1]
        ):
            raise ValueError("invalid SMC ancestry")
        prob = np.stack(
            [
                np.bincount(a, weights=w, minlength=len(w))
                for a, w in zip(ancestors, prob)
            ]
        )
    return np.array(
        [
            np.ptp(logsumexp(log_mass, axis=1)),
            1.0 / np.max(np.sum(prob * prob, axis=1)),
            prob.max(),
        ]
    )


def reliable(stats):
    gap, ess, peak = stats
    return bool(
        np.isfinite(stats).all()
        and 0.0 <= gap < 0.10
        and ess >= 150.0
        and 0.0 < peak < 0.045
    )


def likelihood_table(prior, X, W):
    """Remove the full three-coordinate interim density *once* per draw."""
    if W.shape != X.shape[:-1] or W.ndim != 2:
        raise ValueError("unexpected integration shape")
    log_mass = W - prior.log_interim(X) - np.log(W.size)
    return np.concatenate([prior.coordinates(X), log_mass[..., None]], axis=-1)


def targeting_table(model, seed, index, power):
    """Independent design integral, with the same responses, bounds and nuisance law."""
    if not len(model.targets):
        # Empty table requests the population integral over its finite support.
        return np.empty((2, 0, 4))
    prior = model.prior
    tables = []
    for stream in (0, 1):
        k = int(np.random.default_rng([78754, index, seed, stream]).integers(2**32))
        u = qmc.Sobol(len(prior.center), scramble=True, seed=k).random_base2(power)
        x = prior.physical(
            prior.center + ndtri(np.clip(u, 1e-14, 1.0 - 1e-14)) @ prior.root.T
        )
        tables.append((x, model.log_target(x)))
    return likelihood_table(prior, *map(np.stack, zip(*tables)))


def direct_weights(prior, X, W, J):
    """The stand-alone prior is distinct from the interim law used to do SMC."""
    if prior.fixed:
        return W
    q = prior.coordinates(X)
    # Restore the original colour prior, replace only the first two marginals.
    return (
        W
        - prior.log_interim(X)
        - 0.5 * q[..., 2] ** 2
        + reference_log_prior(X[..., 1] / LN10, J, pivot_days=1.0)
    )


def summarize(model, X, W, roots):
    p = model.prior
    J = np.zeros_like(W) if p.fixed else model.log_jeffreys(X)
    lw = direct_weights(p, X, W, J)
    prob = softmax(lw.ravel())
    values = continuum(X, p.name)
    if p.fixed:
        values["lag_days"] = np.full_like(W, 68.0)
    else:
        values.update(
            lag_days=np.exp(X[..., 3:9]),
            responsivity=np.exp(X[..., 9:15]),
            slow_fraction=expit(X[..., 15]),
            timescale_ratio=1 + np.exp(X[..., 16]),
            disk_days=np.exp(X[..., 24]),
            color_contrast=X[..., 25],
        )
    cols = X.reshape(W.size, -1)
    mean = prob @ cols
    cov = ((cols - mean).T * prob) @ (cols - mean)
    return dict(
        **_direct_reference_metadata(p.fixed, complete=True),
        post_mean=mean,
        post_cov=cov,
        lc_nodes=likelihood_table(p, X, W),
        ancestor=roots,
        log_jeffreys=J,
        log_direct=lw - logsumexp(lw),
        direct_stats=diagnostics(lw, roots),
        interim_stats=diagnostics(W, roots),
        **values,
    )


def fit(
    design, *, model=DEFAULT_MODEL, seed=610726, index=None, power=10, max_power=13
):
    """Fit one calibrated Design. Four MAP starts and two fresh SMC paths per budget."""
    if model not in MODELS:
        raise ValueError(f"unknown two-DRW model {model}")
    if not (6 <= power <= max_power <= 18):
        raise ValueError("expected 6 <= power <= max_power <= 18")
    if index is None:
        index = int(design.object_id)
    data = design.clean()
    gp = Likelihood(data, model)
    p = gp.prior
    z, C, info = sampler.search(gp)
    if (
        not np.isfinite(info["loss"]).all()
        or not np.isfinite(info["grad"][info["winner"]])
        or info["grad"][info["winner"]] > 0.001
        or min(info["loss"]) >= 1.0e69
    ):
        raise ArithmeticError(
            f"{data.object_id} has no reliable MAP guide: {info['loss']}"
        )
    # Match the survey refinement sequence, including the first fourfold increase.
    for pw in sorted({power, max_power, *range(power + 2, max_power)}):
        X, W, anc = sampler.draw(gp, z, C, index, seed, pw)
        result = summarize(gp, X, W, anc)
        if reliable(result["direct_stats"]) and reliable(result["interim_stats"]):
            break
    ok = all(reliable(result[k]) for k in ("interim_stats", "direct_stats"))
    if not ok:
        warnings.warn(
            f"{data.object_id} has unresolved light-curve integration diagnostics",
            RuntimeWarning,
        )
    return dict(
        schema="qvc.two-drw.v1",
        object_id=data.object_id,
        redshift=data.redshift,
        design_digest=data.fingerprint(),
        prior_digest=p.fingerprint(),
        **gp.visit_record(z),
        reference_angstrom=2500.0,
        time_unit="rest day",
        sigma_unit="fractional flux",
        model=model,
        seed=seed,
        index=index,
        power=pw,
        nobs=len(data.time),
        removed=data.removed,
        n_target=len(gp.targets),
        target_nodes=targeting_table(gp, seed, index, pw),
        population_pivot=p.pivot,
        population_units=p.units,
        integration_ok=ok,
        **info,
        **result,
    )


def _direct_reference_metadata(fixed, *, complete):
    result = dict(
        direct_reference=FIXED_DIRECT_REFERENCE if fixed else DIRECT_REFERENCE,
        direct_summary_complete=complete,
    )
    if not fixed:
        result.update(
            direct_tau_days=TAU_POPULATION_DAYS,
            direct_tau_dex=TAU_POPULATION_DEX,
        )
    return result


def _load_direct_reference(result, fixed):
    """Reweight recoverable archived quantities without relabeling old moments.

    Compressed likelihoods contain the three population coordinates rather
    than all physical nuisance coordinates. Keep old full moments explicitly
    archival when the full draws are unavailable.
    """
    if fixed:
        result.setdefault("direct_reference", FIXED_DIRECT_REFERENCE)
        return
    stamp = str(result.get("direct_reference", HISTORICAL_DIRECT_REFERENCE))
    if stamp == DIRECT_REFERENCE:
        return
    summary = (
        "log_direct", "post_mean", "post_cov", "post_median", "direct_stats",
        "loo", "loo_median", "loo_source",
    )
    required = (
        "lc_nodes", "log_jeffreys", "ancestor", "population_pivot",
        "population_units",
    )
    if not any(k in result for k in summary) and not all(k in result for k in required):
        return
    result["archived_direct_reference"] = stamp
    for key in (
        *summary, "integration_ok", "direct_summary_complete", "direct_tau_days",
        "direct_tau_dex",
    ):
        if key in result:
            result["archived_" + key] = result.pop(key)
    if not all(k in result for k in required):
        result["direct_reference"] = stamp
        result["direct_summary_complete"] = False
        return

    nodes = np.asarray(result["lc_nodes"], dtype=float)
    j = np.asarray(result["log_jeffreys"], dtype=float)
    pivot = np.asarray(result["population_pivot"], dtype=float)
    units = np.asarray(result["population_units"], dtype=float)
    if (
        nodes.ndim != 3 or nodes.shape[0] != 2 or nodes.shape[-1] != 4
        or nodes.shape[:2] != j.shape or pivot.shape != (3,) or units.shape != (3,)
        or not np.isfinite(nodes[..., :3]).all() or not np.isfinite(j).all()
        or np.any(np.isnan(nodes[..., 3]) | np.isposinf(nodes[..., 3]))
        or not np.isfinite(nodes[..., 3]).any(axis=1).all()
        or not np.isfinite(pivot).all() or not np.all(np.isfinite(units) & (units > 0))
    ):
        raise ValueError("Invalid stored two-DRW direct reference nodes")
    t = (pivot[1] + units[1] * nodes[..., 1]) / LN10
    lw = (
        nodes[..., 3] - 0.5 * nodes[..., 2] ** 2
        + reference_log_prior(t, j, pivot_days=1.0)
    )
    result.update(
        **_direct_reference_metadata(False, complete=False),
        log_direct=lw - logsumexp(lw),
        direct_stats=diagnostics(lw, result["ancestor"]),
    )
    if "interim_stats" in result:
        result["integration_ok"] = all(
            reliable(result[k]) for k in ("interim_stats", "direct_stats")
        )


def save(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "fit.npz"
        np.savez_compressed(tmp, **result)
        tmp.replace(path)


def load(path, *, model=DEFAULT_MODEL):
    with np.load(path, allow_pickle=False) as f:
        if (
            str(f["schema"]) != "qvc.two-drw.v1"
            or str(f["model"]) != model
            or model not in MODELS
        ):
            raise ValueError("incompatible two-DRW model or table schema")
        result = dict(f)
    p = prior(model)
    stamp = stored_prior_digest(result, model)
    if stamp != p.fingerprint():
        # Historical physical draws and compressed likelihood tables remain
        # usable as archived outputs. Do not expose their latent MAP modes
        # or starts as though they were coordinates of the active model.
        if not any(key in result for key in ("lc_nodes", "post_mean", "responsivity")):
            require_current_prior(result, p)
        result.pop("modes", None)
        result.pop("starts", None)
    result["prior_digest"] = stamp
    _load_direct_reference(result, p.fixed)
    return result
