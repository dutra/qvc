"""Approximate AGN-only selection-on posterior from a selection-off NSS run."""

import hashlib
import json
from pathlib import Path
import time
import warnings

import jax
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_t

from qvc.hubble import hubble_eiv_jax_gpu as G
from qvc.hubble import hubble_eiv_lf as E


def _distances(p):
    u, w = np.polynomial.legendre.leggauss(20)
    t = np.log1p([0.2, 0.45, 0.8, 1.3, 2.0, 3.0])[:, None] * 0.5
    q = t * (1 + u)
    w = w * t * np.exp(q)
    om = p.Om0.values[:, None, None]
    w0 = p.w0.values[:, None, None] if "w0" in p else -1
    wa = p.wa.values[:, None, None] if "wa" in p else 0
    E = om * np.exp(3 * q) + (1 - om) * np.exp(3 * (1 + w0 + wa) * q - 3 * wa * (1 - np.exp(-q)))
    return 5 * np.log10((w / np.sqrt(E)).sum(axis=2))


def estimate(
    draws, labels, bounds, off, on, *, seed, candidates=32768, checks=640, training=160, omega_shape=1.0
):
    """Return distinct parameter rows, normalized weights, and diagnostics.

    All parameters use independent uniform box priors. The fitted correction
    only guides the proposal. Final weights use the selected likelihood.
    """
    x = np.asarray(draws, float)
    lab = list(labels)
    N, K, ntrain, b = candidates, checks, training, omega_shape
    if min(N, K, ntrain) < 1 or ntrain > len(x) or not np.isfinite(b) or b < 1:
        raise ValueError("Invalid proposal sizes, training count or Omega shape")
    if x.shape != (len(x), len(lab)) or not np.isfinite(x).all():
        raise ValueError("Invalid selection-off posterior")
    box = np.array([bounds[k] for k in lab])
    if (
        not np.isfinite(box).all()
        or (box[:, 0] >= box[:, 1]).any()
        or (x < box[:, 0]).any()
        or (x > box[:, 1]).any()
    ):
        raise ValueError("Invalid prior box or posterior outside the box")
    rng = np.random.default_rng(seed + 1229)

    def evaluate(points):
        return np.concatenate([np.asarray(off(points[i : i + 32])) for i in range(0, len(points), 32)])

    train = rng.choice(len(x), ntrain, replace=False)
    d = np.array([float(on(y)) for y in x[train]]) - evaluate(x[train])
    if not np.isfinite(d).all():
        raise ValueError("Non-finite training correction. Check model, priors and object order.")
    cos = ["Om0"] + (["w0", "wa"] if "w0" in lab else [])
    names = [k for k in lab if k not in cos + ["log_f"]]
    df = pd.DataFrame(x, columns=lab)
    p = pd.DataFrame({k: rng.uniform(*bounds[k], N) for k in cos + ["log_f"]})
    # Density with respect to the prior. Keep support over the entire Omega interval.

    unit = rng.beta(1, b, N)
    lower, upper = bounds["Om0"]
    p["Om0"] = lower + (upper - lower) * unit
    logrel = np.log(b) + (b - 1) * np.log1p(-unit)
    D = _distances(df)
    T = _distances(p)
    X = np.column_stack([np.ones(len(x)), D - D.mean(0), np.exp(2 * df.log_f)])
    Z = np.column_stack([np.ones(N), T - D.mean(0), np.exp(2 * p.log_f)])

    def regress(a, y, reg):
        return np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * reg, a.T @ y)

    coeff = regress(X, df[names].values, 0.001)
    res = df[names].values - X @ coeff
    V = np.cov(res.T)
    L = np.linalg.cholesky(V)
    zres = np.linalg.solve(L, res.T).T
    # Fit a linear approximation to delta log likelihood, only for proposing points.
    A = np.column_stack([X * 10, zres])
    coef = regress(A[train], d - d.mean(), 0.07)
    q = multivariate_t(shape=V * 1.04, df=16)
    e = q.rvs(size=N, random_state=rng)
    shift = L @ coef[-len(names) :]
    p[names] = Z @ coeff + shift + e
    pred = np.column_stack([Z * 10, np.linalg.solve(L, (e + shift).T).T]) @ coef + d.mean()
    lo, hi = np.array([bounds[k] for k in names]).T
    ok = ((p[names].values >= lo) & (p[names].values <= hi)).all(axis=1)
    arr = p[lab].values
    lp = -np.log(hi - lo).sum() - q.logpdf(e) - logrel
    l0 = evaluate(arr)
    a0 = np.where(ok, lp + l0 + pred, -np.inf)
    # Temper only the sampling probabilities. Restore exact selection likelihood below.
    probs = softmax(0.85 * a0)
    if not np.isfinite(probs).all():
        raise ValueError("No finite candidates. Use a full selected fit.")
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    pick = np.searchsorted(cdf, (np.arange(K) + rng.random()) / K, side="right")
    unique, rev = np.unique(pick, return_inverse=True)
    selected = np.array([float(on(y)) for y in arr[unique]])
    logw = selected[rev.ravel()] + lp[pick] - np.log(N * probs[pick])
    if not np.isfinite(logsumexp(logw)):
        raise ValueError("No finite selected weights")
    w = np.bincount(rev.ravel(), weights=softmax(logw))
    return (
        arr[unique],
        w,
        dict(
            ess=float(1 / (w @ w)),
            max_weight=float(w.max()),
            lnZ=float(logsumexp(logw) - np.log(K)),
            proposal_ess=float(1 / (probs @ probs)),
            selection_evaluations=ntrain + len(unique),
        ),
    )


def fingerprint(work, target):
    """Bind the proposal to the prepared sample without storing private IDs in JSON."""
    paths = [
        Path(work) / f"{stem}_{target}.{ext}"
        for stem, ext in (("static", "npz"), ("meta", "json"), ("ids", "txt"))
    ]
    digests = {}
    for path in paths:
        if path.exists():
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def predict(args, work):
    start = time.monotonic()
    target = args.target
    if target not in ("lcdm", "w0wa") or E.EIV_TAU_Z_FIXED != 0.0:
        raise ValueError("Requires AGN-only lcdm or w0wa with QVC_EIV_TAU_Z_FIXED=0")
    root = Path(work)
    src = Path(args.predict_selection)
    if src.suffix != ".npz":
        raise ValueError("Supply the original selection-off NSS .npz file")
    record = json.loads(src.with_suffix(".json").read_text())
    meta = json.loads((root / f"meta_{target}.json").read_text())
    info = record.get("info", {})
    relation = getattr(args, "agn_relation", "straight")
    if info.get("agn_relation", "straight") != relation:
        raise ValueError("Selection prediction requires draws from the same AGN relation")
    meta = G.relation_meta(meta, relation)
    if (
        record.get("sampler") != "blackjax.nss"
        or record.get("target") != target
        or record.get("status") != "converged"
        or info.get("selection") is not None
        or any(info.get(k) is not None for k in ["obj_mods", "response", "distance_nodes"])
    ):
        raise ValueError("Requires a converged unmodified AGN-only selection-off NSS run")
    labels = meta["labels"]
    expected = {
        "M0_agn",
        "alpha_agn",
        "beta_agn",
        "log_f",
        "Om0",
        "eiv_log_eta",
        "eiv_tau0",
        "eiv_tau_lum",
        "eiv_log_tau_std",
    }
    if target == "w0wa":
        expected.update(["w0", "wa"])
    if relation == "logcosh":
        expected.add(G.BEND_PARAM)
    bounds = meta["bounds"]
    model = {"lcdm": "FlatLambdaCDM", "w0wa": "Flatw0waCDM"}[target]
    if (
        meta["model"] != model
        or set(labels) != expected
        or list(bounds) != labels
        or record.get("labels", list(record["posterior"])) != labels
        or info.get("bounds", bounds) != bounds
    ):
        raise ValueError("Source model, labels or bounds do not match the prepared inputs")
    for fixed in [meta.get("fixed", {}), info.get("fixed", {})]:
        if (
            fixed.get("H0", 73.6) != 73.6
            or fixed.get("eiv_tau_z", 0) != 0
            or set(fixed) - {"H0", "eiv_tau_z"}
        ):
            raise ValueError("Unsupported fixed parameters")
    hashes = fingerprint(root, target)
    if "input_sha256" in record and hashes != record["input_sha256"]:
        raise ValueError("Prepared inputs changed since the selection-off run")
    verified = "input_sha256" in record
    if not verified:
        warnings.warn(
            "Legacy posterior without input hashes. Independently verify membership, order and priors."
        )
    with np.load(src) as data:
        x = data["post"]
    if not np.allclose(
        np.median(x, axis=0), [record["posterior"][k]["median"] for k in labels], rtol=1e-7, atol=1e-8
    ):
        raise ValueError("Posterior does not match its JSON summary")
    ids = (root / f"ids_{target}.txt").read_text().split()
    with np.load(root / f"static_{target}.npz") as data:
        static = dict(data)
    if (
        not ids
        or len(ids) != len(set(ids))
        or len(ids) != len(static["z"])
        or len(ids) != meta.get("n_obj", len(ids))
    ):
        raise ValueError("Input IDs must be unique and aligned to the static rows")
    table = Path(args.selection_table)
    sel = G.selection_from_env(ids, str(table))
    opts = dict(early_de_guard=meta["early_de_guard"], precision="f64")
    common = (static, model, labels, {"H0": 73.6})
    off = G.BatchedLogL(*common, **opts)
    on = G.BatchedLogL(
        *common,
        **opts,
        selection=sel,
        sel_gh=9,
        sel_numerator="true-x",
        sel_quad="adaptive",
        sel_lmode="moment",
    )
    settings = dict(
        seed=args.seed,
        candidates=args.candidates,
        checks=args.checks,
        training=args.training,
        omega_shape=args.omega_shape,
    )
    rows, w, diag = estimate(x, labels, bounds, jax.jit(off.batch), jax.jit(on.single), **settings)
    summary = {}
    for label, col in zip(labels, rows.T):
        u = col.argsort()
        lo, mid, hi = np.interp([0.16, 0.5, 0.84], np.cumsum(w[u]) - 0.5 * w[u], col[u])
        summary[label] = dict(median=mid, q16=lo, q84=hi, std=np.sqrt(w @ ((col - w @ col) ** 2)))
    result = dict(
        sampler="selection_importance",
        agn_relation=relation,
        status="approximate",
        target=target,
        source=str(src.resolve()),
        input_sha256=hashes,
        source_hashes_verified=verified,
        source_seed=record["seed"],
        table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        selection=str(table.resolve()),
        labels=labels,
        bounds=bounds,
        early_de_guard=meta["early_de_guard"],
        n_obj=len(ids),
        posterior=summary,
        wall_s=time.monotonic() - start,
        **settings,
        **diag,
    )
    if diag["ess"] < 100 or diag["max_weight"] > 0.05:
        warnings.warn("Concentrated weights. Increase sampling or check a full selected fit.")
    stem = root / f"prediction_{src.stem}_seed{args.seed}{args.tag}"
    np.savez(str(stem) + ".npz", points=rows, weights=w, labels=labels)
    Path(str(stem) + ".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"[selection prediction] {stem}  approximate lnZ={diag['lnZ']:.4f} ESS={diag['ess']:.1f} max weight={diag['max_weight']:.4f} time={result['wall_s']:.1f}s"
    )
    return result
