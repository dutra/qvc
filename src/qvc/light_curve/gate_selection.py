"""Pass probability of the binned variability gate for a damped random walk, and per-object selection tables.

The gate statistic (:func:`qvc.light_curve.variability_metrics.gate_statistic`) bins the epochs with
:func:`~qvc.light_curve.variability_metrics.gap_aligned_bins`, takes the inverse-variance mean mu_b of each bin
(W_b = sum 1/e_i^2 over the quoted errors e) and forms chi^2 = sum_b W_b (mu_b - mubar)^2 with mubar the W-weighted
mean of the bin means; G = chi^2 / (n_bins - 1).

With y_b = sqrt(W_b) mu_b, chi^2 = y^T P y, P = I - u u^T, u = sqrt(W) / |sqrt(W)|. For a Gaussian light curve
m = const + x, x ~ N(0, sigma^2 R(tau_obs) + diag(e_true^2)) (a DRW of stationary sd sigma and observed-frame
timescale tau_obs), y is Gaussian with covariance

    C = sigma^2 S(tau) + N,  S_bc = sqrt(W_b W_c) sum_{i in b, j in c} a_i a_j exp(-|t_i - t_j| / tau),
    a_i = (1 / e_i^2) / W_b,  N_bb = W_b sum_{i in b} a_i^2 e_true_i^2  (= 1 when the true noise equals e),

so chi^2 = sum_k lambda_k Z_k^2 exactly, lambda the eigenvalues of P C P (one is 0). P(G >= c) is the upper tail of
this weighted chi^2 sum at x = c (n_bins - 1), from the Lugannani-Rice saddlepoint approximation
(:func:`logsf_quadform`; :func:`sf_exact_imhof` is the exact inversion, for checks).

:func:`build_selection_table` evaluates ln P_i(pass | s, t) on a grid of the pivoted light-curve regressors
s = log10(sigma_uv / 0.2 mag) and t = log10(tau_uv_rf / 200 d), with the per-object band mapping
sigma_g = 0.2 * 10**(s + ds_g) and tau_g,obs = 200 * 10**(t + dt_g) * (1 + z), and writes the table format read by
:func:`qvc.hubble.hubble_eiv_lf.load_selection_table` (``QVC_EIV_SELECTION_TABLE``): an ``.npz`` with object_id,
s_grid, t_grid, log_p_pass (N, ns, nt), plus cut, dof and a JSON metadata string.

Pass rules: one-sided ``G >= c`` (ln P with no floor, -inf where the probability underflows) or two-sided
``c1 <= G < c2`` (ln[sf(c1) - sf(c2)] in float64, floored at ln(1e-12) where the difference is below 1e-12).
Objects with fewer than two bins (G undefined, never selected) get ln P = -inf.

Command line: ``python -m qvc.light_curve.gate_selection --help``.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
from scipy.special import erfcx, log_ndtr

from qvc.light_curve.variability_metrics import gap_aligned_bins, gate_epochs

S_GRID_DEFAULT = np.round(np.linspace(-3.0, 3.0, 101), 6)
T_GRID_DEFAULT = np.round(np.linspace(-3.0, 4.0, 101), 6)
SIGMA_PIVOT = 0.2  # mag
TAU_PIVOT = 200.0  # days, rest frame
CUTS_DEFAULT = (20.0, 50.0)
TWO_SIDED_FLOOR_P = 1e-12

META_COLUMNS_DEFAULT = dict(
    z="z",
    log_sigma_uv="log_sigma_uv",
    log_tau_uv_rf="log_tau_uv_rf",
    log_sigma_band="log_sigma_total_rms_band_g",
    log_tau_band_rf="log_tau_band_g_RF",
)


# ---------------------------------------------------------------------------
# Exact distribution of the binned chi^2 for a DRW
# ---------------------------------------------------------------------------
def bin_structure(t, e, e_true=None, *, bin_width=365.0, gap_threshold=180.0):
    """Bins exactly as :func:`~qvc.light_curve.variability_metrics.compute_binned_chi_squared` builds them.

    ``t`` time ordered, ``e`` the quoted errors (weights), ``e_true`` the true noise (default ``e``).
    Returns dict(groups, W, a, N, t, nb).
    """
    t = np.asarray(t, float)
    e = np.asarray(e, float)
    e_true = e if e_true is None else np.asarray(e_true, float)
    edges = gap_aligned_bins(t, bin_width=bin_width, gap_threshold=gap_threshold)
    if not np.all(np.diff(edges) > 0):
        raise ValueError("gap_aligned_bins returned non-increasing edges.")
    b = np.clip(np.digitize(t, edges) - 1, 0, len(edges) - 2)
    w = 1.0 / e**2
    groups = [np.flatnonzero(b == k) for k in np.unique(b)]
    W = np.array([w[g].sum() for g in groups])
    a = [w[g] / W[k] for k, g in enumerate(groups)]
    N = np.array([W[k] * np.sum(a[k] ** 2 * e_true[g] ** 2) for k, g in enumerate(groups)])
    tmin = np.array([t[g].min() for g in groups])
    tmax = np.array([t[g].max() for g in groups])
    if not np.all(tmax[:-1] <= tmin[1:]):
        raise ValueError("bins are not disjoint, time-ordered intervals (times must be sorted).")
    return dict(groups=groups, W=W, a=a, N=N, t=t, nb=len(groups))


def S_matrices(bs, tau_obs):
    """S(tau) of :func:`bin_structure` for an array of observed-frame timescales: (n_tau, nb, nb).

    Off-diagonal blocks use the separability of exp(-(t_j - t_i) / tau) for bins disjoint in time (all exponents
    <= 0, stable for any tau)."""
    tau = np.atleast_1d(np.asarray(tau_obs, float))
    nb = bs["nb"]
    t = bs["t"]
    sW = np.sqrt(bs["W"])
    S = np.empty((tau.size, nb, nb))
    Lb = np.empty((tau.size, nb))
    Rc = np.empty((tau.size, nb))
    tmax = np.array([t[g].max() for g in bs["groups"]])
    tmin = np.array([t[g].min() for g in bs["groups"]])
    for k, g in enumerate(bs["groups"]):
        a = bs["a"][k]
        Lb[:, k] = np.exp(-(tmax[k] - t[g])[None, :] / tau[:, None]) @ a
        Rc[:, k] = np.exp(-(t[g] - tmin[k])[None, :] / tau[:, None]) @ a
        D = np.abs(t[g][:, None] - t[g][None, :])
        S[:, k, k] = np.einsum("i,tij,j->t", a, np.exp(-D[None] / tau[:, None, None]), a)
    gap = tmin[None, :] - tmax[:, None]
    iu = np.triu_indices(nb, 1)
    off = Lb[:, iu[0]] * Rc[:, iu[1]] * np.exp(-gap[iu][None, :] / tau[:, None])
    S[:, iu[0], iu[1]] = off
    S[:, iu[1], iu[0]] = off
    return S * (sW[:, None] * sW[None, :])[None]


def eigs_grid(bs, sigma, tau_obs):
    """Eigenvalues of P (sigma^2 S(tau) + N) P for all (tau, sigma): (n_tau, n_sigma, nb), one of them ~0."""
    nb = bs["nb"]
    u = np.sqrt(bs["W"])
    u = u / np.linalg.norm(u)
    Pm = np.eye(nb) - np.outer(u, u)
    PSP = Pm @ S_matrices(bs, tau_obs) @ Pm
    PNP = Pm @ np.diag(bs["N"]) @ Pm
    sig = np.atleast_1d(np.asarray(sigma, float))
    C = sig[None, :, None, None] ** 2 * PSP[:, None] + PNP[None, None]
    return np.linalg.eigvalsh(C)


def logsf_quadform(lam, x, tol_rel=1e-9, _inner=False):
    """ln P(sum_k lam_k Z_k^2 >= x) by the Lugannani-Rice saddlepoint approximation.

    lam: (..., K) nonnegative (zeros allowed); x broadcastable to lam.shape[:-1]. Vectorized bisection for the
    saddlepoint; the deep upper tail uses the scaled complementary error function (no cancellation floor)."""
    lam = np.asarray(lam, float)
    lam = np.where(lam > 1e-12 * lam.max(axis=-1, keepdims=True), lam, 0.0)
    x = np.broadcast_to(np.asarray(x, float), lam.shape[:-1]).copy()
    K = (lam > 0).sum(-1)
    lmax = lam.max(-1)
    lo = -K / x - 1.0 / lmax  # K'(lo) < x
    hi = 0.5 / lmax * (1 - 1e-15)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        Kp = np.sum(lam / (1 - 2 * mid[..., None] * lam), -1)
        big = Kp > x
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
        if np.all((hi - lo) <= tol_rel * (np.abs(lo) + 1e-300)):
            break
    u = 0.5 * (lo + hi)
    one = 1 - 2 * u[..., None] * lam
    Kc = -0.5 * np.sum(np.log(one), -1)
    K2 = np.sum(2 * lam**2 / one**2, -1)
    w = np.sign(u) * np.sqrt(np.maximum(2 * (u * x - Kc), 0.0))
    v = u * np.sqrt(K2)
    with np.errstate(divide="ignore", invalid="ignore"):
        lpb = log_ndtr(-w)
        lphi = -0.5 * w**2 - 0.5 * np.log(2 * np.pi)
        corr = np.exp(lphi - lpb) * (1 / v - 1 / w)
        logp_neg = lpb + np.log1p(np.clip(corr, -1 + 1e-15, None))  # w < 0 (P not small)
        mills = np.sqrt(np.pi / 2) * erfcx(np.abs(w) / np.sqrt(2))
        logp_pos = lphi + np.log(np.maximum(mills - 1 / w + 1 / v, 1e-300))  # w > 0
        logp = np.where(w > 0, logp_pos, logp_neg)
    # near the mean (|w| < 0.02) the formula is 0/0: average the values at x -/+ 0.06 sd
    near = np.abs(w) < 0.02
    if np.any(near) and not _inner:
        sd = np.sqrt(2 * np.sum(lam[near] ** 2, -1))
        a = logsf_quadform(lam[near], x[near] - 0.06 * sd, _inner=True)
        b = logsf_quadform(lam[near], x[near] + 0.06 * sd, _inner=True)
        logp[near] = 0.5 * (a + b)
    return np.minimum(logp, 0.0)


def sf_exact_imhof(lam, x):
    """Exact P(sum lam_k Z_k^2 >= x) by Imhof's (1961) inversion; slow, for checks only."""
    from scipy.integrate import quad

    lam = np.asarray(lam, float)
    lam = lam[lam > 1e-12 * lam.max()]

    def f(u):
        th = 0.5 * np.sum(np.arctan(lam * u)) - 0.5 * x * u
        rho = np.prod((1 + lam**2 * u**2) ** 0.25)
        return np.sin(th) / (u * rho)

    val, _ = quad(f, 0, np.inf, limit=2000, epsabs=1e-13, epsrel=1e-10)
    return 0.5 + val / np.pi


def simulate_drw(t, sigma, tau, n_real, rng):
    """``n_real`` realizations of a zero-mean DRW (stationary sd sigma, timescale tau) at times t (exact recursion)."""
    t = np.asarray(t, float)
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    x = np.empty((n_real, ts.size))
    z = rng.standard_normal((n_real, ts.size))
    x[:, 0] = sigma * z[:, 0]
    r = np.exp(-np.diff(ts) / tau)
    q = sigma * np.sqrt(1 - r * r)
    for j in range(1, ts.size):
        x[:, j] = r[j - 1] * x[:, j - 1] + q[j - 1] * z[:, j]
    out = np.empty_like(x)
    out[:, order] = x
    return out


# ---------------------------------------------------------------------------
# Pass probabilities on the (s, t) grid
# ---------------------------------------------------------------------------
def _normalize_rule(cuts, two_sided):
    if two_sided is not None:
        c1, c2 = (float(c) for c in two_sided)
        if not c1 < c2:
            raise ValueError(f"two-sided rule needs c1 < c2, got {two_sided!r}.")
        return (c1, c2)
    return None


def gate_log_pass_grid(times, errs, *, z, ds, dt, cuts=CUTS_DEFAULT, two_sided=None, s_grid=S_GRID_DEFAULT,
                       t_grid=T_GRID_DEFAULT, e_true=None):
    """ln P(pass | s, t) of one object on the (s, t) grid.

    ``times``/``errs``: the epochs that enter the gate (time ordered, after the clip; see
    :func:`~qvc.light_curve.variability_metrics.gate_epochs`). ``ds``, ``dt``: band mapping
    log10(sigma_band / sigma_uv) and log10(tau_band,rf / tau_uv,rf). Returns (log_p, dof): log_p has shape
    (len(cuts), ns, nt) for one-sided rules ``G >= c`` or (1, ns, nt) for ``two_sided=(c1, c2)``; all -inf when
    the object has fewer than two bins (dof 0).
    """
    s_grid = np.asarray(s_grid, float)
    t_grid = np.asarray(t_grid, float)
    rule2 = _normalize_rule(cuts, two_sided)
    n_rule = 1 if rule2 is not None else len(cuts)
    empty = np.full((n_rule, s_grid.size, t_grid.size), -np.inf)
    if len(times) < 2:
        return empty, 0
    bs = bin_structure(times, errs, e_true)
    dof = bs["nb"] - 1
    if dof < 1:
        return empty, 0
    sig = SIGMA_PIVOT * 10 ** (s_grid + ds)
    tau = TAU_PIVOT * 10 ** (t_grid + dt) * (1 + z)
    lam = np.transpose(eigs_grid(bs, sig, tau), (1, 0, 2))  # (ns, nt, nb)
    c = np.asarray(rule2 if rule2 is not None else cuts, float)
    lp = logsf_quadform(np.broadcast_to(lam[None], (c.size,) + lam.shape), c[:, None, None] * dof)
    if rule2 is None:
        return lp, dof
    d = np.exp(lp[0]) - np.exp(lp[1])
    out = np.where(d > TWO_SIDED_FLOOR_P, np.log(np.clip(d, 1e-300, None)), np.log(TWO_SIDED_FLOOR_P))
    return out[None], dof


def _one(args):
    oid, times, errs, z, ds, dt, kw = args
    lp, dof = gate_log_pass_grid(times, errs, z=z, ds=ds, dt=dt, **kw)
    return oid, lp.astype(np.float32), dof


def build_selection_table(epochs, meta, *, cuts=CUTS_DEFAULT, two_sided=None, s_grid=S_GRID_DEFAULT,
                          t_grid=T_GRID_DEFAULT, nproc=1, meta_columns=None):
    """ln P_i(pass | s, t) for every object of ``meta``.

    ``epochs``: {object_id: (times, errs)} of the gate epochs (e.g. from ``GateStatisticResult.times/errs`` of
    :func:`~qvc.light_curve.variability_metrics.gate_statistic_from_table`); objects without an entry get -inf.
    ``meta``: table with object_id and the columns of ``meta_columns`` (default :data:`META_COLUMNS_DEFAULT`).
    Returns dict(object_id, log_p_pass (n_rule, N, ns, nt) float32, dof (N,), rules) with rules a list of
    ("ge", c) or ("range", c1, c2).
    """
    mc = dict(META_COLUMNS_DEFAULT, **(meta_columns or {}))
    ids = np.asarray(meta["object_id"]).astype(str)
    z = np.asarray(meta[mc["z"]], float)
    ds = np.asarray(meta[mc["log_sigma_band"]], float) - np.asarray(meta[mc["log_sigma_uv"]], float)
    dt = np.asarray(meta[mc["log_tau_band_rf"]], float) - np.asarray(meta[mc["log_tau_uv_rf"]], float)
    kw = dict(cuts=tuple(cuts), two_sided=two_sided, s_grid=np.asarray(s_grid, float), t_grid=np.asarray(t_grid, float))
    none = (np.empty(0), np.empty(0))
    tasks = [(oid, *epochs.get(oid, none), z[i], ds[i], dt[i], kw) for i, oid in enumerate(ids)]
    if nproc > 1:
        with Pool(nproc) as pool:
            res = pool.map(_one, tasks, chunksize=20)
    else:
        res = [_one(a) for a in tasks]
    lp = np.stack([r[1] for r in res], axis=1)
    rules = [("range", *map(float, two_sided))] if two_sided is not None else [("ge", float(c)) for c in cuts]
    return dict(object_id=ids, log_p_pass=lp, dof=np.array([r[2] for r in res], dtype=np.int16), rules=rules,
                s_grid=np.asarray(s_grid, float), t_grid=np.asarray(t_grid, float))


def _rule_tag(rule):
    return f"ge{rule[1]:g}" if rule[0] == "ge" else f"{rule[1]:g}to{rule[2]:g}"


def save_selection_tables(table, out_pattern, *, metadata=None):
    """Write one ``.npz`` per rule in the format of :func:`qvc.hubble.hubble_eiv_lf.load_selection_table`.

    ``out_pattern`` contains ``{rule}`` (replaced by e.g. ``ge20`` or ``20to50``) unless there is a single rule.
    Returns the list of paths."""
    rules = table["rules"]
    if len(rules) > 1 and "{rule}" not in out_pattern:
        raise ValueError("out_pattern must contain {rule} when several rules are written.")
    paths = []
    for k, rule in enumerate(rules):
        md = dict(metadata or {})
        md["pass_rule"] = "G >= %g" % rule[1] if rule[0] == "ge" else "%g <= G < %g" % (rule[1], rule[2])
        path = out_pattern.replace("{rule}", _rule_tag(rule))
        cut = np.array(rule[1]) if rule[0] == "ge" else np.array(rule[1:])
        np.savez(path, object_id=table["object_id"], s_grid=table["s_grid"], t_grid=table["t_grid"],
                 log_p_pass=table["log_p_pass"][k], cut=cut, dof=table["dof"], metadata=np.array(json.dumps(md)))
        paths.append(path)
    return paths


def default_metadata(*, band, surveys, clip):
    return dict(
        statistic=(f"binned reduced chi2 (compute_binned_chi_squared + gap_aligned_bins) of band {band}, "
                   f"surveys {list(surveys) if surveys else 'all'}, outlier clip {'on' if clip else 'off'}"),
        variables="s = log10(sigma_uv / 0.2 mag), t = log10(tau_uv_rf / 200 d) [rest frame]",
        band_mapping=("sigma_band = 0.2 * 10**(s + log_sigma_band - log_sigma_uv); "
                      "tau_band_obs = (1 + z) * 200 * 10**(t + log_tau_band_rf - log_tau_uv_rf); DRW in the band"),
        noise_model="true noise = quoted errors (also the weights)",
        method="exact eigenvalues of the binned covariance + Lugannani-Rice tail",
        grid_axes="log_p_pass[i, j, k] at s_grid[j], t_grid[k]",
        created=time.strftime("%Y-%m-%d %H:%M %Z"),
    )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _read_table(path):
    import pandas as pd

    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    return pd.read_csv(p, dtype={"object_id": str})


def main(argv=None):
    from qvc.light_curve.variability_metrics import gate_statistic_from_table

    ap = argparse.ArgumentParser(
        description="Per-object tables ln P(pass | s, t) of the binned variability gate (QVC_EIV_SELECTION_TABLE format)."
    )
    ap.add_argument("--epochs", required=True, help="long light-curve table (csv or parquet), one row per epoch")
    ap.add_argument("--meta", required=True, help="per-object table (csv or parquet) with z and the light-curve fit columns")
    ap.add_argument("--out", required=True, help="output .npz path; {rule} is replaced by ge<c> or <c1>to<c2>")
    ap.add_argument("--band", default="g")
    ap.add_argument("--surveys", nargs="*", default=["sdss"], help="surveys whose epochs enter (default: sdss); "
                    "give no value for all surveys")
    ap.add_argument("--cuts", nargs="+", type=float, default=list(CUTS_DEFAULT), help="one-sided rules G >= c")
    ap.add_argument("--two-sided", nargs=2, type=float, default=None, metavar=("C1", "C2"),
                    help="two-sided rule C1 <= G < C2 instead of --cuts")
    ap.add_argument("--no-clip", action="store_true", help="skip the 30-day outlier clip")
    ap.add_argument("--nproc", type=int, default=1)
    for key, col in (("time", "time"), ("mag", "mag"), ("err", "magerr"), ("band-col", "band"), ("survey-col", "survey")):
        ap.add_argument(f"--{key}{'' if key.endswith('col') else '-col'}", default=col)
    for key, col in META_COLUMNS_DEFAULT.items():
        ap.add_argument(f"--meta-{key.replace('_', '-')}", default=col)
    a = ap.parse_args(argv)

    t0 = time.time()
    surveys = tuple(a.surveys) if a.surveys else None
    meta = _read_table(a.meta)
    meta["object_id"] = meta["object_id"].astype(str).str.strip()
    ep = _read_table(a.epochs)
    ep["object_id"] = ep["object_id"].astype(str).str.strip()
    ep = ep[ep["object_id"].isin(set(meta["object_id"]))]
    gs = gate_statistic_from_table(
        ep, band=a.band, surveys=surveys, time_col=a.time_col, mag_col=a.mag_col, err_col=a.err_col,
        band_col=a.band_col, survey_col=a.survey_col, clip=not a.no_clip,
    )
    epochs = {oid: (r.times, r.errs) for oid, r in gs.items()}
    meta_columns = {key: getattr(a, f"meta_{key}") for key in META_COLUMNS_DEFAULT}
    table = build_selection_table(epochs, meta, cuts=a.cuts, two_sided=a.two_sided, nproc=a.nproc,
                                  meta_columns=meta_columns)
    md = default_metadata(band=a.band, surveys=surveys, clip=not a.no_clip)
    paths = save_selection_tables(table, a.out, metadata=md)
    n_def = int(np.sum(table["dof"] > 0))
    print(f"{len(table['object_id'])} objects ({n_def} with at least two bins); wrote {', '.join(paths)}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return paths


if __name__ == "__main__":
    main()
