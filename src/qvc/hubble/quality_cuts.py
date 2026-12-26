"""Quality cuts and their selection correction in the conditional Hubble fit.

Nothing here runs unless a caller passes cuts. Fits without cuts are unchanged.

For a sample that must pass a set of cuts, a(q, x) = P(pass | q, x) enters the
likelihood of ``conditional_population``. q is the latent variability and x
holds what the likelihood conditions on (magnitude, redshift, survey, number of
epochs). Two kinds of cut need different treatment.

independent  Measured apart from the light curve: host fraction, A2500,
             spectrum or SED chi-square. a multiplies both integrals.
light_curve  Computed from the light curve itself, such as its S/N. Given the
             light curve the result is already known, so a multiplies only the
             normalization.

If a does not depend on q, an independent cut cancels exactly.

Status of the tests on 23 Dec 2026. In mocks with a Gaussian light-curve
likelihood and no targeting term, the correction removes about 70 to 95 percent
of the shift that the cuts cause in Omega_m. Those mocks draw the cuts from the
same logistic form that is fitted here, so they do not test a wrong form or
errors shared by the host fraction, A2500 and the magnitude.

WARNING. The combined host fraction and A2500 cut is NOT reliable on the real
sample. Omega_m rises far more than in any mock, also after the correction, and
the cause is not established. Do not quote its corrected Omega_m as a result.

Limits tested on 26 Dec 2026 with 1,858 AGNs. No limit is a default.

usable      LOO chi-square <= 1.1 and SED chi-square <= 5.
not usable  LOO chi-square <= 1 and SED chi-square <= 1.5.

LOO is the leave-one-out chi-square of the light-curve fit. It was tested with
light curves simulated at the real dates, then fitted and cut like the data,
without optical targeting. At <= 1.1 the corrected Omega_m stays within 0.01 of
the fit without cuts, and the cut alone also moves it by less than 0.01. A limit
of 1 rejects 44 percent of light curves that follow the model exactly, and the
corrected Omega_m can come out 0.05 low.

SED chi-square <= 5 changes the real Omega_m by no more than removing as many
AGNs at random. With <= 1.5 the real Omega_m rises from 0.45 to 0.72, and to 0.65
to 0.73 after the correction. The cause is not established, so do not quote it.
The SED simulations were simplified. They drew the pass label from assumed
dependences on variability and on the m2500 error, at the rate of the 1.5 limit.
The SED fits themselves were not simulated.

Open: a made-up light-curve mismatch lowered the simulated Omega_m from about
0.33 to 0.12 without any cut. See docs/notes/production_fixes_ledger.md.
"""
import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, softmax

from qvc.hubble.conditional_population import population_moments
from qvc.hubble.host_cut import condition_packed, fit_gate

KINDS = ("independent", "light_curve")
FOLDS = 5
_SLOPE_COLUMNS = (1, 3, 6)  # magnitude, redshift and epochs in ``design``
_CENTER, _WIDTH = np.array([0., .4, 0.]), np.array([.2, .45, 1.])


@dataclass(frozen=True)
class Cut:
    """One pass label per AGN and how the cut was measured."""

    name: str
    passed: np.ndarray
    kind: str = "independent"

    def __post_init__(self):
        passed = np.asarray(self.passed)
        if passed.dtype != bool or passed.ndim != 1:
            raise ValueError(f"{self.name}: passed must be a one-dimensional boolean array")
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {KINDS}")
        object.__setattr__(self, "passed", passed)


def light_curve_snr(flux, error):
    """Median flux over error, all epochs and bands of one AGN together."""
    return float(np.median(np.asarray(flux, float) / np.asarray(error, float)))


def fit_quality_cuts(table, loo_max=None, sed_max=None):
    """Cuts on the SED fit and on the light-curve fit, none by default.

    ``sed_max`` limits ``sed_reduced_chi2_ref``, a separate measurement.
    ``loo_max`` limits ``loo_chi2_eff``, the mean squared standardized
    leave-one-out residual. The light curve fixes that label, so it changes
    only the normalization. The SED cut comes first, as ``fit_gates`` expects.

    An AGN without a fit has no value to cut on. It raises here, and must be
    handled before the cuts.
    """
    cuts = []
    for column, limit, kind in (("sed_reduced_chi2_ref", sed_max, "independent"),
                                ("loo_chi2_eff", loo_max, "light_curve")):
        if limit is None:
            continue
        value = np.asarray(table[column], float)
        if not np.isfinite(value).all():
            raise ValueError(f"{column} is missing for {(~np.isfinite(value)).sum()} AGNs")
        cuts.append(Cut(f"{column} <= {limit:g}", value <= limit, kind))
    return cuts


def plate_folds(plate):
    """Fold of each AGN. A spectroscopic plate is never split between folds."""
    def fold(p):
        digest = hashlib.sha256(f"QVC-tier856-plate:{int(p)}".encode()).digest()
        return int.from_bytes(digest[:8], "big") % FOLDS
    return np.array([fold(p) for p in plate])


def design(z, magnitude, epochs, survey):
    """The quantities x that the pass probability may depend on besides q."""
    z, m = np.asarray(z, float), np.asarray(magnitude, float) - 22.
    v = np.log(np.asarray(epochs, float) / 500.)
    survey = np.char.lower(np.asarray(survey, dtype=str))
    return np.c_[np.ones(len(z)), m, m * m / 4, z - 1.6, (z - 1.6)**2,
                 np.maximum(.95 - z, 0) * 3, v, v * v,
                 survey == "boss", survey == "eboss"].astype(float)


def _scaled(nodes):
    return (nodes.transpose(0, 2, 1) - _CENTER) / _WIDTH


def latent_features(x, q, vary=False):
    """Latent terms of the pass probability, (n, nodes, features).

    By default the three scaled values of q. With ``vary`` their slopes may also
    change with magnitude, redshift and number of epochs. A light curve with few
    epochs says little about q, so passing then follows q less closely.
    """
    if not vary:
        return q
    return np.concatenate([q] + [q * x[:, j, None, None] for j in _SLOPE_COLUMNS], axis=2)


def latent_draws(p, spectra, light_curve, rng, draws=96):
    """Stratified draws of q from the posterior of each AGN, scaled for training.

    ``p`` must come from a fit without the fold that the draws will be used for.
    """
    table = np.asarray(light_curve, float)
    mean, cov, *_ = population_moments(p, spectra.arrays())
    out = np.empty((len(table), draws, 3))
    for start in range(0, len(table), 100):
        k = slice(start, start + 100)
        r = np.linalg.solve(np.linalg.cholesky(cov[k]), table[k, :3] - mean[k, :, None])
        with np.errstate(divide="ignore"):
            cdf = softmax(np.log(table[k, 3]) - .5 * (r**2).sum(1), axis=1).cumsum(1)
        cdf /= cdf[:, -1:]
        level = (np.arange(draws) + rng.random((len(cdf), draws))) / draws
        ix = np.array([np.searchsorted(a, b) for a, b in zip(cdf, level)])
        out[k] = _scaled(np.take_along_axis(table[k, :3], ix[:, None], 2))
    return out


@dataclass(frozen=True)
class LightCurveGate:
    """Logistic pass probability of a cut computed from the light curve."""

    theta: np.ndarray
    n_design: int
    fit: dict

    def log_pass(self, x, q):
        return log_expit((x @ self.theta[:self.n_design])[:, None] + q @ self.theta[self.n_design:])


def fit_light_curve_gate(x, q, passed, *, weights=None, penalty=2., starts=4, seed=18722):
    """Fit P(pass | q, x) when the label is fixed by the same light curve as q.

    Label and q draws of one AGN are then draws from their joint distribution,
    so the loss averages the Bernoulli loss over the draws. For an independent
    cut ``host_cut.fit_gate`` averages the probability instead.
    """
    x, q, y = np.asarray(x, float), np.asarray(q, float), np.asarray(passed, float)
    if not 0 < y.sum() < len(y):
        raise ValueError("Training needs AGNs on both sides of the cut")
    w = np.full(q.shape[:2], 1. / q.shape[1]) if weights is None else np.asarray(weights, float)
    if w.shape != q.shape[:2] or not np.allclose(w.sum(1), 1.):
        raise ValueError("Draw weights must be normalized per AGN")
    k, size = x.shape[1], x.shape[1] + q.shape[2]
    ridge = np.r_[0., np.full(size - 1, float(penalty))]

    def loss(v):
        eta = (x @ v[:k])[:, None] + q @ v[k:]
        value = ((np.logaddexp(0., eta) - y[:, None] * eta) * w).sum() + .5 * v @ (ridge * v)
        a = (expit(eta) - y[:, None]) * w
        return value, ridge * v + np.r_[x.T @ a.sum(1), np.einsum("nd,ndk->k", a, q)]

    base = np.zeros(size)
    base[0] = np.log(y.mean() / (1 - y.mean()))
    records = []
    for j in range(starts):
        start = np.random.default_rng(seed + j).normal(0., .075, size) if j else base
        r = minimize(loss, start, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=2000, maxcor=28, gtol=1e-7, ftol=5e-14))
        records.append(dict(start=start.tolist(), theta=r.x.tolist(), loss=float(r.fun),
                            grad=float(np.abs(r.jac).max())))
    if np.ptp([r["loss"] for r in records]) > 1e-3:
        raise RuntimeError(f"Gate optimizations disagree: {[r['loss'] for r in records]}")
    best = int(np.argmin([r["loss"] for r in records]))
    return LightCurveGate(np.array(records[best]["theta"]), k,
                          dict(starts=records, best=best, n=len(y), passed=int(y.sum())))


def keep_all(cuts):
    """AGNs that pass every cut."""
    return np.logical_and.reduce([c.passed for c in cuts])


def fit_gates(cuts, x, draws, folds, vary_slopes=False):
    """Fit every pass probability without the fold it will be used for.

    ``draws[f]`` holds draws for all AGNs from a population fitted without fold
    f. Each cut is trained on the AGNs that pass the cuts before it, so the
    product of the gates is the probability to pass all of them. Give the same
    ``vary_slopes`` to ``correct_tables``.
    """
    n, folds = len(x), np.asarray(folds)
    if not cuts or any(len(c.passed) != n for c in cuts) or len(folds) != n:
        raise ValueError("Cuts, design and folds must cover the same AGNs")
    if folds.min() < 0 or folds.max() >= len(draws) or any(len(q) != n for q in draws):
        raise ValueError("Give latent draws of every AGN for every fold")
    out = []
    for f, q in enumerate(draws):
        q = latent_features(x, q, vary_slopes)
        left, log_pass, gates = folds != f, np.zeros(q.shape[:2]), []
        for c in cuts:
            # Draws given the light curve and the earlier independent cuts.
            weights = softmax(log_pass[left], axis=1)
            if c.kind == "independent":
                # Only the pass label is used: 0 passes and 1 fails.
                g = fit_gate("logistic", x[left], q[left], np.where(c.passed[left], 0., 1.),
                             weights=weights, limit=.5)
                log_pass = log_pass + g.log_pass(x, q)
            else:
                g = fit_light_curve_gate(x[left], q[left], c.passed[left], weights=weights)
            gates.append((c.kind, g))
            left = left & c.passed
        out.append(gates)
    return out


def correct_tables(gates, x, folds, light_curve, targeting, vary_slopes=False):
    """Integration tables of kept AGNs with the pass probabilities included.

    Pass the result to ``ConditionalPopulationFit`` in place of the originals.
    """
    a, t = np.array(light_curve, float), np.array(targeting, float)
    folds = np.asarray(folds)
    if not len(a) == len(t) == len(x) == len(folds):
        raise ValueError("Tables, design and folds must cover the same AGNs")
    top, bottom = np.zeros((len(a), a.shape[2])), np.zeros((len(t), t.shape[2]))
    for f in np.unique(folds):
        i = np.flatnonzero(folds == f)
        up, down = (latent_features(x[i], _scaled(v[i, :3]), vary_slopes) for v in (a, t))
        for kind, g in gates[f]:
            bottom[i] += g.log_pass(x[i], down)
            if kind == "independent":
                top[i] += g.log_pass(x[i], up)
    a[:, 3], t[:, 4] = condition_packed(a[:, 3], t[:, 4], top, bottom)
    return a, t
