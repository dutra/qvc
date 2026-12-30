"""One photometric screen for the independent two-DRW likelihood.

Use signed observed flux in its native band units. The result selects which
variances may increase. It never replaces a measurement or deletes a row.
"""

import numpy as np
from scipy.linalg import helmert

VISIT_ODDS = 3e-4
EXTRA_NOISE = 1.0  # one external reference flux in the normalized Design


def _visits(survey, time):
    """SDSS filters in one scan share a decision. Other exposures stand alone."""
    visit = np.arange(len(time))
    start = -np.inf
    for j in np.flatnonzero(survey == 0):
        if time[j] - start > 0.018:
            start = time[j]
            first = j
        visit[j] = first
    return visit


def _reference(time, flux, error):
    """Use up to eight nearby nights, requiring six and one within 30 days.

    Work in observer days, per band and survey. Collapse same-night repeats
    for the reference only. Half the long-term scatter guards against quiet
    local windows in a genuinely variable light curve.
    """
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(time) > 0.4), len(time)]
    n = len(edges) - 1
    if n < 7:
        return flux, np.zeros_like(flux), np.zeros(len(time), dtype=bool)
    count = np.diff(edges)
    night = np.repeat(np.arange(n), count)
    t, y, e = (v[edges[:-1]].astype(float) for v in (time, flux, error))
    for j in np.flatnonzero(count > 1):
        sl = slice(edges[j], edges[j + 1])
        t[j], y[j], e[j] = (np.median(v[sl]) for v in (time, flux, error))
    k = min(8, n - 1)
    near = np.arange(n)[:, None] + np.r_[-k:0, 1 : k + 1]
    dt = np.abs(t[:, None] - t[near.clip(0, n - 1)])
    dt[(near < 0) | (near >= n)] = np.inf
    order = np.argsort(dt, axis=1, kind="stable")[:, :k]
    j = np.take_along_axis(near, order, axis=1)
    ref = np.median(y[j], axis=1)
    spread = 1.4826 * np.median(np.abs(y[j] - ref[:, None]), axis=1)
    global_scatter = max(1.4826 * np.median(np.abs(y - np.median(y))), np.median(e))
    scatter = np.maximum(
        np.maximum(spread, np.median(e[j], axis=1)), 0.5 * global_scatter
    )
    score = (flux - ref[night]) / np.hypot(error, scatter[night])
    return ref[night], score, dt.min(axis=1)[night] <= 30.0


def classify(d):
    """Screen signed flux after the existing field and isolated-point cuts.

    An excursion beyond 8 local scales, or two same-sign SDSS bands beyond
    4, makes a visit eligible. Only discrepant bands in that visit can take
    extra noise. Keep the signed scores for audit. The data-dependent mask
    is fixed during each fit, including the optical targeting calculation.
    """
    time = d.time * (1.0 + d.redshift)
    if not (
        np.isfinite(time).all()
        and np.all(np.diff(time) >= 0)
        and np.all(d.error > 0)
        and np.isfinite(d.error).all()
        and np.isfinite(d.flux).all()
    ):
        raise ValueError(
            "Expected time-sorted finite observations with positive errors"
        )
    visit = _visits(d.survey, time)
    score = np.zeros(len(time))
    usable = np.zeros(len(time), dtype=bool)
    ref = np.array(d.flux, float)
    for s, b in np.unique(np.column_stack([d.survey, d.band]), axis=0):
        ix = (d.survey == s) & (d.band == b)
        ref[ix], score[ix], usable[ix] = _reference(time[ix], d.flux[ix], d.error[ix])

    def any_in_visit(flag):
        return np.bincount(visit[flag], minlength=len(time))[visit] > 0

    # Leave the entire scan used for optical targeting with its original noise.
    protected = any_in_visit(np.any(d.contrasts > 0, axis=1))
    r = np.where(usable & ~protected, score, 0.0)
    extreme = any_in_visit(np.abs(r) > 8)
    paired = np.zeros(len(time), dtype=bool)
    for sign in (-1.0, 1.0):
        hit = (sign * r > 4) & (d.survey == 0)
        if hit.sum() >= 2:
            pairs = np.unique(np.column_stack([visit[hit], d.band[hit]]), axis=0)
            paired |= np.bincount(pairs[:, 0], minlength=len(time))[visit] >= 2

    # A paired anomaly supports including moderately discrepant companion
    # bands. Keep the original stricter companion threshold for isolated spikes.
    mask = (extreme & (np.abs(r) > 4)) | (paired & (np.abs(r) > 3))
    return dict(mask=mask, visit=visit, coincident=paired, score=score, ref=ref)


class VisitNoise:
    """Integrate one binary choice per eligible visit at fixed GP parameters.

    This is a conditional robustness rule. Compute the screen once on the
    observed light curve. Hold it fixed in the targeting projection as well.
    """

    def __init__(self, design):
        z = classify(design)
        rows = np.flatnonzero(z["mask"])
        ix = rows[np.argsort(z["visit"][rows], kind="stable")]
        self.rows = ix.astype(np.int32)
        self.ids, inv = np.unique(z["visit"][ix], return_inverse=True)
        self.group = inv.astype(np.int32)
        self.score = z["score"][ix]
        m = len(ix)
        if len(self.ids) > 20 or m > 64:
            raise ValueError(
                "Visit mixture exceeds the exact integration budget. "
                "Review the data before fitting. No measurements were discarded."
            )
        # Equal-weight points with mean zero and identity covariance.
        self.simplex = helmert(m + 1).T * np.sqrt(m + 1) if m else None
        self.target_terms = []
        W = design.contrasts
        cols = np.any(W != 0, axis=0)
        for g in range(len(self.ids)):
            w = EXTRA_NOISE * W[ix[inv == g]][:, cols]
            if np.any(w):
                self.target_terms.append(w.T @ w)

    def __bool__(self):
        return bool(len(self.rows))

    def evaluate(self, obs, bands, x, gradient=False):
        """Exact marginal cost. The Gaussian score is quadratic in the offsets."""
        from . import _native as native

        loss, raw = native.visit_likelihood(
            obs, bands, x, self.rows, self.group, EXTRA_NOISE, VISIT_ODDS, gradient
        )
        if not gradient:
            return loss
        if loss[0] >= 1.0e95:
            return loss[0], np.zeros(x.shape[1])
        m = len(self.rows)
        block = raw[:-m].reshape(m, m + 1)
        mean = block[:, m] * EXTRA_NOISE
        second = np.triu(block[:, :m])
        second += np.triu(second, 1).T
        cov = second * EXTRA_NOISE**2 - np.outer(mean, mean)
        # Fisher identity: average the original Gaussian score over noise
        # offsets given the data. Matching their first two moments suffices.
        lam, U = np.linalg.eigh(cov)
        if lam.min() < -1.0e-8:
            raise ArithmeticError("invalid conditional visit covariance")
        offsets = mean + (self.simplex * np.sqrt(np.maximum(lam, 0.0))) @ U.T
        work = obs.copy()
        grad = np.zeros(x.shape[1])
        for shift in offsets:
            work[self.rows, 3] = obs[self.rows, 3] - shift
            grad += native.evaluate(work, bands, x, True)[1]
        return loss[0], grad / len(offsets)

    def probabilities(self, model, x):
        """One probability per visit at a single physical parameter vector."""
        from . import _native as native

        laws = model.laws
        p = np.array([0.99, 0.01] if model.mixture else [1.0])
        logw = np.log(p)
        values = []
        first = np.r_[True, np.diff(self.group) != 0]
        for i, obs in enumerate(laws):
            f, q = native.visit_likelihood(
                obs, model.band, x, self.rows, self.group, EXTRA_NOISE, VISIT_ODDS, True
            )
            if not np.isfinite(f[0]) or f[0] >= 1.0e95:
                raise ArithmeticError("undefined visit probabilities at invalid MAP")
            logw[i] -= f[0]
            values.append(q[-len(first) :][first])
        values = np.stack(values)
        tolerance = 64 * np.finfo(float).eps
        if (not np.isfinite(values).all() or np.any(values < -tolerance)
                or np.any(values > 1.0 + tolerance)):
            raise ArithmeticError("invalid conditional visit probability")
        # Subtract the largest log weight before normalizing by the sum.
        # Subtracting an absolute logsumexp can lose ulps of normalization
        # when both laws have large, similar negative log likelihoods.
        weights = np.exp(logw - np.max(logw))
        weights /= weights.sum()
        result = weights @ np.clip(values, 0.0, 1.0)
        if (not np.isfinite(result).all() or np.any(result < -tolerance)
                or np.any(result > 1.0 + tolerance)):
            raise ArithmeticError("invalid marginal visit probability")
        return np.clip(result, 0.0, 1.0)

    def targeting(self, log_prob, covariance):
        """Project each active additive covariance as W' V W."""
        norm = len(self.target_terms) * np.log1p(VISIT_ODDS)
        result = -np.inf
        for state in range(1 << len(self.target_terms)):
            C = covariance
            for j, term in enumerate(self.target_terms):
                if state & (1 << j):
                    C = C + term
            lp = state.bit_count() * np.log(VISIT_ODDS) - norm
            result = np.logaddexp(result, lp + log_prob(C))
        return result
