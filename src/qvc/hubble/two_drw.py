"""Conditional Hubble inference with independent two-DRW measurement integrals.

Hold every proposal and each integration table fixed throughout optimization.
Only the spectral population changes. The standalone predictor is a different
data product and is never used as a replacement for the likelihood.
"""

from collections import defaultdict
from dataclasses import dataclass
import warnings

import jax.numpy as jnp
import numpy as np

from qvc.light_curve.two_drw.fit import diagnostics, reliable
from qvc.light_curve.two_drw.integration import Check, Guide, guide_overlap
from qvc.light_curve.two_drw.priors import INDEPENDENT, prior, stored_prior_digest
from .conditional_population import ConditionalPopulationFit, population_moments
from .quality_cuts import log_selection, stratified_draws
from .population_influence import diagnose_influence


@dataclass(frozen=True)
class Selection:
    """Fitted gates of one held-out fold, with this AGN's observed design."""

    gates: tuple
    x: np.ndarray
    vary_slopes: bool = False

    def __call__(self, q, side):
        a = np.asarray(q)
        return log_selection(
            self.gates,
            np.asarray(self.x)[None],
            a.reshape(1, -1, 3),
            side,
            self.vary_slopes,
        ).reshape(a.shape[:-1])


def population_checks(spectra, pilots, selection=None):
    """Per-object checks for a set of pilot population fits on these spectra.

    Construct separate checks for different selections on the same AGN.
    The input to pilots is a sequence of complete HD parameter vectors.
    """
    pilots = tuple(pilots)
    if not pilots:
        raise ValueError("Expected one or more pilot populations")
    n = len(spectra.z)
    if selection is None:
        selection = [None] * n
    if len(selection) != n:
        raise ValueError("Expected one selection per spectrum")
    references = [population_moments(p, spectra.arrays())[:2] for p in pilots]
    return [
        tuple(Check(Guide(m[i], C[i]), selection[i]) for m, C in references)
        for i in range(n)
    ]


def _homogeneous_prior_digest(rows):
    """Permit homogeneous historical physical tables, but never mix prior laws."""
    digests = {stored_prior_digest(row, INDEPENDENT) for row in rows}
    if len(digests) != 1:
        raise ValueError("Mixed independent two-DRW prior digests in the archive")
    return next(iter(digests))


def _check_row(row, object_id, z):
    if (
        str(row["schema"]) != "qvc.two-drw.eiv.v1"
        or str(row["model"]) != INDEPENDENT
        or str(row["source"]) != "smc"
    ):
        raise ValueError("Expected independent two-DRW EIV integrals")
    if int(row["object_id"]) != object_id or not np.isclose(
        z, row["redshift"], atol=1.0e-8, rtol=1.0e-7
    ):
        raise ValueError(f"Unmatched light curve at AGN {object_id}")
    p = prior()
    if not (
        np.allclose(p.pivot, row["population_pivot"], atol=1.0e-10, rtol=0)
        and np.allclose(p.units, row["population_units"], atol=1.0e-10, rtol=0)
    ):
        raise ValueError("Incompatible population definition")
    for key in ("lc_nodes", "target_nodes"):
        nodes = np.asarray(row[key])
        if (
            nodes.ndim != 3
            or nodes.shape[0] != 2
            or nodes.shape[1] < 1
            or nodes.shape[2] != 4
            or not np.isfinite(nodes).all()
        ):
            raise ValueError(f"Invalid {key} at AGN {object_id}")
    ancestors = np.asarray(row["ancestor"])
    if (
        ancestors.shape != row["lc_nodes"].shape[:2]
        or not np.issubdtype(ancestors.dtype, np.integer)
        or (ancestors < 0).any()
        or (ancestors >= ancestors.shape[1]).any()
    ):
        raise ValueError(f"Invalid SMC ancestry at AGN {object_id}")


def training_draws(p, spectra, object_ids, rows, rng, draws=96):
    """Gate training for varying light-curve budgets, before selection.

    Give the parameter vector fitted without the held-out fold. Return scaled q values
    in input order, as expected by quality_cuts.fit_gates.
    """
    if (
        len(rows) != len(spectra.z)
        or len(object_ids) != len(rows)
        or len(set(object_ids)) != len(rows)
    ):
        raise ValueError("Need unique, aligned IDs and one table per AGN")
    _homogeneous_prior_digest(rows)
    mean, cov, *_ = population_moments(p, spectra.arrays())
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        _check_row(row, object_ids[i], spectra.z[i])
        groups[row["lc_nodes"].shape[1]].append(i)
    out = np.empty((len(rows), draws, 3))
    for indices in groups.values():
        for start in range(0, len(indices), 100):
            ix = np.asarray(indices[start : start + 100])
            table = np.stack([rows[i]["lc_nodes"].reshape(-1, 4).T for i in ix])
            out[ix] = stratified_draws(
                mean[ix], cov[ix], table[:, :3], table[:, 3], rng, draws
            )
    return out


def _block(rows, selection, field, side):
    q = np.stack([r[field][..., :3].reshape(-1, 3).T for r in rows])
    w = np.stack([r[field][..., 3].ravel() for r in rows]).astype(float)
    for i, gate in enumerate(selection):
        if gate is not None:
            w[i] += gate(q[i].T, side)
    if np.isnan(w).any() or not np.isfinite(w.max(axis=1)).all():
        raise ValueError("Invalid selection mass")
    return jnp.asarray(q, dtype=float), jnp.asarray(w)


class IndependentPopulationFit(ConditionalPopulationFit):
    """Group different particle budgets without downsampling or padding.

    Each row is an output of two_drw.integration.integrate. Pass only objects
    retained in this analysis, in spectral order. The selected rows still need
    the appropriate pass probabilities learned from the entire parent sample.
    """

    def __init__(self, spectra, object_ids, rows, *, selection=None, chunk=128):
        self.spectra = spectra
        self.object_ids = np.array(object_ids, copy=True)
        n = len(spectra.z)
        if (
            not n
            or self.object_ids.shape != (n,)
            or not np.issubdtype(self.object_ids.dtype, np.integer)
            or len(set(self.object_ids)) != n
            or len(rows) != n
            or not isinstance(chunk, int)
            or chunk < 1
        ):
            raise ValueError("Supply unique object IDs and aligned integration tables")
        if selection is None:
            selection = [None] * n
        if len(selection) != n or not all(
            s is None or isinstance(s, Selection) for s in selection
        ):
            raise ValueError("Supply one Selection or None per object")
        self.prior_digest = _homogeneous_prior_digest(rows)
        groups = defaultdict(list)
        self._guides = []
        for i, r in enumerate(rows):
            _check_row(r, self.object_ids[i], spectra.z[i])
            try:
                guide = Guide(r["guide_mean"], r["guide_covariance"])
            except (KeyError, ValueError, TypeError, np.linalg.LinAlgError):
                guide = None
            self._guides.append(guide)
            groups[r["lc_nodes"].shape[1], r["target_nodes"].shape[1]].append(i)
        self.blocks = []
        self._rows = []
        self._roots = []
        for indices in groups.values():
            for begin in range(0, len(indices), chunk):
                group = np.asarray(indices[begin : begin + chunk])
                subset = [rows[i] for i in group]
                selected = [selection[i] for i in group]
                self.blocks.append(
                    (
                        spectra.take(group).arrays(),
                        _block(subset, selected, "lc_nodes", "light_curve"),
                        _block(subset, selected, "target_nodes", "targeting"),
                    )
                )
                self._rows.append(group)
                self._roots.append(np.stack([r["ancestor"] for r in subset]))
        self._order = np.argsort(np.concatenate(self._rows))

    def per_object(self, p):
        """Log likelihood and node ESS in input order. Use audit for parent ESS."""
        return tuple(v[self._order] for v in super().per_object(p))

    def audit(self, p):
        """Recompute both integration diagnostics at the actual trial population.

        The two arms are split independently. Effective counts use weights of
        SMC parents, not weights of their descendants.
        """
        n = len(self.object_ids)
        stats = np.empty((n, 2, 3))
        for (arr, up, down), group, anc in zip(self.blocks, self._rows, self._roots):
            m, C, *_ = population_moments(p, arr)
            inv = np.linalg.inv(C)
            for side, (q, w) in enumerate((up, down)):
                e = np.asarray(q) - m[:, :, None]
                mass = (np.asarray(w) - 0.5 * (e * (inv @ e)).sum(axis=1)).reshape(
                    len(group), 2, -1
                )
                for k, i in enumerate(group):
                    stats[i, side] = diagnostics(mass[k], None if side else anc[k])
        flagged = np.array([[not reliable(v) for v in row] for row in stats])
        return dict(
            object_id=self.object_ids.copy(),
            lc_stats=stats[:, 0],
            target_stats=stats[:, 1],
            lc_flagged=flagged[:, 0],
            target_flagged=flagged[:, 1],
            flagged=flagged.any(axis=1),
            integration_ok=not flagged.any(),
        )

    def review(self, result):
        """Review final support, leverage and numerical sensitivity without changing the fit."""
        p = result["p"]
        arr = self.spectra.arrays()
        mean, cov, *_ = population_moments(p, arr)
        overlap = np.full(len(self.object_ids), np.nan)
        known = np.flatnonzero([g is not None for g in self._guides])
        if len(known):
            guides = [self._guides[i] for i in known]
            try:
                overlap[known] = guide_overlap(
                    mean[known], cov[known],
                    np.stack([g.mean for g in guides]),
                    np.stack([g.covariance for g in guides]),
                )
            except np.linalg.LinAlgError:
                # A single bad factorization should not invalidate other rows.
                for i, guide in zip(known, guides, strict=True):
                    try:
                        overlap[i] = guide_overlap(mean[i], cov[i], guide.mean, guide.covariance)
                    except np.linalg.LinAlgError:
                        continue
        missing = ~np.isfinite(overlap)
        poor_overlap = overlap < .50

        influence = diagnose_influence(
            p, arr, ((i, up, down) for i, (_, up, down) in zip(self._rows, self.blocks))
        )
        sigma = influence["omega_sigma"]
        valid = influence["influence_valid"]
        deletion = influence["omega_delete"]
        error = influence["lc_omega_error"] + influence["target_omega_error"]
        high_influence = np.zeros(len(self.object_ids), dtype=bool)
        numerical_risk = high_influence.copy()
        if valid:
            # Review thresholds in Omega_m units. These do not enter the
            # likelihood or remove data. High leverage can be physical.
            high_influence = abs(deletion) > min(.05, .2 * sigma)
            numerical_risk = error > min(.01, .05 * sigma)
        optimizer_ok = (
            result.get("agree", 0) >= 2
            and result["starts"][result["best"]]["converged"]
        )

        def warn_rows(mask, message):
            if mask.any():
                ids = self.object_ids[mask]
                preview = ", ".join(map(str, ids[:8]))
                suffix = ", ..." if len(ids) > 8 else ""
                warnings.warn(
                    f"{message} for {len(ids)} AGNs (IDs {preview}{suffix}).",
                    RuntimeWarning,
                )

        warn_rows(poor_overlap, "Population guide overlap BC < 0.50")
        warn_rows(missing, "Population guide history unavailable or overlap could not be computed")
        warn_rows(high_influence, "High Omega_m deletion influence (review leverage)")
        warn_rows(numerical_risk, "Large Omega_m integration stream sensitivity")
        all_rows = np.ones(len(self.object_ids), dtype=bool)
        if not valid:
            warn_rows(all_rows, f"Population influence unavailable: {influence['influence_note']}")
        if not optimizer_ok:
            warn_rows(all_rows, "Population optimizer starts disagree or winning start did not converge")

        review_flagged = result["flagged"] | missing | poor_overlap | high_influence | numerical_risk
        return dict(
            **influence,
            guide_overlap=overlap,
            guide_unknown=missing,
            guide_flagged=poor_overlap,
            high_influence=high_influence,
            numerical_risk=numerical_risk,
            optimizer_ok=optimizer_ok,
            review_flagged=review_flagged,
            provisional=bool(review_flagged.any() or not valid or not optimizer_ok),
        )

    def fit(self, starts, tolerance=1.0e-3):
        result = super().fit(starts, tolerance)
        result["prior_digest"] = self.prior_digest
        result.update(self.audit(result["p"]))
        if not result["integration_ok"]:
            warnings.warn(
                f"Unresolved final integration for {result['flagged'].sum()} of "
                f"{len(self.object_ids)} AGNs ({result['lc_flagged'].sum()} LC, "
                f"{result['target_flagged'].sum()} targeting). Reintegrate flagged rows and refit.",
                RuntimeWarning,
            )
        result.update(self.review(result))
        return result


def fit_samples(
    spectra,
    object_ids,
    rows,
    starts,
    *,
    samples=None,
    plate=None,
    survey=None,
    draws=96,
    seed=50637,
    standalone=None,
    reference_pivots=None,
):
    """Run the uncut sample and named cuts on a single parent catalogue.

    Pass a mapping from label to ordered sequence of Cut instances. Compute
    the five training populations just once. Preserve IDs, calibration records,
    all optimizer solutions and final numerical checks. A provisional training
    integral also makes every sample using that fold provisional.

    Pass the standalone object fits keyed by AGN ID for Hubble plots. Their
    diagnostics are evaluated at each fitted colour law. Fitting the population
    does not require these tables and does not depend on them. With standalone
    tables, report the population at the equal sample-average physical posterior
    means of magnitude-equivalent RMS amplitude and rest-frame timescale.
    Optional reference_pivots=(sigma_mag, T_rest_days)
    uses the same reporting coordinates across paired samples. Native p, EIV
    nodes, optimizer starts and bounds retain their original coordinates.
    """
    from . import quality_cuts as qc

    ids = np.asarray(object_ids)
    n = len(ids)
    masks = {"all": np.ones(n, dtype=bool)}
    samples = {k: tuple(v) for k, v in (samples or {}).items()}
    for key, cuts in samples.items():
        if not key or key == "all" or not cuts or any(len(t.passed) != n for t in cuts):
            raise ValueError(
                "Give each cut sample a unique name and a pass label for every parent"
            )
        qc._check_order(t.kind for t in cuts)
        masks[key] = qc.keep_all(cuts)
        if not np.any(masks[key]):
            raise ValueError(f"{key}: no retained AGNs")

    def solve(mask, selection=None):
        at = np.flatnonzero(mask)
        obj = IndependentPopulationFit(
            spectra.take(at), ids[at], [rows[i] for i in at], selection=selection
        )
        result = obj.fit(starts)
        if result["agree"] < 2 or not result["starts"][result["best"]]["converged"]:
            raise ArithmeticError(
                "Hubble optimizations disagree or the winning start did not converge"
            )
        return result

    prior_digest = _homogeneous_prior_digest(rows)
    result = {"fits": {}, "training": [], "gates": {}, "keep": masks, "prior_digest": prior_digest}
    if samples:
        if np.shape(plate) != (n,) or np.shape(survey) != (n,):
            raise ValueError(
                "Provide plate and survey for all parent AGNs, including failures"
            )
        fold = qc.plate_folds(plate)
        if len(np.unique(fold)) != qc.FOLDS:
            raise ValueError("Missing plate folds")
        x = qc.design(spectra.z, spectra.m2500, [r["nobs"] for r in rows], survey)
        if not np.isfinite(x).all():
            raise ValueError("Invalid cut design")
        result.update(fold=fold, design=x, seed=seed, draws=draws)
    if standalone is not None:
        for oid, row in zip(ids, rows, strict=True):
            digest = str(row.get("design_digest", ""))
            prediction = standalone[int(oid)]
            if stored_prior_digest(prediction, INDEPENDENT) != prior_digest:
                raise ValueError(f"Prediction and EIV priors differ for AGN {oid}")
            if not digest or digest != str(prediction.get("design_digest", "")):
                raise ValueError(f"Prediction and EIV designs differ for AGN {oid}")
    if reference_pivots is not None and standalone is None:
        raise ValueError("Reporting pivots require standalone prediction tables")

    def predict(fit, sample_spectra):
        audit = prediction_audit(fit, standalone, spectra=sample_spectra,
                                 reference_pivots=reference_pivots)
        fit.update(p_centered=audit["p_centered"], reporting_pivots=audit["pivots"],
                   reporting_pivot_units=audit["pivot_units"])
        return audit

    result["fits"]["all"] = solve(masks["all"])
    if standalone is not None:
        result["predictions"] = {
            "all": predict(result["fits"]["all"], spectra)
        }
    if not samples:
        return result
    projections = []
    for f in range(qc.FOLDS):
        train = solve(fold != f)
        result["training"].append(train)
        projections.append(
            training_draws(
                train["p"],
                spectra,
                ids,
                rows,
                np.random.default_rng([seed, f]),
                draws=draws,
            )
        )
    calibrated = all(t["integration_ok"] for t in result["training"])
    training_provisional = any(t.get("provisional", not t["integration_ok"]) for t in result["training"])
    for name, cuts in samples.items():
        gates = qc.fit_gates(cuts, x, projections, fold)
        result["gates"][name] = gates
        retained = masks[name]
        selection = [
            Selection(tuple(gates[fold[i]]), x[i]) for i in np.flatnonzero(retained)
        ]
        fit = solve(retained, selection)
        fit.update(own_integration_ok=fit["integration_ok"], training_ok=calibrated)
        fit["integration_ok"] &= calibrated
        fit.update(training_provisional=training_provisional,
                   provisional=fit.get("provisional", not fit["integration_ok"]) or training_provisional)
        result["fits"][name] = fit
        if standalone is not None:
            result["predictions"][name] = predict(fit, spectra.take(np.flatnonzero(retained)))
    return result


def refinement_checks(runs, spectra, object_ids):
    """Collect numerical failures across all fits and training folds.

    Include the target in every sample that uses the object. Leverage alone
    warrants scientific review, not a change to its numerical integration.
    """
    ids = np.asarray(object_ids)
    if len(spectra.z) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected the whole parent sample in spectral order")
    flagged = set()
    refresh = set()
    for fit in [*runs["fits"].values(), *runs["training"]]:
        flagged.update(fit["object_id"][fit["flagged"]])
        # Older summaries have only the original integration audit.
        for key in ("guide_flagged", "guide_unknown", "numerical_risk"):
            if key in fit:
                refresh.update(fit["object_id"][fit[key]])
    flagged.update(refresh)
    out = defaultdict(list)

    def include(fit, indices, selection=None):
        if not np.array_equal(ids[indices], fit["object_id"]):
            raise ValueError("Parent order disagrees with the fitted sample")
        chosen = np.array([i for i in indices if ids[i] in flagged], dtype=int)
        if not len(chosen):
            return
        checks = population_checks(
            spectra.take(chosen),
            [fit["p"]],
            selection=None if selection is None else [selection(k) for k in chosen],
        )
        for k, item in zip(chosen, checks, strict=True):
            if ids[k] in refresh:
                # Do not reuse a suspect numerator during a targeting replay.
                item = tuple(Check(c.population, c.log_pass, refresh_lc=True) for c in item)
            out[int(ids[k])].extend(item)

    for name, fit in runs["fits"].items():

        def selection(i):
            return Selection(
                tuple(runs["gates"][name][runs["fold"][i]]), runs["design"][i]
            )

        include(
            fit,
            np.flatnonzero(runs["keep"][name]),
            None if name == "all" else selection,
        )
    for f, tr in enumerate(runs["training"]):
        include(tr, np.flatnonzero(runs["fold"] != f))
    return {k: tuple(v) for k, v in out.items()}


def prediction_audit(
    fit, standalone, *, spectra=None,
    reference_pivots=None,
):
    """Check distances actually reported at the fitted colour law.

    A standalone prediction uses the two light-curve streams with the
    measurement prior, never the EIV posterior or the Hubble magnitude.
    Supply a mapping from AGN ID to standalone fit or refined table.
    The sample physical pivots average per-AGN posterior means, including
    flagged rows. Pass fixed reference_pivots for paired comparisons.
    Native term and stream_terms remain available for archived consumers;
    residual and reported population use the translated reporting chart.
    """
    from .conditional_population import prediction_log_prior, prediction_residual
    from qvc.light_curve.two_drw.reference import DIRECT_REFERENCE
    from .prediction_pivots import NATIVE_PIVOTS, report_prediction
    from scipy.special import softmax

    pars, ids = fit["p"], np.asarray(fit["object_id"])
    stamp = _homogeneous_prior_digest(standalone[int(oid)] for oid in ids)
    if stamp != stored_prior_digest(fit, INDEPENDENT):
        raise ValueError("Standalone prediction prior differs from the Hubble fit prior")
    stats = np.empty((len(ids), 3))
    halves = np.empty((len(ids), 2))
    term = np.empty(len(ids))
    variance = np.empty(len(ids))
    physical_means = np.empty((len(ids), 2))
    log_means = np.empty((len(ids), 2))
    for i, oid in enumerate(ids):
        r = standalone[int(oid)]
        if (
            str(r["model"]) != INDEPENDENT
            or str(r["schema"]) != "qvc.two-drw.v1"
            or int(r["object_id"]) != oid
        ):
            raise ValueError(f"Unmatched standalone prediction for {oid}")
        a = np.asarray(r["lc_nodes"], float)
        j = np.asarray(r["log_jeffreys"], float)
        if a.ndim != 3 or a.shape[0] != 2 or a.shape[2] != 4 or j.shape != a.shape[:2]:
            raise ValueError(f"Invalid standalone nodes for {oid}")
        s, t, u, m = np.moveaxis(a, -1, 0)
        w = m + prediction_log_prior(pars, t, u, j)
        if not np.isfinite(a).all() or not np.isfinite(w).all():
            raise ValueError(f"Nonfinite standalone nodes for {oid}")
        stats[i] = diagnostics(w, r["ancestor"])
        v = pars[2] * s + pars[3] * t
        halves[i] = (softmax(w, axis=1) * v).sum(axis=1)
        prob = softmax(w)
        log_means[i] = (np.sum(prob * s), np.sum(prob * t))
        physical_means[i] = NATIVE_PIVOTS * np.array(
            [np.sum(prob * np.power(10., s)), np.sum(prob * np.power(10., t))]
        )
        term[i] = np.sum(prob * v)
        variance[i] = np.sum(prob * (v - term[i]) ** 2)
    flagged = np.array([not reliable(row) for row in stats], dtype=bool)
    if flagged.any():
        warnings.warn(
            f"Unresolved direct predictions for {sum(flagged)} of {len(ids)} AGNs. "
            "Refine the standalone integrals independently of the Hubble likelihood.",
            RuntimeWarning,
        )
    split = np.ptp(halves, axis=1)
    out = dict(
        object_id=ids.copy(),
        stats=stats,
        stream_terms=halves,
        split_mag=split,
        term=term,
        variance=variance,
        flagged=flagged,
        integration_ok=not flagged.any(),
        prior="jeffreys_tau_population",
        direct_reference=DIRECT_REFERENCE,
        prior_digest=stamp,
    )
    out.update(report_prediction(pars, physical_means, log_means, halves,
                                 reference_pivots=reference_pivots))
    if spectra is not None:
        if len(spectra.z) != len(ids):
            raise ValueError("Need aligned spectra for the direct prediction")
        residual, total = prediction_residual(
            out["p_centered"], spectra, {**out, "term": out["centered_term"]}
        )
        out["residual"] = residual
        if not np.all(np.isfinite(total) & (total > 0)):
            raise ValueError("Invalid total prediction uncertainty")
        # A split in a posterior mean can be large even if normalizers agree.
        # This is an extra request for precision, never a mask on objects.
        drift = (split > 0.2) | (split > 0.10 * np.sqrt(total))
        out.update(large_split=drift, total_variance=total)
        if np.any(drift & ~flagged):
            warnings.warn(
                f"Large distance split in {sum(drift & ~flagged)} additional AGNs. "
                "Refine their standalone integrals.",
                RuntimeWarning,
            )
        out["integration_ok"] &= not drift.any()
        out["flagged"] = flagged | drift
    return out
