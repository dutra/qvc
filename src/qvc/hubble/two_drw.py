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
from qvc.light_curve.two_drw.integration import Check, Guide
from qvc.light_curve.two_drw.priors import INDEPENDENT, prior
from .conditional_population import ConditionalPopulationFit, population_moments
from .quality_cuts import log_selection, stratified_draws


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
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            _check_row(r, self.object_ids[i], spectra.z[i])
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

    def fit(self, starts, tolerance=1.0e-3):
        result = super().fit(starts, tolerance)
        result.update(self.audit(result["p"]))
        if not result["integration_ok"]:
            warnings.warn(
                f"Unresolved final integration for {result['flagged'].sum()} of "
                f"{len(self.object_ids)} AGNs ({result['lc_flagged'].sum()} LC, "
                f"{result['target_flagged'].sum()} targeting). Reintegrate flagged rows and refit.",
                RuntimeWarning,
            )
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
):
    """Run the uncut sample and named cuts on a single parent catalogue.

    Pass a mapping from label to ordered sequence of Cut instances. Compute
    the five training populations just once. Preserve IDs, calibration records,
    all optimizer solutions and final numerical checks. A provisional training
    integral also makes every sample using that fold provisional.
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

    result = {"fits": {}, "training": [], "gates": {}, "keep": masks}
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
    result["fits"]["all"] = solve(masks["all"])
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
        result["fits"][name] = fit
    return result
