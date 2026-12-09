"""Gate statistic on a chosen set of surveys (G_S) and the gap_aligned_bins edge fix."""

import numpy as np
import pandas as pd
import pytest

from qvc.light_curve.multiband_generate_lc import rolling_photometric_outlier_mask
from qvc.light_curve.variability_metrics import (
    compute_binned_chi_squared,
    compute_variability_metrics_for_bands,
    gap_aligned_bins,
    gate_statistic,
    gate_statistic_from_table,
)


def _gap_aligned_bins_before_fix(times, bin_width=365.0, gap_threshold=180.0):
    """The function as it was before the edge fix (reference for the unchanged cases)."""
    times = np.sort(np.asarray(times, dtype=float))
    gaps = np.diff(times)
    large_gaps = np.where(gaps > gap_threshold)[0]
    bin_edges = []
    if len(large_gaps) > 0:
        first_cluster_end = times[large_gaps[0]]
        start_time = times[0] - bin_width / 2.0
        while start_time < first_cluster_end:
            bin_edges.append(start_time)
            start_time += bin_width
        start_time = times[large_gaps[0] + 1] - bin_width / 2.0
    else:
        start_time = times[0] - bin_width / 2.0
    while start_time <= times[-1] + bin_width:
        bin_edges.append(start_time)
        start_time += bin_width
    return np.asarray(bin_edges, dtype=float)


def _seasons(rng, n_seasons=6, per=8, start=51000.0, gap_years=None):
    t = []
    for k in range(n_seasons):
        t0 = start + 365.25 * k + (3650.0 if gap_years is not None and k >= gap_years else 0.0)
        t.append(t0 + np.sort(rng.uniform(0, 120, per)))
    return np.concatenate(t)


def test_gap_aligned_bins_non_monotonic_case_fixed():
    t = np.array([0.0, 50.0, 100.0, 183.0, 364.0, 400.0, 450.0])
    old = _gap_aligned_bins_before_fix(t)
    assert not np.all(np.diff(old) > 0)  # the latent bug
    edges = gap_aligned_bins(t)
    assert np.all(np.diff(edges) > 0)
    b = np.digitize(t, edges) - 1
    assert b[3] < b[4] == b[5] == b[6]  # no epoch of the first cluster moves past the gap, and vice versa
    m = compute_variability_metrics_for_bands({"g": t}, {"g": np.zeros(7) + 20.0}, {"g": np.full(7, 0.02)}, bands=["g"])
    assert m["variability_n_valid_bins_g"] == 3


def test_gap_aligned_bins_epoch_shift_case_fixed():
    # gap 182 d: the old restart edge (182 + 100 - 182.5 = 99.5) fell inside the first cluster
    t = np.array([0.0, 40.0, 100.0, 282.0, 300.0])
    edges = gap_aligned_bins(t)
    assert np.all(np.diff(edges) > 0)
    b = np.digitize(t, edges) - 1
    assert len(set(b[:3])) == 1 and b[3] == b[4] and b[3] > b[2]


@pytest.mark.parametrize("seed", range(20))
def test_gap_aligned_bins_unchanged_elsewhere(seed):
    rng = np.random.default_rng(seed)
    t = _seasons(rng, gap_years=int(rng.integers(1, 5)) if seed % 2 else None)
    assert np.array_equal(gap_aligned_bins(t), _gap_aligned_bins_before_fix(t))


def _lc(rng, n=60):
    t = _seasons(rng, per=n // 6)
    m = 20.0 + 0.2 * np.sin(t / 400.0) + 0.02 * rng.standard_normal(t.size)
    e = np.full(t.size, 0.02)
    return t, m, e


def test_gate_statistic_matches_existing_gate_without_clip():
    t, m, e = _lc(np.random.default_rng(1))
    r = gate_statistic(t, m, e, clip=False)
    ref = compute_binned_chi_squared(t, m, e, gap_aligned_bins(t))
    assert r.G == ref.chi_sq_red and r.n_bins == ref.n_valid_bins and r.dof == ref.n_valid_bins - 1
    met = compute_variability_metrics_for_bands({"g": t}, {"g": m}, {"g": e}, bands=["g"])
    assert r.G == met["variability_chi_sq_red_g"]


def test_gate_statistic_clip_and_invalid_epochs():
    rng = np.random.default_rng(2)
    t, m, e = _lc(rng, n=180)  # dense seasons: enough neighbors for the 30-day clip
    m = m.copy()
    m[5] += 1.5  # isolated outlier
    t2 = np.append(t, [t[3] + 1, t[4] + 1])
    m2 = np.append(m, [np.nan, 20.0])
    e2 = np.append(e, [0.02, 0.0])  # NaN magnitude and zero error drop out
    perm = rng.permutation(t2.size)  # input order does not matter
    r = gate_statistic(t2[perm], m2[perm], e2[perm])
    rej = rolling_photometric_outlier_mask(t, m, e)
    assert rej[5] and r.n_raw == t.size and r.n_clipped == int(rej.sum()) and r.n_used == t.size - rej.sum()
    ref = compute_binned_chi_squared(t[~rej], m[~rej], e[~rej], gap_aligned_bins(t[~rej]))
    assert r.G == ref.chi_sq_red
    assert np.all(np.diff(r.times) >= 0) and r.median_mag == np.median(m[~rej])


def test_gate_statistic_undefined_with_one_bin():
    r = gate_statistic([0.0, 10.0, 20.0], [20.0, 20.1, 20.0], [0.02] * 3)
    assert np.isnan(r.G) and r.n_bins == 1 and r.dof == 0
    r0 = gate_statistic([], [], [])
    assert np.isnan(r0.G) and r0.n_used == 0 and np.isnan(r0.median_mag)


def test_survey_selector_is_a_parameter():
    rng = np.random.default_rng(3)
    rows = []
    for oid in ("a", "b"):
        t, m, e = _lc(rng)
        rows.append(pd.DataFrame(dict(object_id=oid, band="g", survey="SDSS", time=t, mag=m, magerr=e)))
        tz = t.max() + 3000 + np.arange(30) * 5.0
        rows.append(pd.DataFrame(dict(object_id=oid, band="g", survey="ztf", time=tz, mag=20.5, magerr=0.03)))
        rows.append(pd.DataFrame(dict(object_id=oid, band="r", survey="sdss", time=t, mag=m + 0.3, magerr=e)))
    tab = pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=0)
    gs = gate_statistic_from_table(tab, band="g", surveys=("sdss",))
    allg = gate_statistic_from_table(tab, band="g", surveys=None)
    assert set(gs) == {"a", "b"}
    for oid in ("a", "b"):
        sub = tab[(tab.object_id == oid) & (tab.band == "g") & (tab.survey == "SDSS")]
        want = gate_statistic(sub.time.values, sub.mag.values, sub.magerr.values)
        assert gs[oid].G == want.G and gs[oid].n_used == want.n_used
        assert allg[oid].n_raw == gs[oid].n_raw + 30 and allg[oid].G != gs[oid].G
    assert gate_statistic_from_table(tab, band="g", surveys="ZTF")["a"].n_raw == 30
