"""gap_aligned_bins: restart edge after a first large gap shorter than half a bin."""

import numpy as np
import pytest

from qvc.light_curve.variability_metrics import (
    compute_variability_metrics_for_bands,
    gap_aligned_bins,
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
