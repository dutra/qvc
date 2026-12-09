"""Corrected per-band variability metrics for cleaned light curves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.stats import chi2


DEFAULT_BANDS = ("u", "g", "r", "i", "z", "y")


@dataclass(frozen=True)
class BinnedChiSquaredResult:
    """Binned chi-squared summary for one band."""

    chi_sq_red: float
    chi_sq: float
    n_valid_bins: int
    bin_means: np.ndarray
    bin_errors: np.ndarray


def gap_aligned_bins(times, bin_width=365.0, gap_threshold=180.0):
    """Build annual bins, restarting after the first large seasonal gap.

    The bins of the first cluster start half a bin before its first epoch and
    those after the first gap larger than ``gap_threshold`` half a bin before
    the first epoch after it. If that restart edge would fall at or before the
    last epoch of the first cluster (a gap shorter than half a bin), it is put
    at the middle of the gap instead, so that the edges always increase and
    no epoch of the first cluster moves into the next bin. Otherwise the edges
    are unchanged.
    """

    times = np.sort(np.asarray(times, dtype=float))
    if len(times) == 0:
        return np.asarray([0.0, float(bin_width)], dtype=float)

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
        if start_time <= first_cluster_end:
            start_time = 0.5 * (first_cluster_end + times[large_gaps[0] + 1])
    else:
        start_time = times[0] - bin_width / 2.0

    while start_time <= times[-1] + bin_width:
        bin_edges.append(start_time)
        start_time += bin_width

    return np.asarray(bin_edges, dtype=float)


def compute_binned_chi_squared(times, mags, mag_errs, bin_edges):
    """Compute corrected raw/reduced chi-squared for one binned light curve."""

    times = np.asarray(times, dtype=float)
    mags = np.asarray(mags, dtype=float)
    mag_errs = np.asarray(mag_errs, dtype=float)
    bin_edges = np.asarray(bin_edges, dtype=float)

    if len(times) == 0:
        return BinnedChiSquaredResult(np.nan, np.nan, 0, np.asarray([]), np.asarray([]))

    good = np.isfinite(times) & np.isfinite(mags) & np.isfinite(mag_errs) & (mag_errs > 0)
    times = times[good]
    mags = mags[good]
    mag_errs = mag_errs[good]

    if len(times) == 0 or len(bin_edges) < 2:
        return BinnedChiSquaredResult(np.nan, np.nan, 0, np.asarray([]), np.asarray([]))

    bin_indices = np.digitize(times, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, len(bin_edges) - 2)

    n_bins = len(bin_edges) - 1
    bin_means = np.full(n_bins, np.nan)
    bin_errors = np.full(n_bins, np.nan)

    for idx in range(n_bins):
        mask = bin_indices == idx
        if np.sum(mask) == 0:
            continue
        weights = 1.0 / np.square(mag_errs[mask])
        weights_sum = np.sum(weights)
        if weights_sum <= 0:
            continue
        bin_means[idx] = np.sum(mags[mask] * weights) / weights_sum
        bin_errors[idx] = np.sqrt(1.0 / weights_sum)

    valid_bins = np.isfinite(bin_means) & np.isfinite(bin_errors) & (bin_errors > 0)
    n_valid_bins = int(np.sum(valid_bins))
    if n_valid_bins < 2:
        return BinnedChiSquaredResult(np.nan, np.nan, n_valid_bins, bin_means, bin_errors)

    weighted_mean = np.average(bin_means[valid_bins], weights=1.0 / np.square(bin_errors[valid_bins]))
    chi_sq = float(np.sum(np.square((bin_means[valid_bins] - weighted_mean) / bin_errors[valid_bins])))
    dof = n_valid_bins - 1
    chi_sq_red = chi_sq / dof
    return BinnedChiSquaredResult(chi_sq_red, chi_sq, n_valid_bins, bin_means, bin_errors)


def reconstruct_cleaned_by_band(lc):
    """Reconstruct per-band arrays from a cleaned `make_lc` payload."""

    times_rel, band_idx = lc["X"]
    times = np.asarray(times_rel, dtype=float) + float(lc["time0"])
    mags = np.asarray(lc["y"], dtype=float)
    errs = np.asarray(lc["yerr"], dtype=float)
    band_idx = np.asarray(band_idx)
    bands = list(lc["bands"])

    times_dict = {}
    mags_dict = {}
    errs_dict = {}
    for index, band in enumerate(bands):
        mask = band_idx == index
        times_dict[band] = times[mask]
        mags_dict[band] = mags[mask]
        errs_dict[band] = errs[mask]
    return times_dict, mags_dict, errs_dict


def compute_variability_metrics_for_bands(times_by_band, mags_by_band, errs_by_band, *, bands=None):
    """Compute corrected per-band variability metrics."""

    if bands is None:
        ordered = []
        seen = set()
        for band in list(DEFAULT_BANDS) + list(times_by_band.keys()):
            if band in seen:
                continue
            seen.add(band)
            ordered.append(band)
        bands = ordered

    metrics = {}
    for band in bands:
        times = np.asarray(times_by_band.get(band, []), dtype=float)
        mags = np.asarray(mags_by_band.get(band, []), dtype=float)
        errs = np.asarray(errs_by_band.get(band, []), dtype=float)

        good = np.isfinite(times) & np.isfinite(mags) & np.isfinite(errs) & (errs > 0)
        times = times[good]
        mags = mags[good]
        errs = errs[good]

        metrics[f"variability_n_points_{band}"] = int(len(times))
        metrics[f"variability_n_valid_bins_{band}"] = 0
        metrics[f"variability_dof_{band}"] = np.nan
        metrics[f"variability_chi_sq_{band}"] = np.nan
        metrics[f"variability_chi_sq_red_{band}"] = np.nan
        metrics[f"variability_pvalue_{band}"] = np.nan
        metrics[f"variability_neg_log10_pvalue_{band}"] = np.nan

        if len(times) < 2:
            continue

        chi_sq_result = compute_binned_chi_squared(times, mags, errs, gap_aligned_bins(times))
        dof = chi_sq_result.n_valid_bins - 1
        metrics[f"variability_n_valid_bins_{band}"] = int(chi_sq_result.n_valid_bins)
        if dof < 1 or not np.isfinite(chi_sq_result.chi_sq) or not np.isfinite(chi_sq_result.chi_sq_red):
            continue

        pvalue = float(chi2.sf(chi_sq_result.chi_sq, dof))
        metrics[f"variability_dof_{band}"] = float(dof)
        metrics[f"variability_chi_sq_{band}"] = float(chi_sq_result.chi_sq)
        metrics[f"variability_chi_sq_red_{band}"] = float(chi_sq_result.chi_sq_red)
        metrics[f"variability_pvalue_{band}"] = pvalue
        if np.isfinite(pvalue) and pvalue > 0.0:
            metrics[f"variability_neg_log10_pvalue_{band}"] = float(-np.log10(pvalue))

    return metrics


def compute_variability_metrics_for_cleaned_lc(lc):
    """Compute corrected per-band variability metrics from a cleaned light-curve payload."""

    times_by_band, mags_by_band, errs_by_band = reconstruct_cleaned_by_band(lc)
    return compute_variability_metrics_for_bands(
        times_by_band,
        mags_by_band,
        errs_by_band,
        bands=list(lc.get("bands", [])),
    )


def _extract_numbered_series(row: Mapping[str, object], prefix: str):
    values = []
    index = 0
    while True:
        key = f"{prefix}_{index}"
        if key not in row:
            break
        value = row.get(key)
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(np.nan)
        index += 1
    return np.asarray(values, dtype=float)


def _normalize_bands_value(value):
    if value is None:
        return []
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        txt = value.strip()
        if not txt:
            return []
        if "," in txt:
            return [part.strip() for part in txt.split(",") if part.strip()]
        return [txt] if len(txt) > 1 and txt not in DEFAULT_BANDS else [txt] if txt else []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def infer_bands_from_flat_row(row):
    """Infer available band labels from a flattened row."""

    bands = []
    seen = set()
    for band in _normalize_bands_value(row.get("bands")):
        if band and band not in seen:
            seen.add(band)
            bands.append(band)
    for band in DEFAULT_BANDS:
        if any(f"{prefix}_{band}_" in key for prefix in ("times", "mags", "magerrs") for key in row.keys()):
            if band not in seen:
                seen.add(band)
                bands.append(band)
    return bands


def compute_variability_metrics_for_flat_row(row, *, bands=None):
    """Compute per-band variability metrics from flattened row columns when available."""

    if bands is None:
        bands = infer_bands_from_flat_row(row)

    times_by_band = {}
    mags_by_band = {}
    errs_by_band = {}
    for band in bands:
        times_by_band[band] = _extract_numbered_series(row, f"times_{band}")
        mags_by_band[band] = _extract_numbered_series(row, f"mags_{band}")
        errs_by_band[band] = _extract_numbered_series(row, f"magerrs_{band}")

    return compute_variability_metrics_for_bands(
        times_by_band,
        mags_by_band,
        errs_by_band,
        bands=bands,
    )


# ---------------------------------------------------------------------------
# Gate statistic on a chosen set of surveys (e.g. G_S: SDSS g epochs only)
# ---------------------------------------------------------------------------
GATE_CLIP_HALF_WINDOW_DAYS = 30.0
GATE_CLIP_MIN_NEIGHBORS = 8
GATE_CLIP_THRESHOLD = 3.0


@dataclass(frozen=True)
class GateStatisticResult:
    """Binned reduced chi-squared of one band on the selected epochs.

    ``G`` is NaN when fewer than two bins hold epochs. ``times``, ``mags`` and
    ``errs`` are the epochs that entered the statistic (time ordered, after the
    outlier clip); the selection-probability tables use exactly these.
    """

    G: float
    chi_sq: float
    n_raw: int
    n_clipped: int
    n_used: int
    n_bins: int
    dof: int
    median_mag: float
    times: np.ndarray
    mags: np.ndarray
    errs: np.ndarray


def gate_epochs(times, mags, errs, *, clip=True, half_window_days=GATE_CLIP_HALF_WINDOW_DAYS,
                min_neighbors=GATE_CLIP_MIN_NEIGHBORS, threshold=GATE_CLIP_THRESHOLD):
    """Epochs entering the gate statistic: finite time, magnitude and error with error > 0, time ordered (stable),
    then (``clip=True``) without the isolated outliers of
    :func:`qvc.light_curve.multiband_generate_lc.rolling_photometric_outlier_mask` computed on these epochs alone.

    Returns (times, mags, errs, n_raw, n_clipped), n_raw counting the valid epochs before the clip.
    """
    t = np.asarray(times, dtype=float)
    m = np.asarray(mags, dtype=float)
    e = np.asarray(errs, dtype=float)
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
    t, m, e = t[ok], m[ok], e[ok]
    order = np.argsort(t, kind="mergesort")
    t, m, e = t[order], m[order], e[order]
    n_raw = int(t.size)
    if not clip or t.size == 0:
        return t, m, e, n_raw, 0
    from qvc.light_curve.multiband_generate_lc import rolling_photometric_outlier_mask

    rej = rolling_photometric_outlier_mask(
        t, m, e, half_window_days=half_window_days, min_neighbors=min_neighbors, threshold=threshold
    )
    return t[~rej], m[~rej], e[~rej], n_raw, int(rej.sum())


def gate_statistic(times, mags, errs, *, clip=True, bin_width=365.0, gap_threshold=180.0, **clip_kwargs):
    """Gate statistic of one band: :func:`compute_binned_chi_squared` on :func:`gap_aligned_bins` of the epochs of
    :func:`gate_epochs`, as a reduced chi-squared (chi^2 / (n_bins - 1)).

    The caller chooses the epochs (band, surveys); see :func:`gate_statistic_from_table` for a light-curve table.
    """
    t, m, e, n_raw, n_clip = gate_epochs(times, mags, errs, clip=clip, **clip_kwargs)
    med = float(np.median(m)) if t.size else np.nan
    G, chi_sq, n_bins = np.nan, np.nan, 0
    if t.size >= 2:
        r = compute_binned_chi_squared(t, m, e, gap_aligned_bins(t, bin_width=bin_width, gap_threshold=gap_threshold))
        G, chi_sq, n_bins = float(r.chi_sq_red), float(r.chi_sq), int(r.n_valid_bins)
    return GateStatisticResult(
        G=G, chi_sq=chi_sq, n_raw=n_raw, n_clipped=n_clip, n_used=int(t.size), n_bins=n_bins,
        dof=max(n_bins - 1, 0), median_mag=med, times=t, mags=m, errs=e,
    )


def select_epochs(table, *, band="g", surveys=None, band_col="band", survey_col="survey"):
    """Rows of a light-curve table in ``band`` (None: any band) and, if ``surveys`` is given, in those surveys
    (case-insensitive names, e.g. ``("sdss",)`` for the SDSS-only statistic G_S)."""
    mask = np.ones(len(table), dtype=bool)
    if band is not None:
        mask &= np.asarray(table[band_col]).astype(str) == str(band)
    if surveys is not None:
        if isinstance(surveys, str):
            surveys = (surveys,)
        wanted = {str(s).strip().lower() for s in surveys}
        mask &= np.isin(np.char.lower(np.asarray(table[survey_col]).astype(str)), sorted(wanted))
    return table[mask]


def gate_statistic_from_table(table, *, band="g", surveys=None, object_col="object_id", time_col="time",
                              mag_col="mag", err_col="magerr", band_col="band", survey_col="survey", clip=True,
                              **kwargs):
    """Per-object gate statistic of a long light-curve table (one row per epoch; the column names of
    :mod:`qvc.light_curve.multiband_generate_lc` by default: object_id, band, survey, time, mag, magerr).

    ``surveys=("sdss",)`` gives G_S, the SDSS-only statistic; ``surveys=None`` uses every survey in ``band``.
    Returns {object_id (str): :class:`GateStatisticResult`} for the objects with at least one selected row.
    """
    sub = select_epochs(table, band=band, surveys=surveys, band_col=band_col, survey_col=survey_col)
    ids = np.asarray(sub[object_col]).astype(str)
    t = np.asarray(sub[time_col], dtype=float)
    m = np.asarray(sub[mag_col], dtype=float)
    e = np.asarray(sub[err_col], dtype=float)
    order = np.argsort(ids, kind="mergesort")
    ids, t, m, e = ids[order], t[order], m[order], e[order]
    uniq, start = np.unique(ids, return_index=True)
    stop = np.append(start[1:], ids.size)
    return {
        oid: gate_statistic(t[a:b], m[a:b], e[a:b], clip=clip, **kwargs) for oid, a, b in zip(uniq, start, stop)
    }
