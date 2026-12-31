import os
import numpy as np
import pandas as pd
import h5py
import warnings
from pathlib import Path
from scipy.stats import median_abs_deviation
from astropy.table import Table, join
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from tqdm import tqdm
from collections import OrderedDict
from qvc.hubble.hubble_utils import resolve_qvc_data_path
from qvc.light_curve.zero_point_flags import (
    DEFAULT_ZERO_POINT_FLAG_THRESHOLD,
    ZERO_POINT_UNCOVERED_WARN_FRACTION,
    flag_zero_point_epochs,
    validate_zero_point_cells,
)


lambda_pivot = {
    'u': 3543,  # SDSS u-band
    'g': 4770,  # SDSS g-band
    'r': 6231,  # SDSS r-band
    'i': 7625,  # SDSS i-band
    'z': 9134,  # SDSS z-band
    'y': 9633,  # PS1 y-band
}

filters = {"u": 0, "g": 1, "r": 2, "i": 3, "z": 4, "y": 5} # harcoded filter order for SDSS
bands = ['u', 'g', 'r', 'i', 'z']#, 'y']
#bands = ['g', 'r', 'i']
SURVEY_NAMES = ("sdss", "ps1", "ztf")
SEEING_SIDECARS = {
    "sdss": "data/S82/dr16s82_sdssSeeing.parquet",
    "ps1": "data/S82/dr16s82_ps1Seeing.parquet",
    "ztf": "data/S82/dr16s82_ztfSeeing.parquet",
}
STONE_FITS_RELATIVE_PATH = "data/Stone2021/TotalDat.fits"
STONE_S82_MAX_SEP_ARCSEC = 1.0
MACLEOD_DIR_RELATIVE_PATH = "data/MacLeod2010"
MACLEOD_BANDS = ("u", "g", "r", "i")
MACLEOD_S82_MAX_SEP_ARCSEC = 1.0
MACLEOD_LC_DIR_RELATIVE_PATH = "data/MacLeod2010/QSO_S82"
MACLEOD_LC_DB_RELATIVE_PATH = "data/MacLeod2010/DB_QSO_S82.dat"
MACLEOD_LC_CACHE_RELATIVE_PATH = "data/MacLeod2010/macleod_s82_sdssLC.parquet"
SDSS_SOURCES = ("dr16s82", "macleod")
MACLEOD_COLUMNS = [
    "SDR5ID",
    "ra",
    "dec",
    "redshift",
    "M_i",
    "mass_BH_Msun",
    "chi2_pdf",
    "log10_tau_days",
    "log10_sigma_mag_sqrt_yr",
    "log10_tau_lim_lo",
    "log10_tau_lim_hi",
    "log10_sig_lim_lo",
    "log10_sig_lim_hi",
    "edge_flag",
    "Plike",
    "Pnoise",
    "Pinf",
    "mu",
    "npts",
]


def rolling_photometric_outlier_mask(
    times,
    mags,
    magerrs,
    *,
    half_window_days=30.0,
    min_neighbors=8,
    threshold=3.0,
):
    """Return a mask for isolated photometric outliers in one band."""
    times = np.asarray(times, dtype=float)
    mags = np.asarray(mags, dtype=float)
    magerrs = np.asarray(magerrs, dtype=float)
    if not (times.shape == mags.shape == magerrs.shape):
        raise ValueError("times, mags, and magerrs must have matching shapes")
    if not np.isfinite(half_window_days) or half_window_days <= 0:
        raise ValueError("half_window_days must be positive")
    if min_neighbors < 1:
        raise ValueError("min_neighbors must be at least 1")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    rejected = np.zeros(times.shape, dtype=bool)
    for i in range(times.size):
        neighbors = (
            (np.arange(times.size) != i)
            & np.isfinite(times)
            & np.isfinite(mags)
            & np.isfinite(magerrs)
            & (magerrs > 0)
            & (np.abs(times - times[i]) <= half_window_days)
        )
        if np.count_nonzero(neighbors) < min_neighbors:
            continue
        if not (np.isfinite(times[i]) and np.isfinite(mags[i]) and magerrs[i] > 0):
            continue

        local = mags[neighbors]
        local_median = float(np.median(local))
        local_sigma = 1.4826 * float(median_abs_deviation(local))
        total_sigma = float(np.hypot(magerrs[i], local_sigma))
        if total_sigma > 0 and abs(mags[i] - local_median) > threshold * total_sigma:
            rejected[i] = True
    return rejected


def inverse_variance_weighted_mean(mags, magerrs):
    """Return the inverse-variance mean and its formal measurement error."""
    mags = np.asarray(mags, dtype=float)
    magerrs = np.asarray(magerrs, dtype=float)
    if mags.shape != magerrs.shape:
        raise ValueError("mags and magerrs must have matching shapes")
    valid = np.isfinite(mags) & np.isfinite(magerrs) & (magerrs > 0)
    if not np.any(valid):
        return np.nan, np.nan
    weights = np.square(1.0 / magerrs[valid])
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        return np.nan, np.nan
    mean = float(np.sum(weights * mags[valid]) / weight_sum)
    return mean, float(np.sqrt(1.0 / weight_sum))


def resolve_stone_s82_matches(
    stone_fits_path=None,
    s82_catalog_path=None,
    max_sep_arcsec=STONE_S82_MAX_SEP_ARCSEC,
):
    """Resolve Stone rows to S82 object IDs via nearest-neighbor sky matching."""
    if stone_fits_path is None:
        stone_fits_path = resolve_qvc_data_path(STONE_FITS_RELATIVE_PATH)
    else:
        stone_fits_path = str(stone_fits_path)

    if s82_catalog_path is None:
        s82_catalog_path = resolve_qvc_data_path("data/S82/Catalog.parquet")
    else:
        s82_catalog_path = str(s82_catalog_path)

    with fits.open(stone_fits_path) as hdul:
        stone_data = hdul[1].data
        stone_df = pd.DataFrame(
            {
                "stone_row_index": np.arange(len(stone_data), dtype=int),
                "stone_DBID": np.asarray(stone_data["DBID"]).astype("int64"),
                "stone_RA": np.asarray(stone_data["RA"]).astype("float64"),
                "stone_DEC": np.asarray(stone_data["DEC"]).astype("float64"),
            }
        )

    cat = pd.read_parquet(s82_catalog_path).reset_index()
    cat_lookup = cat.loc[:, ["objectId", "RA", "DEC"]].copy()
    cat_lookup["objectId"] = cat_lookup["objectId"].astype(str)

    stone_coords = SkyCoord(
        ra=stone_df["stone_RA"].to_numpy() * u.deg,
        dec=stone_df["stone_DEC"].to_numpy() * u.deg,
    )
    cat_coords = SkyCoord(
        ra=cat_lookup["RA"].to_numpy() * u.deg,
        dec=cat_lookup["DEC"].to_numpy() * u.deg,
    )

    idx, d2d, _ = stone_coords.match_to_catalog_sky(cat_coords)
    sep_arcsec = d2d.to(u.arcsec).value
    match_mask = d2d < (max_sep_arcsec * u.arcsec)

    matched = stone_df.loc[match_mask].copy()
    matched["object_id"] = cat_lookup["objectId"].to_numpy()[idx][match_mask]
    matched["match_sep_arcsec"] = sep_arcsec[match_mask]

    unmatched = stone_df.loc[~match_mask].copy()
    unmatched["match_sep_arcsec"] = sep_arcsec[~match_mask]
    if not unmatched.empty:
        details = ", ".join(
            f"{int(row.stone_DBID)} ({row.match_sep_arcsec:.3f} arcsec)"
            for row in unmatched.itertuples(index=False)
        )
        warnings.warn(
            f"Skipping {len(unmatched)} Stone rows without an S82 match within "
            f"{max_sep_arcsec:.3f} arcsec: {details}",
            stacklevel=2,
        )

    return matched.reset_index(drop=True), unmatched.reset_index(drop=True)


def resolve_stone_object_ids(
    stone_fits_path=None,
    s82_catalog_path=None,
    max_sep_arcsec=STONE_S82_MAX_SEP_ARCSEC,
):
    """Return matched S82 object IDs for the Stone sample in Stone row order."""
    matched, _ = resolve_stone_s82_matches(
        stone_fits_path=stone_fits_path,
        s82_catalog_path=s82_catalog_path,
        max_sep_arcsec=max_sep_arcsec,
    )
    return matched["object_id"].astype(str).tolist()


def read_macleod_band(band, macleod_dir=None):
    """Read one MacLeod DRW catalog band and apply the notebook's tau-error validity cut."""
    if macleod_dir is None:
        macleod_dir = resolve_qvc_data_path(MACLEOD_DIR_RELATIVE_PATH)
    path = os.path.join(str(macleod_dir), f"s82drw_{band}.dat")
    df = pd.read_csv(path, comment="#", sep=r"\s+", header=None)
    df.columns = MACLEOD_COLUMNS

    x_tau = pd.to_numeric(df["log10_tau_days"], errors="coerce").to_numpy(dtype=float)
    tau_lo = pd.to_numeric(df["log10_tau_lim_lo"], errors="coerce").to_numpy(dtype=float)
    tau_hi = pd.to_numeric(df["log10_tau_lim_hi"], errors="coerce").to_numpy(dtype=float)
    edge_flag = pd.to_numeric(df["edge_flag"], errors="coerce").to_numpy(dtype=float)
    xerr_low_tau = x_tau - tau_lo
    xerr_high_tau = tau_hi - x_tau
    valid_xerr_tau = (
        np.isfinite(xerr_low_tau)
        & np.isfinite(xerr_high_tau)
        & (xerr_low_tau >= 0.0)
        & (xerr_high_tau >= 0.0)
        & (tau_lo < tau_hi)
        & (tau_lo < x_tau)
        & (x_tau < tau_hi)
        & (edge_flag == 0)
    )
    valid_large_tau_hi = np.isfinite(xerr_high_tau) & np.isfinite(x_tau)
    df = df.loc[valid_xerr_tau & valid_large_tau_hi].copy()
    df["band"] = band
    return df


def resolve_macleod_s82_matches(
    bands=MACLEOD_BANDS,
    macleod_dir=None,
    s82_catalog_path=None,
    max_sep_arcsec=MACLEOD_S82_MAX_SEP_ARCSEC,
):
    """Resolve MacLeod rows to S82 object IDs via nearest-neighbor sky matching."""
    if macleod_dir is None:
        macleod_dir = resolve_qvc_data_path(MACLEOD_DIR_RELATIVE_PATH)
    else:
        macleod_dir = str(macleod_dir)

    if s82_catalog_path is None:
        s82_catalog_path = resolve_qvc_data_path("data/S82/Catalog.parquet")
    else:
        s82_catalog_path = str(s82_catalog_path)

    cat = pd.read_parquet(s82_catalog_path).reset_index()
    cat_lookup = cat.loc[:, ["objectId", "RA", "DEC"]].copy()
    cat_lookup["objectId"] = cat_lookup["objectId"].astype(str)
    cat_coords = SkyCoord(
        ra=cat_lookup["RA"].to_numpy() * u.deg,
        dec=cat_lookup["DEC"].to_numpy() * u.deg,
    )

    matched_frames = []
    unmatched_frames = []
    for band in bands:
        band_df = read_macleod_band(band, macleod_dir=macleod_dir)
        query = band_df.loc[:, ["SDR5ID", "ra", "dec"]].copy()
        coords = SkyCoord(ra=query["ra"].to_numpy() * u.deg, dec=query["dec"].to_numpy() * u.deg)
        idx, d2d, _ = coords.match_to_catalog_sky(cat_coords)
        sep_arcsec = d2d.to(u.arcsec).value
        match_mask = d2d < (max_sep_arcsec * u.arcsec)

        matched = query.loc[match_mask].copy()
        matched["band"] = band
        matched["object_id"] = cat_lookup["objectId"].to_numpy()[idx][match_mask]
        matched["match_sep_arcsec"] = sep_arcsec[match_mask]
        matched_frames.append(matched.reset_index(drop=True))

        unmatched = query.loc[~match_mask].copy()
        unmatched["band"] = band
        unmatched["match_sep_arcsec"] = sep_arcsec[~match_mask]
        unmatched_frames.append(unmatched.reset_index(drop=True))

    matched_all = pd.concat(matched_frames, ignore_index=True) if matched_frames else pd.DataFrame()
    unmatched_all = pd.concat(unmatched_frames, ignore_index=True) if unmatched_frames else pd.DataFrame()
    if not unmatched_all.empty:
        details = ", ".join(
            f"{row.band}:{int(row.SDR5ID)} ({row.match_sep_arcsec:.3f} arcsec)"
            for row in unmatched_all.itertuples(index=False)
        )
        warnings.warn(
            f"Skipping {len(unmatched_all)} MacLeod rows without an S82 match within "
            f"{max_sep_arcsec:.3f} arcsec: {details}",
            stacklevel=2,
        )
    return matched_all, unmatched_all


def resolve_macleod_object_ids(
    bands=MACLEOD_BANDS,
    macleod_dir=None,
    s82_catalog_path=None,
    max_sep_arcsec=MACLEOD_S82_MAX_SEP_ARCSEC,
):
    """Return matched S82 object IDs for the MacLeod sample, de-duplicated in first-seen order."""
    matched, _ = resolve_macleod_s82_matches(
        bands=bands,
        macleod_dir=macleod_dir,
        s82_catalog_path=s82_catalog_path,
        max_sep_arcsec=max_sep_arcsec,
    )
    if matched.empty:
        return []
    return matched["object_id"].astype(str).drop_duplicates(keep="first").tolist()

def cut_light_curve_restframe_window(lc_list, n_days=1800, same_length=False):
    """
    Applies a rest-frame time cut to a list of light curve objects.
    - Cuts to rest-frame window [0, n_days]
    - Optional: Keeps object only if final rest-frame time span >= n_days - min_n_days

    Parameters:
    - lc: dict with keys 'mags', 'magerrs', 'times' (per band), and 'z'
    - n_days: desired rest-frame duration
    - delta_n_days: tolerance margin

    Returns:
    - new_lc: same structure with data cut in time, or None if rejected
    """
    bands = ['u', 'g', 'r', 'i', 'z']
    max_cut_span = n_days
    new_lc_list = []

    for lc in lc_list:
        z = lc['z']
        obj_id = lc.get('object_id')

        # --- Get object-specific t0 from all bands ---
        t0_candidates = [
            np.min(lc['times'][band])
            for band in bands
            if band in lc['times'] and len(lc['times'][band]) > 0
        ]

        if not t0_candidates:
            print(f"Skipping {obj_id}: no valid times in any band")
            continue

        t0 = np.min(t0_candidates)
        new_mags = {}
        new_magerrs = {}
        new_times = {}
        new_surveys = {}
        cut_rest_times = []

        for band in bands:
            t_obs = np.asarray(lc['times'].get(band, []))
            m_band = np.asarray(lc['mags'].get(band, []))
            me_band = np.asarray(lc['magerrs'].get(band, []))
            survey_band = np.asarray(lc.get('surveys', {}).get(band, []))

            if len(t_obs) == 0:
                new_times[band] = []
                new_mags[band] = []
                new_magerrs[band] = []
                new_surveys[band] = []
                continue

            # Convert to rest-frame
            t_rest = (t_obs - t0) / (1 + z)
            mask = (t_rest >= 0) & (t_rest <= max_cut_span)

            new_times[band] = t_obs[mask]       # keep in observer frame
            new_mags[band] = m_band[mask]
            new_magerrs[band] = me_band[mask]
            new_surveys[band] = survey_band[mask] if survey_band.size else []
            cut_rest_times.append(t_rest[mask])

        # --- Final rest-frame span check ---
        cut_rest_flat = np.concatenate(cut_rest_times) if cut_rest_times else np.array([])
        if len(cut_rest_flat) == 0:
            print(f"Skipping {obj_id}: no data in rest-frame cut window")
            continue

        span_rf = np.max(cut_rest_flat) - np.min(cut_rest_flat)

        min_n_days = n_days * 0.9
        if same_length and span_rf < min_n_days:
            print(f"Skipping {obj_id}: span = {span_rf:.1f} < {min_n_days:.1f} rest-frame days")
            continue

        print(f"✅ Keeping {obj_id}: rest-frame span = {span_rf:.1f} days")
        
        mags_means = [np.nanmean(new_mags[band]) for band in new_mags.keys()]
        mags_stds = [np.nanstd(new_mags[band]) for band in new_mags.keys()]
        new_lc = lc.copy()
        new_lc.update({
            'object_id': obj_id,
            'z': z,
            'span_rf': span_rf,
            'mags': new_mags,
            'magerrs': new_magerrs,
            'surveys': new_surveys,
            'times': new_times,  # still in observer frame
            'mags_mean': mags_means,
            'mags_std': mags_stds,
        })
        new_lc_list.append(new_lc)
        
    return new_lc_list


def load_macleod_sdss_lcs(
    catalog=None,
    *,
    max_sep_arcsec=MACLEOD_S82_MAX_SEP_ARCSEC,
    rebuild_cache=False,
):
    """Return MacLeod et al. (2012) S82 SDSS light curves in the dr16s82 SDSS schema.

    The light curves are the recalibrated SDSS Stripe 82 quasar light curves
    (``QSO_S82.tar.gz`` and ``DB_QSO_S82.dat`` from
    https://faculty.washington.edu/ivezic/macleod/qso_dr7/). Each MacLeod quasar
    is matched to ``Catalog.parquet`` by position, and the output uses the
    columns ``objectId, mjd, psMag, psMagErr, filterID, psMagErr_p3``. MacLeod
    errors are used unchanged for both error columns. Epochs flagged by MacLeod
    (magnitude or error not positive, or magnitude of -99.99) are dropped. The
    result is cached as a parquet file next to the light-curve folder.
    """
    lc_dir = Path(resolve_qvc_data_path(MACLEOD_LC_DIR_RELATIVE_PATH))
    cache_path = lc_dir.parent / Path(MACLEOD_LC_CACHE_RELATIVE_PATH).name
    if cache_path.exists() and not rebuild_cache:
        return pd.read_parquet(cache_path)

    db = pd.read_csv(
        resolve_qvc_data_path(MACLEOD_LC_DB_RELATIVE_PATH),
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=[0, 1, 2],
        names=["dbID", "ra", "dec"],
    )
    if catalog is None:
        catalog = pd.read_parquet(resolve_qvc_data_path("data/S82/Catalog.parquet"))
    cat_coords = SkyCoord(catalog["RA"].to_numpy() * u.deg, catalog["DEC"].to_numpy() * u.deg)
    db_coords = SkyCoord(db["ra"].to_numpy() * u.deg, db["dec"].to_numpy() * u.deg)
    idx, sep, _ = db_coords.match_to_catalog_sky(cat_coords)
    matched = sep.arcsec <= max_sep_arcsec
    print(
        f"MacLeod S82: matched {int(matched.sum())}/{len(db)} quasars to Catalog.parquet "
        f"within {max_sep_arcsec:.1f} arcsec"
    )
    db = db.loc[matched].assign(objectId=catalog["objectId"].to_numpy()[idx[matched]])
    db = db.loc[~db["objectId"].duplicated(keep="first")]

    lc_columns = []
    for band in "ugriz":
        lc_columns += [f"mjd_{band}", band, f"err_{band}"]
    lc_columns += ["ra_median", "dec_median"]
    frames = []
    for db_id, object_id in zip(db["dbID"], db["objectId"]):
        table = pd.read_csv(lc_dir / str(db_id), sep=r"\s+", header=None, names=lc_columns)
        for band in "ugriz":
            frames.append(
                pd.DataFrame(
                    {
                        "objectId": object_id,
                        "mjd": table[f"mjd_{band}"].to_numpy(dtype=float),
                        "psMag": table[band].to_numpy(dtype=float),
                        "psMagErr": table[f"err_{band}"].to_numpy(dtype=float),
                        "filterID": filters[band],
                    }
                )
            )
    lcs = pd.concat(frames, ignore_index=True)
    good = (
        np.isfinite(lcs["mjd"])
        & (lcs["mjd"] > 0)
        & (lcs["psMag"] > 0)
        & (lcs["psMag"] < 90)
        & (lcs["psMagErr"] > 0)
    )
    lcs = lcs.loc[good].reset_index(drop=True)
    lcs["objectId"] = lcs["objectId"].astype(catalog["objectId"].dtype)
    lcs["psMagErr_p3"] = lcs["psMagErr"]
    lcs.to_parquet(cache_path)
    return lcs


def concat_light_curves(
    filter_object_ids=None,
    progress_bar=False,
    skip=None,
    N=None,
    *,
    load_seeing=True,
    outlier_half_window_days=30.0,
    sdss_source="dr16s82",
    zero_point_cells=None,
    zero_point_flag_threshold=DEFAULT_ZERO_POINT_FLAG_THRESHOLD,
):
    """Vectorized light-curve concatenation.

    Missing seeing sidecars are optional. Set ``load_seeing=False`` for callers,
    such as spectral fitting, that do not use epoch-level seeing information.

    ``sdss_source`` selects the SDSS photometry. The default ``"dr16s82"`` reads
    ``dr16s82_sdssLCRaw.parquet``. ``"macleod"`` reads the recalibrated MacLeod
    et al. (2012) S82 light curves instead (see ``load_macleod_sdss_lcs``), which
    restricts the sample to the about 9,200 quasars in the MacLeod catalog and
    carries no SDSS seeing values.

    With ``filter_object_ids`` (string IDs, default SDSS source) only the rows of
    the requested objects are read from the survey and seeing files (parquet row
    filters) instead of the whole Stripe 82 sample. The rows kept and their order
    are the same as for a full read, so the light curves are identical.

    ``zero_point_cells`` (off by default): a zero-point cell table
    (``qvc.light_curve.zero_point_flags``). The SDSS epochs of every
    object-night whose g, r or i cell has ``|offset| > zero_point_flag_threshold``
    are dropped after the finite-value mask and before the outlier clip; each
    object then carries ``zero_point_flagged_epochs_dropped_<band>``.
    """
    filter_object_ids = None if filter_object_ids is None else list(filter_object_ids)
    if sdss_source not in SDSS_SOURCES:
        raise ValueError(f"sdss_source must be one of {SDSS_SOURCES}, got {sdss_source!r}")
    if zero_point_cells is not None:
        if sdss_source != "dr16s82":
            raise ValueError(
                "zero_point_cells are measured on the dr16s82 SDSS photometry; they do not "
                f"apply to sdss_source={sdss_source!r} (recalibrated zero points)."
            )
        zero_point_cells = validate_zero_point_cells(zero_point_cells)
    if (
        not np.isfinite(outlier_half_window_days)
        or outlier_half_window_days <= 0
    ):
        raise ValueError("outlier_half_window_days must be positive")

    print(
        f"[DEBUG] Loading concat_light_curves with filter_object_ids={filter_object_ids}, skip={skip}, N={N}"
    )

    cat = pd.read_parquet(resolve_qvc_data_path("data/S82/Catalog.parquet")).set_index("idx")
    row_filters = {"sdss": None, "ps1": None, "ztf": None}
    if (
        sdss_source == "dr16s82"
        and filter_object_ids
        and all(isinstance(object_id, str) for object_id in filter_object_ids)
    ):
        requested_ids = sorted(set(filter_object_ids))
        requested_ps1 = cat.loc[cat["objectId"].isin(requested_ids), "ps1objID"]
        requested_ps1 = sorted(set(requested_ps1[pd.notna(requested_ps1)].astype(np.int64).tolist()))
        row_filters = {
            "sdss": [("objectId", "in", requested_ids)],
            "ps1": [("ps1objID", "in", requested_ps1)],
            "ztf": [("ps1objID", "in", requested_ps1)],
        }

    def _read_rows(path, survey):
        if row_filters[survey] is None:
            return pd.read_parquet(path)
        if survey in ("ps1", "ztf") and not row_filters[survey][0][2]:
            return pd.read_parquet(path).iloc[0:0]
        return pd.read_parquet(path, filters=row_filters[survey])

    if sdss_source == "macleod":
        sdss = load_macleod_sdss_lcs(cat.reset_index())
    else:
        sdss = _read_rows(resolve_qvc_data_path("data/S82/dr16s82_sdssLCRaw.parquet"), "sdss")
    sdss = sdss[sdss.mjd.notna()].copy()
    ps1 = _read_rows(resolve_qvc_data_path("data/S82/dr16s82_ps1LCRaw.parquet"), "ps1")
    ztf = _read_rows(resolve_qvc_data_path("data/S82/dr16s82_ZuberLCRaw.parquet"), "ztf")

    def _attach_seeing_sidecar(frame, survey, keys):
        try:
            sidecar_path = Path(resolve_qvc_data_path(SEEING_SIDECARS[survey]))
        except FileNotFoundError:
            return frame
        if not sidecar_path.exists():
            return frame
        if row_filters[survey] is not None and survey == "ps1":
            # the PS1 seeing file is keyed by detection: keep the detections read above
            detect_ids = sorted(set(frame["detectID"].astype(np.int64).tolist()))
            sidecar = (
                pd.read_parquet(sidecar_path, filters=[("detectID", "in", detect_ids)])
                if detect_ids
                else pd.read_parquet(sidecar_path).iloc[0:0]
            )
        elif row_filters[survey] is not None and row_filters[survey][0][2]:
            sidecar = pd.read_parquet(sidecar_path, filters=row_filters[survey])
        else:
            sidecar = pd.read_parquet(sidecar_path)
        required = [*keys, "psf_fwhm_arcsec"]
        missing = [name for name in required if name not in sidecar.columns]
        if missing:
            raise ValueError(f"Seeing sidecar {sidecar_path} is missing columns {missing}.")
        sidecar = sidecar[required].drop_duplicates(keys, keep="last")
        return frame.drop(columns=["psf_fwhm_arcsec"], errors="ignore").merge(
            sidecar, on=keys, how="left", validate="many_to_one"
        )

    if load_seeing:
        if sdss_source == "dr16s82":
            sdss = _attach_seeing_sidecar(sdss, "sdss", ["objectId", "mjd", "filterID"])
        ps1 = _attach_seeing_sidecar(ps1, "ps1", ["detectID"])
        ztf = _attach_seeing_sidecar(
            ztf,
            "ztf",
            ["ps1objID", "mjd", "fieldid", "rcidin", "filterID"],
        )

    if filter_object_ids is not None:
        match_object_ids = set(sdss.objectId) & set(filter_object_ids)
    else:
        match_object_ids = set(sdss.objectId)

    matching_indices = cat[cat.objectId.isin(match_object_ids)].index
    cat = cat.loc[matching_indices]
    print(f"Found {len(cat)} matching objects in concat_light_curves_jax")

    if skip is not None:
        cat = cat.iloc[skip:]
    if N is not None:
        cat = cat.iloc[:N]

    # Preserve the same "first occurrence wins" duplicate-object semantics as concat_light_curves.
    cat = cat.loc[~cat.objectId.duplicated(keep="first")].copy()
    object_ids = cat["objectId"].tolist()
    if len(object_ids) == 0:
        print("Found 0 objects in concat_light_curves_jax")
        return []

    valid_filter_ids = [filters[b] for b in bands]
    filter_to_band = {filters[b]: b for b in bands}

    def _seeing_column(df, candidates):
        for name in candidates:
            if name in df.columns:
                return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        return np.full(len(df), np.nan, dtype=float)

    def _offset_from_band(df):
        return np.asarray(
            np.select(
                [
                    df["band"].eq("g"),
                    df["band"].eq("r"),
                    df["band"].eq("i"),
                    df["band"].eq("z"),
                ],
                [
                    df["sdss_g_qg"] - df["ps1_g_qg"],
                    df["sdss_r_qg"] - df["ps1_r_qg"],
                    df["sdss_i_qg"] - df["ps1_i_qg"],
                    df["sdss_z_qg"] - df["ps1_z_qg"],
                ],
                default=0.0,
            ),
            dtype=float,
        )

    cat_ps1 = cat.loc[pd.notna(cat["ps1objID"])].copy()
    if not cat_ps1.empty:
        cat_ps1 = cat_ps1[
            [
                "objectId",
                "ps1objID",
                "sdss_g_qg",
                "sdss_r_qg",
                "sdss_i_qg",
                "sdss_z_qg",
                "ps1_g_qg",
                "ps1_r_qg",
                "ps1_i_qg",
                "ps1_z_qg",
            ]
        ].rename(columns={"objectId": "object_id"})
        cat_ps1["ps1objID"] = cat_ps1["ps1objID"].astype(np.int64)
        ps1_ids = cat_ps1["ps1objID"].unique()
    else:
        cat_ps1 = pd.DataFrame(
            columns=[
                "object_id",
                "ps1objID",
                "sdss_g_qg",
                "sdss_r_qg",
                "sdss_i_qg",
                "sdss_z_qg",
                "ps1_g_qg",
                "ps1_r_qg",
                "ps1_i_qg",
                "ps1_z_qg",
            ]
        )
        ps1_ids = np.array([], dtype=np.int64)

    sdss_subset = sdss[
        sdss["objectId"].isin(object_ids) & sdss["filterID"].isin(valid_filter_ids)
    ].copy()
    sdss_subset["band"] = sdss_subset["filterID"].map(filter_to_band)
    sdss_obs = pd.DataFrame(
        {
            "object_id": sdss_subset["objectId"].to_numpy(),
            "band": sdss_subset["band"].to_numpy(),
            "band_idx": sdss_subset["filterID"].to_numpy(dtype=np.int32),
            "survey": "sdss",
            "time": sdss_subset["mjd"].to_numpy(dtype=float),
            "mag": sdss_subset["psMag"].to_numpy(dtype=float),
            "magerr": sdss_subset["psMagErr_p3"].to_numpy(dtype=float),
            "psf_fwhm_arcsec": _seeing_column(
                sdss_subset, ("psf_fwhm_arcsec", "psfWidth", "seeing")
            ),
        }
    )

    # Survey files may carry extra columns (calibrated releases add their own
    # ``object_id``, for example). Columns that also come from the catalog are
    # taken from the catalog only, so the merge below cannot produce suffixed names.
    catalog_columns = [name for name in cat_ps1.columns if name != "ps1objID"]

    if len(ps1_ids) > 0:
        ps1_subset = ps1[
            ps1["ps1objID"].isin(ps1_ids) & ps1["filterID"].isin(valid_filter_ids)
        ].drop(columns=catalog_columns, errors="ignore")
        ps1_merge = ps1_subset.merge(cat_ps1, on="ps1objID", how="inner")
        ps1_merge["band"] = ps1_merge["filterID"].map(filter_to_band)
        ps1_offset = _offset_from_band(ps1_merge)
        ps1_obs = pd.DataFrame(
            {
                "object_id": ps1_merge["object_id"].to_numpy(),
                "band": ps1_merge["band"].to_numpy(),
                "band_idx": ps1_merge["filterID"].to_numpy(dtype=np.int32),
                "survey": "ps1",
                "time": ps1_merge["obsTime"].to_numpy(dtype=float),
                "mag": ps1_merge["psfMag"].to_numpy(dtype=float) + ps1_offset,
                "magerr": ps1_merge["psfMagErr_p3"].to_numpy(dtype=float),
                "psf_fwhm_arcsec": _seeing_column(
                    ps1_merge,
                    ("psf_fwhm_arcsec", "psfMajorFWHM", "seeing"),
                ),
            }
        )

        ztf_subset = ztf[
            ztf["ps1objID"].isin(ps1_ids) & ztf["filterID"].isin(valid_filter_ids)
        ].drop(columns=catalog_columns, errors="ignore")
        ztf_merge = ztf_subset.merge(cat_ps1, on="ps1objID", how="inner")
        ztf_merge["band"] = ztf_merge["filterID"].map(filter_to_band)
        ztf_offset = _offset_from_band(ztf_merge)
        ztf_obs = pd.DataFrame(
            {
                "object_id": ztf_merge["object_id"].to_numpy(),
                "band": ztf_merge["band"].to_numpy(),
                "band_idx": ztf_merge["filterID"].to_numpy(dtype=np.int32),
                "survey": "ztf",
                "time": ztf_merge["mjd"].to_numpy(dtype=float),
                "mag": ztf_merge["mag"].to_numpy(dtype=float) + ztf_offset,
                "magerr": ztf_merge["magerr_p3"].to_numpy(dtype=float),
                "psf_fwhm_arcsec": _seeing_column(
                    ztf_merge, ("psf_fwhm_arcsec", "seeing", "fwhm")
                ),
            }
        )
    else:
        ps1_obs = pd.DataFrame(
            columns=["object_id", "band", "band_idx", "survey", "time", "mag", "magerr", "psf_fwhm_arcsec"]
        )
        ztf_obs = pd.DataFrame(
            columns=["object_id", "band", "band_idx", "survey", "time", "mag", "magerr", "psf_fwhm_arcsec"]
        )

    obs = pd.concat([sdss_obs, ps1_obs, ztf_obs], ignore_index=True)
    if obs.empty:
        print("Found 0 objects in concat_light_curves_jax")
        return []

    finite_mask = (
        np.isfinite(obs["time"])
        & np.isfinite(obs["mag"])
        & np.isfinite(obs["magerr"])
        & (obs["magerr"] > 0)
    )
    obs = obs.loc[finite_mask].copy()
    zero_point_dropped = None
    if zero_point_cells is not None:
        is_sdss = (obs["survey"] == "sdss").to_numpy()
        sdss_epochs = obs.loc[is_sdss]
        flagged = np.zeros(len(obs), dtype=bool)
        uncovered = np.zeros(len(obs), dtype=bool)
        flagged[is_sdss], uncovered[is_sdss] = flag_zero_point_epochs(
            sdss_epochs,
            dict(zip(cat["objectId"], cat["RA"])),
            zero_point_cells,
            zero_point_flag_threshold,
            return_uncovered=True,
        )
        zero_point_dropped = (
            obs.loc[flagged].groupby(["object_id", "band"], sort=False).size().to_dict()
        )
        zero_point_uncovered = obs.loc[uncovered].groupby("object_id", sort=False).size().to_dict()
        n_sdss_by_object = obs.loc[is_sdss].groupby("object_id", sort=False).size().to_dict()
        print(
            f"Dropped {int(flagged.sum())} of {int(is_sdss.sum())} SDSS epochs on object-nights "
            f"with a g/r/i zero-point offset above {float(zero_point_flag_threshold):g} mag; "
            f"{int(uncovered.sum())} SDSS epoch(s) have no cell in the table."
        )
        for object_id, n_uncovered in zero_point_uncovered.items():
            fraction = n_uncovered / n_sdss_by_object[object_id]
            if fraction > ZERO_POINT_UNCOVERED_WARN_FRACTION:
                print(
                    f"[WARNING] Object {object_id}: {n_uncovered} of {n_sdss_by_object[object_id]} "
                    f"SDSS epochs ({fraction:.1%}) have no cell in the --zero_point_flag_table "
                    "table; was it built with another binning or on other nights?",
                    flush=True,
                )
        n_before = obs.groupby(["object_id", "band"], sort=False).size()
        obs = obs.loc[~flagged].copy()
        n_after = obs.groupby(["object_id", "band"], sort=False).size().reindex(n_before.index, fill_value=0)
        for object_id, band in n_before.index[(n_after == 0).to_numpy()]:
            print(
                f"[WARNING] Object {object_id}: --zero_point_flag_table removed all "
                f"{int(n_before[(object_id, band)])} epochs of band {band}; it is handled "
                "as any band without epochs.",
                flush=True,
            )
        for object_id in sorted(set(n_before.index.get_level_values(0)) - set(obs["object_id"]), key=str):
            print(
                f"Object {object_id}: --zero_point_flag_table removed all its epochs; it is "
                "skipped as an object without data.",
                flush=True,
            )
    obs = obs.sort_values(["object_id", "band_idx", "time"], kind="mergesort")

    rejected = pd.Series(False, index=obs.index)
    for _key, group in obs.groupby(["object_id", "band"], sort=False):
        rejected.loc[group.index] = rolling_photometric_outlier_mask(
            group["time"].to_numpy(dtype=float),
            group["mag"].to_numpy(dtype=float),
            group["magerr"].to_numpy(dtype=float),
            half_window_days=outlier_half_window_days,
        )
    obs = obs.loc[~rejected].copy()
    obs = obs.sort_values(["object_id", "band_idx", "time"], kind="mergesort")

    by_obj_band = obs.groupby(["object_id", "band"], sort=False)
    times_by_obj_band = by_obj_band["time"].apply(lambda x: x.to_numpy(dtype=float)).to_dict()
    mags_by_obj_band = by_obj_band["mag"].apply(lambda x: x.to_numpy(dtype=float)).to_dict()
    magerrs_by_obj_band = by_obj_band["magerr"].apply(lambda x: x.to_numpy(dtype=float)).to_dict()
    surveys_by_obj_band = by_obj_band["survey"].apply(lambda x: x.astype(str).to_numpy()).to_dict()
    seeing_by_obj_band = by_obj_band["psf_fwhm_arcsec"].apply(
        lambda x: x.to_numpy(dtype=float)
    ).to_dict()
    weighted_photometry_by_obj_band = {
        key: inverse_variance_weighted_mean(
            group["mag"].to_numpy(dtype=float),
            group["magerr"].to_numpy(dtype=float),
        )
        for key, group in by_obj_band
    }
    number_points_by_obj = obs.groupby("object_id", sort=False).size()
    all_times_by_obj = (
        obs.groupby("object_id", sort=False)["time"]
        .apply(lambda x: np.sort(x.to_numpy(dtype=float)))
        .to_dict()
    )

    survey_times_by_obj_survey = (
        obs.groupby(["object_id", "survey"], sort=False)["time"]
        .apply(lambda values: np.sort(values.to_numpy(dtype=float)))
        .to_dict()
    )

    s82_objs = []
    iterator = tqdm(
        object_ids,
        total=len(object_ids),
        desc="Packaging quasars",
        disable=(not progress_bar),
    )
    for object_id in iterator:
        number_points = int(number_points_by_obj.get(object_id, 0))
        if number_points == 0:
            print(f"No data available for object {object_id}, skipping.", flush=True)
            continue

        times = {}
        mags = {}
        magerrs = {}
        surveys = {}
        psf_fwhm_arcsec = {}
        for band in bands:
            key = (object_id, band)
            times[band] = np.asarray(times_by_obj_band.get(key, np.array([])), dtype=float)
            mags[band] = np.asarray(mags_by_obj_band.get(key, np.array([])), dtype=float)
            magerrs[band] = np.asarray(magerrs_by_obj_band.get(key, np.array([])), dtype=float)
            surveys[band] = np.asarray(surveys_by_obj_band.get(key, np.array([])), dtype=str)
            psf_fwhm_arcsec[band] = np.asarray(
                seeing_by_obj_band.get(key, np.array([])), dtype=float
            )

        mags_means = []
        mags_mean_errs = []
        for band in bands:
            mean, mean_err = weighted_photometry_by_obj_band.get(
                (object_id, band), (np.nan, np.nan)
            )
            mags_means.append(float(mean))
            mags_mean_errs.append(float(mean_err))
        survey_times = {
            survey: np.asarray(
                survey_times_by_obj_survey.get((object_id, survey), np.array([])),
                dtype=float,
            )
            for survey in SURVEY_NAMES
        }
        cadence, cadence_err = _cadence_stats(all_times_by_obj.get(object_id, np.array([])))

        s82_objs.append(
            {
                "object_id": object_id,
                "times": times,
                "surveys": surveys,
                "psf_fwhm_arcsec": psf_fwhm_arcsec,
                "survey_times": survey_times,
                "survey_names": SURVEY_NAMES,
                "mags": mags,
                "mags_mean": mags_means,
                "mags_mean_err": mags_mean_errs,
                "magerrs": magerrs,
                "cadence": cadence,
                "cadence_err": cadence_err,
                "number_points": number_points,
            }
        )
        if zero_point_dropped is not None:
            s82_objs[-1].update(
                {
                    f"zero_point_flagged_epochs_dropped_{band}": int(
                        zero_point_dropped.get((object_id, band), 0)
                    )
                    for band in bands
                }
            )
            s82_objs[-1]["zero_point_epochs_without_cell"] = int(
                zero_point_uncovered.get(object_id, 0)
            )

    print(f"Found {len(s82_objs)} objects in concat_light_curves_jax")
    return s82_objs

def load_nearby_lcs(name):
    # Load light curves from a CSV file
    df = pd.read_csv(f'data/nearby_lcs/{name}.csv')

    bands = ['g', 'r', 'i']
    mags = {band: [] for band in bands}
    magerrs = {band: [] for band in bands}
    times = {band: [] for band in bands}
    surveys = {band: [] for band in bands}

    for band in bands:
        filter_name = f'z{band}'
        mask = df['filter'] == filter_name
        times[band] = df.loc[mask, 'mjd'].values
        mags[band] = df.loc[mask, 'mag'].values
        magerrs[band] = df.loc[mask, 'magerr'].values
        surveys[band] = np.full(times[band].shape, "ztf", dtype=str)

    for band in bands:
        print(f"{band}: {len(mags[band])} mag points")
    return [{
        'z': 0,
        'LOGLBOL': 1,
        'object_id': name,
        'times': times,
        'surveys': surveys,
        'survey_names': SURVEY_NAMES,
        'mags': mags,
        'magerrs': magerrs,
    }]

def _cadence_stats(all_times):
    all_times = np.asarray(all_times, dtype=float)
    all_times = all_times[np.isfinite(all_times)]
    all_times = np.sort(all_times)

    tol_min = 30
    tol = tol_min / 1440.0
    if len(all_times) > 1:
        keep = np.ones_like(all_times, dtype=bool)
        keep[1:] = np.diff(all_times) > tol
        all_times = all_times[keep]

    gap_days = 30
    if len(all_times) > 1:
        dt = np.diff(all_times)
        dt = dt[(dt > 0) & (dt < gap_days)]
    else:
        dt = np.array([])

    if len(dt) > 0:
        cadence = float(np.median(dt))
        cadence_err = float(np.percentile(dt, 84) - np.percentile(dt, 16))
    else:
        cadence = np.nan
        cadence_err = np.nan
    return cadence, cadence_err


def load_stone_lcs(filter_object_ids=None, skip=None, N=None):
    """Load original g/r/i photometry; filter matched IDs before slicing."""
    # Load Stone et al. (2022) data
    fits_file = resolve_qvc_data_path(STONE_FITS_RELATIVE_PATH)
    with fits.open(fits_file) as hdul:
        data = hdul[1].data
    bands = ['g', 'r', 'i']
    fields = [
        'MAG', 'MAG_ERR', 'MJD',
        'log_SIGMA', 
        'log_TAU_REST',
    ]
    
    stone_lcs = OrderedDict()

    for i in range(len(data)):
        dbid = data['DBID'][i]
        stone_lcs[dbid] = {
            'stone_DBID': dbid,
            'z': data['Z'][i],
            'stone_Z': data['Z'][i],
            'stone_RA': data['RA'][i],
            'stone_DEC': data['DEC'][i],
            'stone_LOG_M_BH': data['LOG_M_BH'][i],
            'stone_LOG_M_BH_ERR': data['LOG_M_BH_ERR'][i],
            'stone_LOG_LBOL': data['LOG_LBOL'][i],
            'stone_LOG_LBOL_ERR': data['LOG_LBOL_ERR'][i],        
            'mags': {},
            'magerrs': {},
            'times': {},
            'surveys': {},
            'survey_names': ('sdss', 'ps1', 'des', 'decam'),
        }
        for band in bands:
            # Mask NaNs for MJD, MAG, and MAG_ERR fields
            mjd = data[f'MJD_{band}'][i]
            mag = data[f'MAG_{band}'][i]
            mag_err = data[f'MAG_ERR_{band}'][i]
            mask = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(mag_err) & (mag_err > 0)

            stone_lcs[dbid]['mags'][band] = mag[mask]
            stone_lcs[dbid]['magerrs'][band] = mag_err[mask]
            stone_lcs[dbid]['times'][band] = mjd[mask]
            stone_lcs[dbid]['surveys'][band] = np.char.lower(
                np.asarray(data[f'SURVEY_{band}'][i][mask], dtype=str)
            )

            stone_lcs[dbid] |= {
                # f'MJD_{band}': mjd[mask],
                # f'MAG_{band}': mag[mask],
                # f'MAG_{band}_ERR': mag_err[mask],

                f'stone_log_SIGMA_{band}': data[f'log_SIGMA_{band}'][i],
                f'stone_log_SIGMA_{band}_ERR_L': data[f'log_SIGMA_{band}_ERR_L'][i],
                f'stone_log_SIGMA_{band}_ERR_U': data[f'log_SIGMA_{band}_ERR_U'][i],
                f'stone_log_TAU_REST_{band}': data[f'log_TAU_REST_{band}'][i],
                f'stone_log_TAU_REST_{band}_ERR_L': data[f'log_TAU_REST_{band}_ERR_L'][i],
                f'stone_log_TAU_REST_{band}_ERR_U': data[f'log_TAU_REST_{band}_ERR_U'][i],
                f'stone_log_SIGMA_{band}_ERR': (data[f'log_SIGMA_{band}_ERR_L'][i] + data[f'log_SIGMA_{band}_ERR_U'][i]) / 2,
                f'stone_log_TAU_REST_{band}_ERR': (data[f'log_TAU_REST_{band}_ERR_L'][i] + data[f'log_TAU_REST_{band}_ERR_U'][i]) / 2,
            }

    matched_rows, _ = resolve_stone_s82_matches(
        stone_fits_path=fits_file,
        max_sep_arcsec=STONE_S82_MAX_SEP_ARCSEC,
    )
    matched_object_ids = {
        int(row.stone_DBID): str(row.object_id) for row in matched_rows.itertuples(index=False)
    }
    for stone_dbid in list(stone_lcs):
        object_id = matched_object_ids.get(int(stone_dbid))
        if object_id is None:
            del stone_lcs[stone_dbid]
            continue
        stone_lcs[stone_dbid]['object_id'] = object_id

    objects = list(stone_lcs.values())
    if filter_object_ids:
        requested = {str(oid) for oid in filter_object_ids}
        objects = [obj for obj in objects if obj['object_id'] in requested]
    start = 0 if skip is None else skip
    if start < 0 or (N is not None and N < 0):
        raise ValueError("Stone skip and N must be nonnegative")
    objects = objects[start:None if N is None else start + N]
    for obj in objects:
        all_times = np.concatenate(list(obj['times'].values()))
        obj['cadence'], obj['cadence_err'] = _cadence_stats(all_times)
        obj['number_points'] = len(all_times)
    return objects


def load_s82_from_hdf5(file_path="s82_objs.h5"):
    s82_objs = []

    with h5py.File(file_path, "r") as hdf:
        for object_id in hdf.keys():
            group = hdf[object_id]
            data = {"object_id": object_id}

            # Load attributes
            for attr_key in group.attrs.keys():
                data[attr_key] = group.attrs[attr_key]

            # Load datasets
            for key in group.keys():
                if isinstance(group[key], h5py.Group):
                    data[key] = {}
                    for sub_key in group[key].keys():
                        data[key][sub_key] = group[key][sub_key][...]
                else:
                    data[key] = group[key][...]

            s82_objs.append(data)

    return s82_objs

DR16Q_RELATIVE_PATH = "data/dr16q_prop_May01_2024.fits"
DR16Q_REQUIRED_COLUMNS = (
    "RA",
    "DEC",
    "Z_SYS",
    "Z_SYS_ERR",
    "SDSS_NAME",
    "EBV",
    "LOGLBOL",
    "LOGLBOL_ERR",
    "LOGL3000",
    "LOGL3000_ERR",
    "LOGL5100",
    "LOGL5100_ERR",
    "LOGMBH",
    "LOGMBH_ERR",
    "LOGLEDD_RATIO",
    "LOGLEDD_RATIO_ERR",
    "PLATE",
    "MJD",
    "FIBERID",
    "SN_MEDIAN_ALL",
)
DR16Q_NARROW_SUFFIX = ".narrow.fits"


def _dr16q_source_stamp(path):
    stat = Path(path).stat()
    return int(stat.st_size), int(stat.st_mtime)


def dr16q_narrow_cache_path(path):
    path = Path(path)
    return path.with_name(path.stem + DR16Q_NARROW_SUFFIX)


def build_dr16q_narrow_cache(path=None, columns=DR16Q_REQUIRED_COLUMNS):
    """Write all rows and only ``columns`` of the DR16Q file next to it (a regenerable cache).

    The header records the size and modification time of the source so a stale
    cache is ignored. Run once per data directory, e.g.
    ``python -c "from qvc.light_curve.multiband_generate_lc import build_dr16q_narrow_cache as b; b()"``.
    """
    path = Path(resolve_qvc_data_path(DR16Q_RELATIVE_PATH) if path is None else path)
    with fits.open(path, memmap=True) as hdul:
        table = Table({name: np.array(hdul[1].data[name]) for name in columns})
    size, mtime = _dr16q_source_stamp(path)
    table.meta["SRCSIZE"] = size
    table.meta["SRCMTIME"] = mtime
    out = dr16q_narrow_cache_path(path)
    tmp = out.with_name(out.name + ".tmp")
    table.write(tmp, format="fits", overwrite=True)
    os.replace(tmp, out)
    return out


def read_dr16q_columns(path, columns=DR16Q_REQUIRED_COLUMNS):
    """DR16Q table restricted to ``columns``: from the narrow cache if current, else from a memory map."""
    path = Path(path)
    cache = dr16q_narrow_cache_path(path)
    if cache.exists():
        table = Table.read(cache, hdu=1)
        size, mtime = _dr16q_source_stamp(path)
        if (
            table.meta.get("SRCSIZE") == size
            and table.meta.get("SRCMTIME") == mtime
            and all(name in table.colnames for name in columns)
        ):
            return table[list(columns)]
    full = Table.read(path, hdu=1, memmap=True)
    return Table({name: np.array(full[name]) for name in columns if name in full.colnames})



def populate_sdss_fields(s82_objs, progress_bar=False, *, preserve_stone_redshift=False):
    """Attach DR16Q and S82 catalog fields to the light curves.

    Only the DR16Q columns listed in ``DR16Q_REQUIRED_COLUMNS`` are read: from the
    narrow cache next to the DR16Q file when it is current (see
    ``build_dr16q_narrow_cache``), otherwise from a memory map of the full file.
    The values are the same either way.
    """
    redshift_tolerance = 1.0e-3
    _ = progress_bar
    if not s82_objs:
        return s82_objs

    def _read_catalog_with_redshift():
        cat_path = resolve_qvc_data_path("data/S82/Catalog.parquet")
        read_attempts = (
            ["objectId", "RA", "DEC", "z"],
            ["objectId", "RA", "DEC", "Z_SYS"],
        )
        last_exc = None
        for include_names in read_attempts:
            try:
                cat_local = Table.read(cat_path, include_names=include_names)
                if include_names[-1] == "z":
                    cat_local["catalog_z"] = cat_local["z"]
                else:
                    cat_local["catalog_z"] = cat_local["Z_SYS"]
                return cat_local
            except (KeyError, ValueError, OSError) as exc:
                last_exc = exc
        raise ValueError(
            "S82 catalog must include either a 'z' or 'Z_SYS' redshift column."
        ) from last_exc

    rows = Table(
        {
            "row_idx": np.arange(len(s82_objs), dtype=int),
            "object_id": [obj["object_id"] for obj in s82_objs],
        }
    )
    rows["object_id_key"] = np.asarray(rows["object_id"]).astype(str)

    cat = _read_catalog_with_redshift()
    cat = cat[~np.isnan(cat["RA"]) & ~np.isnan(cat["DEC"])]
    _, first_idx = np.unique(np.asarray(cat["objectId"]).astype(str), return_index=True)
    cat = cat[np.sort(first_idx)]
    cat["object_id_key"] = np.asarray(cat["objectId"]).astype(str)

    rows = join(rows, cat["object_id_key", "RA", "DEC", "catalog_z"], keys="object_id_key", join_type="left")
    ra_mask = np.ma.getmaskarray(rows["RA"]) if hasattr(rows["RA"], "mask") else np.zeros(len(rows), dtype=bool)
    dec_mask = np.ma.getmaskarray(rows["DEC"]) if hasattr(rows["DEC"], "mask") else np.zeros(len(rows), dtype=bool)
    valid_rows = ~(ra_mask | dec_mask)

    if not np.all(valid_rows):
        missing_catalog_ids = np.asarray(rows["object_id"])[~valid_rows]
        missing_ids = ", ".join(str(object_id) for object_id in missing_catalog_ids)
        raise ValueError(f"Missing S82 catalog match for object_id(s): {missing_ids}")

    dr16q = read_dr16q_columns(resolve_qvc_data_path(DR16Q_RELATIVE_PATH))
    required_dr16q_columns = DR16Q_REQUIRED_COLUMNS
    missing_dr16q_columns = [name for name in required_dr16q_columns if name not in dr16q.colnames]
    if missing_dr16q_columns:
        missing_cols = ", ".join(missing_dr16q_columns)
        raise ValueError(f"DR16Q table missing required column(s): {missing_cols}")
    fits_coords = SkyCoord(ra=np.asarray(dr16q["RA"]) * u.deg, dec=np.asarray(dr16q["DEC"]) * u.deg)

    query_rows = rows[valid_rows]
    query_coords = SkyCoord(
        ra=np.asarray(query_rows["RA"], dtype=float) * u.deg,
        dec=np.asarray(query_rows["DEC"], dtype=float) * u.deg,
    )
    nearest_idx, d2d, _ = query_coords.match_to_catalog_sky(fits_coords)
    match_mask = d2d < (1.0 * u.arcsec)

    if not np.all(match_mask):
        unmatched_dr16q_ids = np.asarray(query_rows["object_id"])[~match_mask]
        missing_ids = ", ".join(str(object_id) for object_id in unmatched_dr16q_ids)
        raise ValueError(f"Missing DR16Q match within 1 arcsec for object_id(s): {missing_ids}")

    matched_rows = query_rows[match_mask]
    matched_row_idx = np.asarray(matched_rows["row_idx"], dtype=int)
    matched_fits_idx = np.asarray(nearest_idx[match_mask], dtype=int)
    cat_z_vals = np.asarray(matched_rows["catalog_z"], dtype=float)
    dr16q_z_vals = np.asarray(dr16q["Z_SYS"][matched_fits_idx], dtype=float)
    z_err_vals = np.asarray(dr16q["Z_SYS_ERR"][matched_fits_idx], dtype=float)
    logl3000 = np.asarray(dr16q["LOGL3000"])[matched_fits_idx]
    logl3000_err = np.asarray(dr16q["LOGL3000_ERR"])[matched_fits_idx]
    loglbol = np.asarray(dr16q["LOGLBOL"])[matched_fits_idx]
    loglbol_err = np.asarray(dr16q["LOGLBOL_ERR"])[matched_fits_idx]
    invalid_cat_z = ~np.isfinite(cat_z_vals)
    if np.any(invalid_cat_z):
        missing_ids = ", ".join(str(object_id) for object_id in np.asarray(matched_rows["object_id"])[invalid_cat_z])
        raise ValueError(f"Missing S82 redshift for object_id(s): {missing_ids}")
    invalid_dr16q_z = ~np.isfinite(dr16q_z_vals)
    if np.any(invalid_dr16q_z):
        missing_ids = ", ".join(str(object_id) for object_id in np.asarray(matched_rows["object_id"])[invalid_dr16q_z])
        raise ValueError(f"Missing DR16Q Z_SYS for object_id(s): {missing_ids}")
    invalid_z_err = ~np.isfinite(z_err_vals)
    if np.any(invalid_z_err):
        missing_ids = ", ".join(str(object_id) for object_id in np.asarray(matched_rows["object_id"])[invalid_z_err])
        raise ValueError(f"Missing DR16Q Z_SYS_ERR for object_id(s): {missing_ids}")
    z_disagreement = np.abs(cat_z_vals - dr16q_z_vals) > redshift_tolerance
    if np.any(z_disagreement):
        bad_ids = ", ".join(str(object_id) for object_id in np.asarray(matched_rows["object_id"])[z_disagreement])
        raise ValueError(
            f"Redshift disagreement exceeds tolerance {redshift_tolerance:g} for object_id(s): {bad_ids}"
        )
    z_vals = dr16q_z_vals
    loglbol_corrected = np.where(z_vals < 0.7, np.log10(5.15) + logl3000, loglbol)
    loglbol_corrected_err = np.where(z_vals < 0.7, logl3000_err, loglbol_err)
    ebv_vals = np.asarray(dr16q["EBV"])[matched_fits_idx]
    sn_median_all = np.asarray(dr16q["SN_MEDIAN_ALL"])[matched_fits_idx]

    for field, values in (
        ("ra", np.asarray(matched_rows["RA"], dtype=float)),
        ("dec", np.asarray(matched_rows["DEC"], dtype=float)),
        ("z", z_vals),
        ("z_err", z_err_vals),
        ("sdss_name", np.asarray(dr16q["SDSS_NAME"])[matched_fits_idx]),
        ("ebv_wu", ebv_vals),
        ("LOGLBOL", loglbol),
        ("LOGLBOL_ERR", loglbol_err),
        ("LOGLBOL_CORRECTED", loglbol_corrected),
        ("LOGLBOL_CORRECTED_ERR", loglbol_corrected_err),
        ("LOGL5100", np.asarray(dr16q["LOGL5100"])[matched_fits_idx]),
        ("LOGL5100_ERR", np.asarray(dr16q["LOGL5100_ERR"])[matched_fits_idx]),
        ("log_mbh", np.asarray(dr16q["LOGMBH"])[matched_fits_idx]),
        ("log_mbh_err", np.asarray(dr16q["LOGMBH_ERR"])[matched_fits_idx]),
        ("log_ledd_ratio", np.asarray(dr16q["LOGLEDD_RATIO"])[matched_fits_idx]),
        ("log_ledd_ratio_err", np.asarray(dr16q["LOGLEDD_RATIO_ERR"])[matched_fits_idx]),
        ("plate", np.asarray(dr16q["PLATE"])[matched_fits_idx]),
        ("mjd", np.asarray(dr16q["MJD"])[matched_fits_idx]),
        ("fiberid", np.asarray(dr16q["FIBERID"])[matched_fits_idx]),
        ("SN_MEDIAN_ALL", sn_median_all),
    ):
        for row_idx, value in zip(matched_row_idx, values):
            s82_objs[row_idx][field] = value
    for obj in s82_objs:
        if "z" not in obj or not np.isfinite(obj["z"]):
            raise ValueError(f"populate_sdss_fields did not populate finite z for object_id={obj['object_id']}")
        if "z_err" not in obj or not np.isfinite(obj["z_err"]):
            raise ValueError(f"populate_sdss_fields did not populate finite z_err for object_id={obj['object_id']}")
    if preserve_stone_redshift:
        for obj in s82_objs:
            obj["catalog_z"] = obj["z"]
            obj["z"] = obj["stone_Z"]
    return s82_objs
