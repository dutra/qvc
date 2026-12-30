"""Screen individual SDSS imaging visits using independent comparison stars.

The spectra have a separate plate and fiber color test. Here the relevant
unit is the imaging run, camera column and field. All bands of a quasar
visit get the same decision. A flagged targeting visit requires review
because removing it changes the conditioning in the survey likelihood.

Use one reference catalog per field. Each star's reference flux must come
from other runs or a separate reference catalog. Supply signed flux ratios,
including nondetections. No quasar flux enters the decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


BANDS = tuple("ugriz")
COLORS = ("gr", "ri", "iz")
MIN_STARS = 5
MIN_COLOR_MAG = 0.10
MIN_FLUX_CHANGE = 0.30
MIN_SIGNIFICANCE = 2.0


def exposure_code(rows: pd.DataFrame) -> np.ndarray:
    """Return a unique integer for each (run, camcol, field) triple."""
    keys = rows[["run", "camcol", "field"]].to_numpy(dtype=float)
    if not np.isfinite(keys).all() or (keys != np.floor(keys)).any():
        raise ValueError("SDSS exposure keys must be finite integers")
    run, camcol, field = keys.T
    if (
        ((run <= 0) | (run > 999999)).any()
        or ((camcol < 1) | (camcol > 6)).any()
        or ((field < 0) | (field >= 10000)).any()
    ):
        raise ValueError("Invalid SDSS run, camera column or field")
    return (100000 * run + 10000 * camcol + field).astype(np.int64)


def summarize_stars(stars: pd.DataFrame) -> pd.DataFrame:
    """Summarize signed observed/reference flux ratios in each imaging field.

    Supply one row per (code, star_id) with u, g, r, i and z columns.
    Missing bands are NaN. Pair the same stars *before* computing colors.
    A ratio below 0.1 is too close to a blackout to use as a magnitude.
    It still enters the separate throughput test.
    """
    if stars[["code", "star_id"]].isna().any().any() or stars.duplicated(
        ["code", "star_id"]
    ).any():
        raise ValueError("Each comparison star needs one unique row per field")
    values = stars[list(BANDS)].astype(float)
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Use NaN for unavailable stellar flux ratios")
    good = values.where(values > 0.1)
    for color in COLORS:
        values[color] = -2.5 * np.log10(good[color[0]] / good[color[1]])
    code = stars["code"]
    groups = values.groupby(code, sort=False)
    counts = groups.count()
    medians = groups.median()
    mad = (values - groups.transform("median")).abs().groupby(code, sort=False).median()
    errors = (1.253314 * 1.4826) * mad / np.sqrt(counts)
    return pd.concat(
        [
            pd.DataFrame(
                {"title": name, "n": counts[name], "med": medians[name], "se": errors[name]}
            )
            for name in (*BANDS, *COLORS)
        ]
    ).reset_index()


def field_decisions(summary: pd.DataFrame) -> pd.DataFrame:
    """Compute per-field decisions from independent stellar medians and errors.

    Adjacent colors share bands. Two color anomalies provide a consistency
    check and are not interpreted as independent significance measurements.
    """
    if summary.duplicated(["code", "title"]).any():
        raise ValueError("Use one independent reference summary per field and quantity")
    if not summary.title.isin((*BANDS, *COLORS)).all() or summary.code.isna().any():
        raise ValueError("Invalid field or stellar summary name")
    if (summary.se < 0).any() or (
        ~np.isfinite(summary.n) | (summary.n < 0) | (summary.n != np.floor(summary.n))
    ).fillna(True).any():
        raise ValueError("Invalid stellar uncertainty or count")
    supported = (
        (summary.n >= MIN_STARS)
        & np.isfinite(summary.med)
        & np.isfinite(summary.se)
    )
    used = summary.loc[supported]
    idx = pd.Index(summary.code.unique(), name="code")

    def table(name):
        return used.pivot(index="code", columns="title", values=name).reindex(
            index=idx, columns=[*BANDS, *COLORS]
        )

    med = table("med")
    threshold = MIN_SIGNIFICANCE * table("se")
    colors = med[list(COLORS)].abs()
    ratio = med[list(BANDS)]
    flux = ratio - 1.0
    color_bad = (colors >= MIN_COLOR_MAG) & (colors >= threshold[list(COLORS)])
    flux_bad = flux.abs() >= threshold[list(BANDS)]
    flags = color_bad.add_prefix("bad_")
    flags["two_colors"] = color_bad.sum(axis=1) >= 2
    flags["dim"] = (flux_bad & (ratio < 1.0 - MIN_FLUX_CHANGE)).sum(axis=1) >= 2
    flags["bright"] = (flux_bad & (ratio > 1.0 + MIN_FLUX_CHANGE)).sum(axis=1) >= 2
    flags["n_colors"] = colors.count(axis=1)
    flags["n_bands"] = flux.count(axis=1)
    flags["assessed"] = (flags.n_colors >= 2) | (flags.n_bands >= 2)
    flags["flagged"] = flags.two_colors | flags.dim | flags.bright
    return flags


def visit_decisions(visits: pd.DataFrame, fields: pd.DataFrame) -> pd.DataFrame:
    """Annotate SDSS rows, in input order. Preserve all targeting visits.

    Use the returned mask before constructing the time-series likelihood
    and rebuild the targeting contrast from the retained visits. Do not
    silently select entire quasars or drop an unassessed observation.
    """
    if visits.objectId.isna().any() or visits.target.isna().any():
        raise ValueError("Missing quasar ID or targeting status")
    if not pd.api.types.is_bool_dtype(visits.target):
        raise TypeError("target must be boolean")
    if fields.index.name != "code" or not fields.index.is_unique:
        raise ValueError("Expected one decision per imaging field")
    code = exposure_code(visits)
    out = fields.reindex(code).copy()
    out.index = visits.index
    out["code"] = code
    for column in ("assessed", "flagged"):
        if not pd.api.types.is_bool_dtype(fields[column]):
            raise TypeError(f"{column} must be boolean")
        out[column] = out[column].eq(True).fillna(False).astype(bool)
    out["protected"] = visits.target.groupby(
        [visits.objectId, code], sort=False
    ).transform("any")
    out["review_target"] = out.flagged & out.protected
    out["drop_visit"] = out.flagged & ~out.protected
    return out
