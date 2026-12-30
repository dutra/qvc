"""Small, aligned spectral NUTS samples for the QVC host and extinction cuts.

This product is independent of the shorter draws used to predict photometry.
Each record is a single posterior state. The host is the captured g-band host,
including neither the variable nor the constant nuclear light. The records
describe the fitted posterior, not a distribution of measurement errors.
"""
from __future__ import annotations

import numpy as np

DATASET = "nuts_selection_draws"
FORMAT = "qvc_nuts_selection_v1"
MAX_DRAWS = 500
FIELDS = ("m_2500_dereddened", "a_2500_total", "f_host_psf_g")
DTYPE = np.dtype([("posterior_index", "<i4"), *((key, "<f4") for key in FIELDS)])


def empty(rows):
    samples = np.empty((rows, MAX_DRAWS), dtype=DTYPE)
    samples["posterior_index"] = -1
    for key in FIELDS:
        samples[key] = np.nan
    return samples


def extract(prediction, derived, filters, indices):
    """Project one fit onto the exact same source indices for all three fields."""
    g = np.flatnonzero(np.asarray(filters) == "g_sdss")
    if len(g) != 1:
        raise ValueError("Expected exactly one g_sdss filter for NUTS selection draws")
    mag, dust = (np.asarray(derived[key + "_draws"]).reshape(-1) for key in FIELDS[:2])
    shape = (mag.size, len(filters))
    if mag.size < 1 or dust.shape != mag.shape:
        raise ValueError("Misaligned magnitude and dust draws")

    def band(name):
        values = np.asarray(prediction[name], dtype=float)
        if values.shape != shape:
            raise ValueError(f"Misaligned {name} for NUTS selection draws")
        return values[:, g[0]]

    total = band("pred_fluxes")
    nucleus = band("variable_agn_fluxes") + band("constant_agn_fluxes")
    if not np.all(np.isfinite(total) & (total > 0)):
        raise ValueError("Invalid g-band total flux for NUTS selection draws")
    host = (total - nucleus) / total
    if not np.all((host >= -1e-6) & (host <= 1 + 1e-6)):
        raise ValueError("Nonphysical g-band host fraction for NUTS selection draws")
    ids = np.asarray(indices)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or
            ids.size != min(MAX_DRAWS, mag.size) or
            np.any(ids < 0) or np.any(ids >= mag.size) or
            np.any(ids[1:] <= ids[:-1])):
        raise ValueError("Invalid NUTS selection indices")
    row = empty(1)[0]
    row["posterior_index"][:len(ids)] = ids
    for key, values in zip(FIELDS, (mag, dust, host.clip(0, 1))):
        row[key][:len(ids)] = values[ids]
    validate(row[None], np.array([mag.size]))
    return row


def validate(values, source_counts):
    """Check order, padding and range without allocating another catalog."""
    if values.dtype != DTYPE or values.shape != (len(source_counts), MAX_DRAWS):
        raise ValueError("Invalid NUTS selection array schema")
    for start in range(0, len(values), 512):
        block = values[start:start + 512]
        count = np.asarray(source_counts[start:start + 512])[:, None]
        ix = block["posterior_index"]
        valid = np.arange(MAX_DRAWS) < count
        if (np.any(valid & ((ix < 0) | (ix >= count))) or
                np.any(valid[:, 1:] & (ix[:, 1:] <= ix[:, :-1])) or
                np.any(ix[~valid] != -1)):
            raise ValueError("NUTS selection indices are missing or out of order")
        for key in FIELDS:
            x = block[key]
            if not np.isfinite(x[valid]).all() or not np.isnan(x[~valid]).all():
                raise ValueError(f"Invalid NUTS selection values or padding in {key}")
        h = block[FIELDS[2]][valid]
        if np.any((h < 0) | (h > 1)) or np.any(block[FIELDS[1]][valid] < -1e-6):
            raise ValueError("Nonphysical NUTS selection host or dust draw")


def combine(parts, source_counts):
    """Do not silently drop a shard or replace its samples with independent draws."""
    if all(part is None for part in parts):
        return None
    pieces = []
    for part, counts in zip(parts, source_counts, strict=True):
        if part is None:
            if np.any(counts):
                raise ValueError("Cannot combine successful shards with and without NUTS selection draws")
            part = empty(len(counts))
        if part.dtype != DTYPE or part.shape != (len(counts), MAX_DRAWS):
            raise ValueError("Misaligned NUTS selection shard")
        pieces.append(part)
    return np.concatenate(pieces)


def write(handle, values, counts):
    if values is not None:
        validate(values, counts)
        ds = handle.create_dataset(DATASET, data=values, compression="gzip", shuffle=True)
        ds.attrs["format"] = FORMAT
        ds.attrs["source"] = "post_warmup_spectral_nuts"
        ds.attrs["host_band"] = "g_sdss"
        ds.attrs["magnitude_unit"] = "mag"


def read(handle, counts, include_draws):
    if DATASET not in handle:
        return None
    ds = handle[DATASET]
    if (ds.attrs.get("format") != FORMAT or ds.attrs.get("host_band") != "g_sdss"
            or ds.dtype != DTYPE or ds.shape != (len(counts), MAX_DRAWS)):
        raise ValueError("Incompatible NUTS selection dataset")
    if not include_draws:
        return None
    values = ds[...]
    validate(values, counts)
    return values
