import h5py
import os
import numpy as np
import jax
import jax.numpy as jnp
import secrets
import subprocess

prefix = os.environ.get('PREFIX', "test")
suffix = os.environ.get('SUFFIX', "test")

import logging

from qvc.provenance import merge_history, read_hdf5_provenance, write_hdf5_provenance
from qvc.light_curve.posterior_draws import (
    LIGHT_CURVE_POSTERIOR_DRAW_PAYLOAD_KEY,
    compact_log_sigma_tau_posterior_draws,
    stack_light_curve_posterior_draw_payloads,
    write_light_curve_posterior_draw_group,
)

logging.basicConfig(
    format='%(asctime)s - %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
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
BALMER_EDGE_REST_WAVELENGTH = 3646.0
BALMER_EDGE_ATTENUATION_WIDTH = 250.0
BALMER_EDGE_SUMMARY_WEIGHT_MIN = 0.05
DEFAULT_SURVEY_NAMES = ("sdss", "ps1", "ztf")


import os
import jax.numpy as jnp
from datetime import datetime

import numpy as np


_GIT_COMMIT_SENTINEL = object()
_GIT_COMMIT_CACHE = _GIT_COMMIT_SENTINEL
_RUN_METADATA_KEYS = {"git_commit", "run_datetime"}


def _balmer_continuum_weight(
    lam_rf,
    transition=BALMER_EDGE_REST_WAVELENGTH,
    width=BALMER_EDGE_ATTENUATION_WIDTH,
):
    """Match the smooth Balmer-edge attenuation used during fitting."""

    lam_rf = np.asarray(lam_rf, dtype=float)
    return 1.0 / (1.0 + np.exp((lam_rf - transition) / width))


def _get_current_git_commit():
    """
    Resolve current git commit hash once per process.
    Returns an empty string when unavailable.
    """
    global _GIT_COMMIT_CACHE
    if _GIT_COMMIT_CACHE is not _GIT_COMMIT_SENTINEL:
        return _GIT_COMMIT_CACHE

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(__file__),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _GIT_COMMIT_CACHE = proc.stdout.strip()
    except Exception as exc:
        logging.warning("Could not resolve git commit for HDF5 metadata: %s", exc)
        _GIT_COMMIT_CACHE = ""
    return _GIT_COMMIT_CACHE


def _current_local_datetime_iso8601():
    """
    Return local datetime with timezone offset in ISO8601 format.
    Example: 2026-03-19T16:14:33-04:00
    """
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_hdf5_run_metadata(hdf):
    """
    Write run metadata as root-level scalar datasets.
    """
    string_dt = h5py.string_dtype(encoding="utf-8")
    metadata = {
        "git_commit": _get_current_git_commit(),
        "run_datetime": _current_local_datetime_iso8601(),
    }

    for key, value in metadata.items():
        if key in hdf:
            del hdf[key]
        hdf.create_dataset(key, data=np.asarray(value, dtype=string_dt), dtype=string_dt)

def pad_batch(batch_data, nBands):
    """
    Pads each object's time, band, y, and yerr arrays to the max length in the batch.
    Returns a jax array of shape (batch_size, N_max, 4) with columns:
    0 = t, 1 = b, 2 = y, 3 = yerr
    """
    import jax.numpy as jnp

    lengths = np.array([len(obj["X"][0]) for obj in batch_data], dtype=int)
    N_max = int(lengths.max())
    B = len(batch_data)

    arr = np.zeros((B, N_max, 4), dtype=float)
    arr[..., 1] = 0      # band default
    arr[..., 3] = 999.0    # yerr default

    for i, obj in enumerate(batch_data):
        t = np.asarray(obj["X"][0])
        b = np.asarray(obj["X"][1])
        y = np.asarray(obj["y"])
        yerr = np.asarray(obj["yerr"])
        n = len(t)
        arr[i, :n, 0] = t
        arr[i, :n, 1] = b
        arr[i, :n, 2] = y
        arr[i, :n, 3] = yerr

    return jnp.array(arr)

import logging
import warnings
import numpy as np

def select_samples_for_object_per_chain(samples_per_chain, obj_index, universal_params):
    """
    Select samples for a specific object from per-chain samples.
    
    Parameters
    ----------
    samples_per_chain : dict
        Dictionary of samples grouped by chain. 
        Keys are parameter names, values have shape (n_chains, n_draws, ...) 
    obj_index : int
        Index of the object to select samples for.
    universal_params : list
        List of universal parameter names to keep (same across objects).

    Returns
    -------
    dict
        Dictionary with selected samples for the object, preserving chain structure.
    """
    obj_samples = {
        k: v[:, :, obj_index] if (k not in universal_params and v.ndim > 2 and not k.startswith('_')) else v
        for k, v in samples_per_chain.items()
    }

    # Print shapes for inspection
    logging.debug(
        "Selected object samples per chain: " 
        + ", ".join(f"{k}={v.shape}" for k, v in obj_samples.items())
    )

    return obj_samples


def flatten_per_chain_samples_per_band(samples_per_chain, bands, survey_names=None):
    """
    Flatten per-chain samples for each band.
    
    Parameters
    ----------
    samples_per_chain : dict
        Dictionary of samples grouped by chain. 
        Keys are parameter names, values have shape (n_chains, n_draws, ...).
    bands : list
        List of bands to flatten.

    Returns
    -------
    dict
        Dictionary with flattened samples for each band, preserving chain structure.
    """
    internal_skip_keys = {
        "log_kernel_param",
        "log_jitter_active",
        "survey_delta_mag_active",
        "seeing_mean_slope_active",
        "seeing_scatter_slope_active",
        "linear_trend_band_offset_raw",
    }
    flattened_samples = {}
    for k, v in samples_per_chain.items():
        if k.startswith('_') or k in internal_skip_keys:
            continue  # Skip metadata keys
        logging.debug(f"flatten_per_chain: {k} shape={getattr(v, 'shape', None)}")
        if v.ndim == 0:
            continue
        if v.ndim == 2:
            flattened_samples[k] = v
        elif v.ndim == 3:
            if v.shape[-1] == len(bands):
                for i, band in enumerate(bands):
                    flattened_samples[f"{k}_{band}"] = v[:, :, i]
            else:
                raise ValueError(f"Unexpected band dimension for {k}: {v.shape} vs bands={len(bands)}")
        elif v.ndim == 4:
            if survey_names is None:
                if v.shape[-1] == len(DEFAULT_SURVEY_NAMES):
                    survey_names = DEFAULT_SURVEY_NAMES
                else:
                    survey_names = tuple(f"survey{j}" for j in range(v.shape[-1]))
            if v.shape[-2:] != (len(bands), len(survey_names)):
                raise ValueError(
                    f"Unexpected band/survey dimensions for {k}: {v.shape} "
                    f"vs bands={len(bands)}, surveys={0 if survey_names is None else len(survey_names)}"
                )
            for i, band in enumerate(bands):
                for j, survey in enumerate(survey_names):
                    flattened_samples[f"{k}_{band}_{survey}"] = v[:, :, i, j]
        else:
            raise ValueError(f"Unexpected shape for {k}: {v.shape}")
    return flattened_samples

def select_samples_for_object(samples_flat, obj_index, universal_params):
    """
    Select samples for a specific object from flat samples.
    
    Parameters
    ----------
    samples_flat : dict
        Dictionary of flat samples with keys as parameter names.
    obj_index : int
        Index of the object to select samples for.
    universal_params : list
        List of universal parameter names to keep.

    Returns
    -------
    dict
        Dictionary with selected samples for the object.
    """
    obj_samples = {}
    for k, v in samples_flat.items():
        if k.startswith('_'):
            continue  # Skip metadata keys
        try:
            if k in universal_params:
                obj_samples[k] = v
            else:
                obj_samples[k] = v[:, obj_index]
        except Exception as e:
            logging.error(f"Error selecting samples for {k} with shape {getattr(v, 'shape', None)}: {e}")
            raise

    # Print shapes for inspection
    logging.debug("Selected object samples: " + ", ".join(f"{k}={v.shape}" for k, v in obj_samples.items()))

    return obj_samples

def flatten_flat_samples_per_band(samples_flat, bands, survey_names=None):
    """
    Flatten flat samples for each band.
    
    Parameters
    ----------
    samples_flat : dict
        Dictionary of flat samples with keys as parameter names.
    bands : list
        List of bands to flatten.

    Returns
    -------
    dict
        Dictionary with flattened samples for each band.
    """
    internal_skip_keys = {
        "log_kernel_param",
        "log_jitter_active",
        "survey_delta_mag_active",
        "seeing_mean_slope_active",
        "seeing_scatter_slope_active",
        "linear_trend_band_offset_raw",
    }
    flattened_samples = {}
    for k, v in samples_flat.items():
        if k.startswith('_') or k in internal_skip_keys:
            continue  # Skip metadata keys
        if v.ndim == 0:
            continue
        if v.ndim == 1:
            flattened_samples[k] = v
        elif v.ndim == 2:
            if v.shape[-1] != len(bands):
                raise ValueError(f"Unexpected band dimension for {k}: {v.shape} vs bands={len(bands)}")
            for i, band in enumerate(bands):
                flattened_samples[f"{k}_{band}"] = v[:, i]
        elif v.ndim == 3:
            if survey_names is None:
                if v.shape[-1] == len(DEFAULT_SURVEY_NAMES):
                    survey_names = DEFAULT_SURVEY_NAMES
                else:
                    survey_names = tuple(f"survey{j}" for j in range(v.shape[-1]))
            if v.shape[-2:] != (len(bands), len(survey_names)):
                raise ValueError(
                    f"Unexpected band/survey dimensions for {k}: {v.shape} "
                    f"vs bands={len(bands)}, surveys={0 if survey_names is None else len(survey_names)}"
                )
            for i, band in enumerate(bands):
                for j, survey in enumerate(survey_names):
                    flattened_samples[f"{k}_{band}_{survey}"] = v[:, i, j]
        else:
            raise ValueError(f"Unexpected shape for {k}: {v.shape}") 
    return flattened_samples


def clean_grouped_samples(samples_grouped, obj_index, batch_data_len):
    raise NotImplementedError("clean_grouped_samples is not implemented yet.")
    """
    Clean grouped samples (group_by_chain=True) in your style:
    - Universal params kept as-is (flattened over chains)
    - Object-specific params indexed [:, :, i]
    """
    universal_keys = ['eta_sigma', 'eta_tau']

    # Print shapes for inspection
    for k, v in samples_grouped.items():
        print(f"{k}={v.shape}", end='; ')

    obj_samples_clean = dict()
    for k, v in samples_grouped.items():
        if k.startswith('_'):
            continue  # Skip metadata keys
        arr = np.asarray(v)  # shape: (n_chains, n_samples[, ...])

        # Flatten chains into single axis first: (n_samples_total, ...)
        arr = arr.reshape(-1, *arr.shape[2:])

        # Select per-object slice if needed
        if arr.ndim == 2 and arr.shape[1] == batch_data_len:
            arr = arr[:, obj_index]
        elif arr.ndim == 3 and arr.shape[1] == batch_data_len:
            arr = arr[:, obj_index, :]

        # Flatten dimensions for plotting
        if arr.ndim == 1:
            obj_samples_clean[k] = arr
        elif arr.ndim == 2:
            print("Flattening 2D array for parameter:", k)
            print("Shape before flattening:", arr.shape)
            for j in range(arr.shape[1]):
                obj_samples_clean[f"{k}_{j}"] = arr[:, j]

    return obj_samples_clean
def modify_h5_file(save_file_path, s82_objs):
    with h5py.File(save_file_path, "a") as hdf:  # Open in append mode to modify
        for object_id in hdf.keys():  # Iterate through every object in the HDF5 file
            group = hdf[object_id]

            # Delete specified keys if they exist
            for key in ["mags", "times", "magerrs"]:
                if key in group:
                    del group[key]


def sdss_bands_affected_by_lya(z, buffer=0.0):
    """
    SDSS ugriz bands whose *rest-frame blue edge* falls below 1216+buffer Å,
    i.e., likely contaminated by Lyα line/forest.

    Args:
        z (float): source redshift
        buffer (float): safety margin in Å (typ. 50–200)

    Returns:
        list[str]: bands to drop (contaminated)
    """
    # SDSS (full transmission) edges in observed Å (λ_min, λ_max)
    edges_obs = {
        "u": (3055.11, 4030.64),
        "g": (3797.64, 5553.04),
        "r": (5418.23, 6994.42),
        "i": (6692.41, 8400.32),
        "z": (7964.70, 10873.33),
    }

    cutoff = 1216.0 + buffer
    affected = []
    for b, (lo_obs, _hi_obs) in edges_obs.items():
        lo_rest = lo_obs / (1.0 + z)
        if lo_rest < cutoff:
            affected.append(b)
    return affected


def sdss_bands_safe_from_lya(z, buffer=100.0):
    """Complement: bands whose rest-frame blue edge is ≥ 1216+buffer Å."""
    cutoff = 1216.0 + buffer
    edges_obs = {
        "u": (3055.11, 4030.64),
        "g": (3797.64, 5553.04),
        "r": (5418.23, 6994.42),
        "i": (6692.41, 8400.32),
        "z": (7964.70, 10873.33),
    }
    return [b for b, (lo_obs, _) in edges_obs.items() if (lo_obs / (1.0 + z)) >= cutoff]


def load_all_samples_from_hdf5(file_path=None):
    """
    Load all samples from an HDF5 file.
    
    Args:
        prefix (str): Prefix used for the samples directory and filename.
        suffix (str): Suffix used in the filename.
    
    Returns:
        dict: Dictionary containing all loaded samples.
    """
    if file_path is None:
        output_dir=f"results/samples/{prefix}/"
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"all_{suffix}.h5")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"HDF5 file not found: {file_path}")

    logging.info(f"Loading all samples from {file_path}")

    samples = {}
    with h5py.File(file_path, "r") as hdf:
        for key in hdf.keys():
            if key in _RUN_METADATA_KEYS:
                continue
            samples[key] = np.array(hdf[key])

    logging.info(f"Loaded {len(samples)} datasets from {file_path}")
    return samples

def save_all_samples_to_hdf5(
    samples, *, model_variant=None, disk_order=None, fitted_bands=None
):
    """
    Save all samples to an HDF5 file
    Args:
        samples (dict): Dictionary containing MCMC samples.
    """
    output_dir=f"results/samples/{prefix}/"
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f"all_{suffix}.h5")

    logging.info(f"Saving all samples to {file_path}")

    with h5py.File(file_path, "w") as hdf:
        _write_hdf5_run_metadata(hdf)
        if model_variant is not None:
            hdf.attrs["model_variant"] = str(model_variant)
        if disk_order is not None:
            hdf.attrs["disk_order"] = int(disk_order)
        if fitted_bands is not None:
            hdf.attrs["bands"] = ",".join(map(str, fitted_bands))
        if "tau_fast_driver" in samples and "tau_slow_driver" in samples:
            hdf.attrs["log_tau_uv_definition"] = (
                "continuum_only_disk_convolved_integral_timescale_at_rest_"
                "2500A_observer_frame_natural_log"
            )
        for key, value in samples.items():
            hdf.create_dataset(key, data=value)
    logging.info(f"Saved all samples to {file_path}")
    print(f"Saved all samples to {file_path}")

def load_obj_samples_from_hdf5(object_id=None, file_path=None, *, return_metadata=False):
    """Load posterior datasets; optionally return a second dictionary of HDF5 attributes."""
    if file_path is None:
        object_id = str(object_id)
        output_dir = os.path.join("results", "samples", prefix)
        os.makedirs(output_dir, exist_ok=True)
        candidates = [
            os.path.join(output_dir, f"{object_id}.h5"),
            *[
                os.path.join(output_dir, name)
                for name in os.listdir(output_dir)
                if name.startswith(f"{object_id}_") and name.endswith(".h5")
            ],
        ]
        candidates = [candidate for candidate in candidates if os.path.exists(candidate)]
        if not candidates:
            raise FileNotFoundError(
                f"HDF5 sample file not found for object_id={object_id!r} in {output_dir}. "
                f"Searched {object_id}.h5 and {object_id}_*.h5; ignored current suffix={suffix!r}."
            )
        file_path = max(candidates, key=lambda path: (os.path.getmtime(path), os.path.basename(path)))
        logging.info(
            "Resolved object_id %s sample file by object-id search, ignoring suffix %r: %s",
            object_id,
            suffix,
            file_path,
        )

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"HDF5 file not found: {file_path}")

    logging.info(f"Loading all samples from {file_path}")

    samples = {}
    with h5py.File(file_path, "r") as hdf:
        metadata = dict(hdf.attrs)
        for key in hdf.keys():
            if key in _RUN_METADATA_KEYS:
                continue
            samples[key] = np.array(hdf[key])

    logging.info(f"Loaded {len(samples)} datasets from {file_path}")
    return (samples, metadata) if return_metadata else samples

def save_obj_samples_to_hdf5(
    samples,
    object_id,
    scalar_diagnostics=None,
    *,
    model_variant=None,
    disk_order=None,
    fitted_bands=None,
    zero_point_flags=None,
):
    """
    Save all samples to an HDF5 file, one file per object_id.

    ``zero_point_flags`` (optional): (table sha256, threshold) of the
    zero-point epoch flags the fit used, written as attributes so that
    ``--resume`` can check it; nothing is written when it is ``None`` (off).

    Args:
        samples (dict): Dictionary containing MCMC samples.
        object_id (str): The object ID for which the samples belong.
        scalar_diagnostics (dict | None): Per-object scalar fit diagnostics.
    """
    output_dir=f"results/samples/{prefix}"
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f"{object_id}_{suffix}.h5")

    logging.info(f"Saving samples for object_id {object_id} to {file_path}")

    with h5py.File(file_path, "w") as hdf:
        _write_hdf5_run_metadata(hdf)
        if model_variant is not None:
            hdf.attrs["model_variant"] = str(model_variant)
        if disk_order is not None:
            hdf.attrs["disk_order"] = int(disk_order)
        if fitted_bands is not None:
            hdf.attrs["bands"] = ",".join(map(str, fitted_bands))
        if zero_point_flags is not None:
            hdf.attrs["zero_point_flag_table_sha256"] = str(zero_point_flags[0])
            hdf.attrs["zero_point_flag_threshold"] = float(zero_point_flags[1])
        if "tau_fast_driver" in samples and "tau_slow_driver" in samples:
            hdf.attrs["log_tau_uv_definition"] = (
                "continuum_only_disk_convolved_integral_timescale_at_rest_"
                "2500A_observer_frame_natural_log"
            )
        for key, value in samples.items():
            hdf.create_dataset(key, data=value)
        from .slow_driver_diagnostics import SLOW_DIAGNOSTIC_FIELDS
        for key, value in (scalar_diagnostics or {}).items():
            if key in SLOW_DIAGNOSTIC_FIELDS:
                scalar = np.asarray(value, dtype=float)
                if scalar.ndim != 0:
                    raise ValueError(f"{key} must be scalar")
                hdf.attrs[key] = float(scalar)
            else:
                hdf.create_dataset(key, data=np.asarray(value, dtype=float))
    logging.info(f"Saved samples for object_id {object_id} to {file_path}")

def delete_file(file_path):
    """
    Delete a file if it exists.
    """
    if os.path.exists(file_path):
        os.remove(file_path)
        logging.info(f"Deleted existing file: {file_path}")
    else:
        logging.info(f"File does not exist; not deleting: {file_path}")

def save_quasar_list_hdf5(quasars, ignored_keys=None, size_threshold=1024, provenance=None):
    """
    Save a list of quasar dictionaries to a *flat columnar* HDF5 file.

    - The file is always truncated to start fresh.
    - Every field is written as a top-level dataset of length N.
    - Band-related vectors are expanded to *_u, *_g, *_r, *_i, *_z.
    - Other vectors are expanded to *_0, *_1, ...
    - Nested dicts are flattened recursively using underscore-joined keys.
    - Keys in ignored_keys or arrays larger than size_threshold are skipped.
    """
    ignored_keys = set(ignored_keys or [])
    fixed_bands = ("u", "g", "r", "i", "z")
    string_dt = h5py.string_dtype(encoding="utf-8")

    def _to_scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, bytes):
            return x.decode("utf-8", errors="replace")
        return x

    def _is_string_like(v):
        return isinstance(v, (str, bytes, np.str_, np.bytes_))

    def _is_bool_like(v):
        return isinstance(v, (bool, np.bool_))

    def _is_numeric_like(v):
        return isinstance(v, (int, float, np.integer, np.floating, np.bool_))

    def _string_fill_for(values):
        for v in values:
            if _is_string_like(v):
                return ""
        return np.nan

    def _should_expand_as_bands(base_key, arr_1d, obj_bands):
        if obj_bands is None or len(arr_1d) != len(obj_bands):
            return False
        if any(band not in fixed_bands for band in obj_bands):
            return False
        if base_key.endswith("bands") or "band" in base_key:
            return True
        if base_key in {"mags_mean", "mags_means", "mean", "cadence", "cadence_err", "number_points"}:
            return True
        if base_key.startswith(("mags_mean_", "mags_means_", "mean_", "cadence_", "number_points_")):
            return True
        return False

    def _flatten_value(row, base_key, value, obj_bands):
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                child_key = f"{base_key}_{sub_key}" if base_key else str(sub_key)
                _flatten_value(row, child_key, sub_value, obj_bands)
            return

        arr = np.asarray(value) if value is not None else np.asarray(np.nan)
        if arr.size > size_threshold:
            logging.warning(
                "Warning: Skipping key '%s' (too large: %s)",
                base_key,
                arr.size,
            )
            return

        if arr.ndim == 0:
            row[base_key] = _to_scalar(arr.reshape(-1)[0])
            return

        flat = arr.reshape(-1)
        if flat.size > 5:
            logging.warning(
                "Warning: key '%s' has vector length %d (>5); not saving.",
                base_key,
                flat.size,
            )
            return
        if flat.size == 5:
            for i, band in enumerate(fixed_bands):
                row[f"{base_key}_{band}"] = _to_scalar(flat[i])
            return
        if _should_expand_as_bands(base_key, flat, obj_bands):
            band_to_value = {band: _to_scalar(flat[i]) for i, band in enumerate(obj_bands)}
            fill_value = _string_fill_for(band_to_value.values())
            for band in fixed_bands:
                row[f"{base_key}_{band}"] = band_to_value.get(band, fill_value)
            return

        for i, v in enumerate(flat):
            row[f"{base_key}_{i}"] = _to_scalar(v)

    def _build_column(values):
        has_string = any(_is_string_like(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v)))
        if has_string:
            out = []
            for v in values:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    out.append("")
                elif isinstance(v, bytes):
                    out.append(v.decode("utf-8", errors="replace"))
                else:
                    out.append(str(v))
            return np.asarray(out, dtype=object).astype(string_dt)

        non_missing = [v for v in values if v is not None]
        if non_missing and all(_is_bool_like(v) for v in non_missing):
            out = []
            for v in values:
                if v is None:
                    out.append(False)
                else:
                    out.append(bool(v))
            return np.asarray(out, dtype=bool)

        has_numeric = any(_is_numeric_like(v) for v in values if v is not None)
        if has_numeric:
            out = []
            for v in values:
                if v is None:
                    out.append(np.nan)
                else:
                    out.append(float(v))
            return np.asarray(out, dtype=float)

        out = ["" if v is None else str(v) for v in values]
        return np.asarray(out, dtype=object).astype(string_dt)

    def _output_basename(quasars_list):
        if len(quasars_list) == 1:
            return f"{str(quasars_list[0]['object_id'])}.h5"
        timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
        token = secrets.token_hex(4)
        return f"{timestamp}_{token}.h5"

    rows = []
    total = len(quasars)
    posterior_draw_payloads = [
        quasar.get(LIGHT_CURVE_POSTERIOR_DRAW_PAYLOAD_KEY)
        for quasar in quasars
    ]
    has_posterior_draws = any(
        payload is not None for payload in posterior_draw_payloads
    )
    output_dir = f"results/data/{prefix}"
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, _output_basename(quasars))
    logging.info(f"Saving {total} quasars to {file_path}")
    previous_provenance = None
    if provenance is not None and os.path.isfile(file_path):
        try:
            previous_provenance = read_hdf5_provenance(file_path)
        except (OSError, ValueError) as exc:
            logging.warning("Could not read prior provenance from %s: %s", file_path, exc)

    for i, quasar in enumerate(quasars):
        object_id = str(quasar["object_id"])
        obj_bands = quasar.get("bands")
        if isinstance(obj_bands, np.ndarray):
            obj_bands = [str(x) for x in obj_bands.tolist()]
        elif isinstance(obj_bands, (list, tuple)):
            obj_bands = [str(x) for x in obj_bands]
        else:
            obj_bands = None

        row = {"object_id": object_id}
        for key, value in quasar.items():
            if (
                key in ignored_keys
                or key == "object_id"
                or key == LIGHT_CURVE_POSTERIOR_DRAW_PAYLOAD_KEY
            ):
                continue
            _flatten_value(row, str(key), value, obj_bands)
        rows.append(row)
        logging.info(f"{i+1}/{total}: Flattened quasar {object_id}")

    all_columns = {"object_id"}
    for row in rows:
        all_columns.update(row.keys())

    with h5py.File(file_path, "w") as hdf:
        _write_hdf5_run_metadata(hdf)
        for col in sorted(all_columns):
            values = [row.get(col, None) for row in rows]
            arr = _build_column(values)
            hdf.create_dataset(col, data=arr)

        if has_posterior_draws:
            write_light_curve_posterior_draw_group(
                hdf,
                stack_light_curve_posterior_draw_payloads(
                    posterior_draw_payloads
                ),
            )

        if provenance is not None:
            write_hdf5_provenance(hdf, merge_history(provenance, previous_provenance))

    logging.info("All quasars saved successfully.")
    return file_path

def log_broken_pl(lam, lam_s, d1, d2, ds):
    """
    Log10 of a smooth broken power-law, normalized to 0 at lam_s.
    ds is a smoothness (larger ds => smoother transition).
    This version is numerically stable and AD-friendly.
    """
    # Preconditions: lam>0, lam_s>0, ds>0 (enforce in your priors/transforms)
    ln10 = jnp.log(10.0)

    # Work in log-space: log10(x) with x=lam/lam_s
    log10x = (jnp.log(lam) - jnp.log(lam_s)) / ln10
    # a = log10(x)/ds; we need log10(1 + 10^a) stably
    a = log10x / ds
    # log10(1 + 10^a) = log(1 + exp(a*ln 10)) / ln 10, computed stably:
    log10_1p10a = jnp.logaddexp(0.0, a * ln10) / ln10

    delta = d2 - d1
    # Your original: d1*log10(x) + (delta/smooth_exp)*log10_1px - (delta/smooth_exp)*log10(2)
    # with smooth_exp=1/ds  => (delta*ds)*(...)
    log_f = d1 * log10x + (delta * ds) * (log10_1p10a - jnp.log10(2.0))
    return log_f

def log_single_pl(lam, lam_s, d, *_, **__):
    """
    Log10 of a simple power-law, normalized to 0 at lam_s.
    Slope is d everywhere.

    Notes:
    - Works for array lam/lam_s; requires lam>0, lam_s>0 (enforce upstream).
    - Uses log-space to avoid overflow in lam/lam_s.
    - Swallows extra args (*_, **__) so you can call it with the same
      signature as your broken-PL without recompiles.
    """
    ln10 = jnp.log(jnp.array(10.0, dtype=jnp.result_type(lam, lam_s, d)))
    # log10(lam/lam_s) = (log(lam) - log(lam_s)) / ln(10)
    return d * (jnp.log(lam) - jnp.log(lam_s)) / ln10

def ordered_dho_taus(tau_fast, tau_slow, *, eps=1e-12):
    """Return numerically safe fast/slow DHO timescales with fast <= slow."""

    tau_fast = np.asarray(tau_fast, dtype=float)
    tau_slow = np.asarray(tau_slow, dtype=float)
    fast = np.maximum(np.minimum(tau_fast, tau_slow), eps)
    slow = np.maximum(np.maximum(tau_fast, tau_slow), fast * (1.0 + 1e-6))
    return fast, slow


def dho_stationary_variance_factor(tau_fast, tau_slow, *, eps=1e-12):
    """Variance factor of the exact unit-RMS overdamped-SHO process at zero lag."""

    fast, slow = ordered_dho_taus(tau_fast, tau_slow, eps=eps)
    return np.ones_like(np.broadcast_arrays(fast, slow)[0], dtype=float)


def finite_draw_pairs(x, y):
    """The draw pairs (x_i, y_i) with both values finite, as two float arrays."""
    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def gaussian_rank_correlation(x, y):
    """Correlation of (x, y) from ranks: Spearman r_s converted to the Pearson correlation of a Gaussian pair,
    2 sin(pi r_s / 6). Robust to heavy tails and outliers, and consistent with widths from percentiles (both
    describe the Gaussian core of the draws).

    Only draw pairs with both values finite enter; with fewer than four such pairs the correlation is 0."""
    from scipy.stats import rankdata

    x, y = finite_draw_pairs(x, y)
    if x.size < 4:
        return 0.0
    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) <= 0 or np.std(ry) <= 0:
        return 0.0
    r_s = float(np.corrcoef(rx, ry)[0, 1])
    return float(2.0 * np.sin(np.pi * r_s / 6.0))


def regularize_cov_from_percentiles(x16, x84, y16, y84, rho, eps=1e-8):
    """Covariance of (x, y) with variances from the central 68% intervals and the correlation rho (from
    :func:`gaussian_rank_correlation` of the same draws).

    The correlation used to be the moment covariance divided by the percentile widths; that ratio exceeds 1 whenever
    the tails are heavier than Gaussian, and the clip at 1 - eps then turned well-measured correlations of about 0.9
    into an exactly degenerate (s, t) error ellipse. The clip now only guards exactly monotone draws (r_s = +-1)."""
    # 1) variance estimates from central 68% interval
    sx = 0.5 * (x84 - x16)
    sy = 0.5 * (y84 - y16)
    vx, vy = max(sx*sx, 0.0), max(sy*sy, 0.0)
    # early exit if any variance is ~0: set cov to 0
    if vx <= 0 or vy <= 0:
        return max(vx, eps), max(vy, eps), 0.0
    rho = max(min(float(rho), 1.0 - eps), -1.0 + eps)
    cov_xy_reg = rho * sx * sy
    return vx, vy, cov_xy_reg


def percentile_rank_cov(x, y, eps=1e-8):
    """(var x, var y, cov xy) of posterior draws: :func:`regularize_cov_from_percentiles` with the widths and the
    rank correlation taken from the same finite draw pairs (a non-finite value drops its pair). Without any finite
    pair all three are NaN."""
    x, y = finite_draw_pairs(x, y)
    if x.size == 0:
        return np.nan, np.nan, np.nan
    x16, x84 = np.percentile(x, [16, 84])
    y16, y84 = np.percentile(y, [16, 84])
    return regularize_cov_from_percentiles(x16, x84, y16, y84, gaussian_rank_correlation(x, y), eps=eps)


def psd_cov_from_samples(X, Y, eps=1e-12, shrink_rho=0.0):
    X = np.asarray(X); Y = np.asarray(Y)
    C = np.cov(np.vstack([X, Y]), bias=False)  # moments in the correct units
    # shrink correlation if desired
    sx = np.sqrt(max(C[0,0], eps)); sy = np.sqrt(max(C[1,1], eps))
    rho = C[0,1] / max(sx*sy, eps)
    rho = (1.0 - shrink_rho) * rho
    rho = np.clip(rho, -1.0 + eps, 1.0 - eps)
    C = np.array([[sx*sx, rho*sx*sy],[rho*sx*sy, sy*sy]])
    return C

def process_samples(
    flat_samples,
    data,
    bands,
    percentiles=[16, 50, 84],
    *,
    model_variant=None,
    disk_order=3,
    erlang_order=3,
):
    """
    Generalized processing of MCMC samples for arbitrary parameters and bands.

    Args:
        flat_samples (dict): Dictionary of flat MCMC samples, each value is (n_samples,).
        data (dict): Data dictionary, must contain 'object_id', 'z', and 'clean_bands'.
        percentiles (list): Percentiles for summary statistics.

    Returns:
        dict: Summary statistics for all parameters and bands.
    """

    def sym_percentile(x, p=percentiles, axis=0):
        # Non-finite draws are left out (per parameter, per column along ``axis``); NaN only without any finite
        # draw. All-finite draws take the plain np.percentile path, so their summaries are unchanged.
        x = np.asarray(x)
        finite = np.isfinite(x)
        if finite.all():
            lower, median, upper = np.percentile(x, p, axis=axis)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN slice: NaN, as documented
                lower, median, upper = np.nanpercentile(np.where(finite, x, np.nan), p, axis=axis)
        return median, 0.5 * (upper - lower)

    lam_rf_kept = np.asarray([lambda_pivot[band] / (1.0 + data['z']) for band in bands], dtype=float)
    lambda_center_rf = float(np.exp(np.mean(np.log(lam_rf_kept)))) if len(lam_rf_kept) > 0 else np.nan

    result = dict(
        object_id=data['object_id'],
        z=data['z'],
        lambda_center_rf=lambda_center_rf,
        n_bands_kept=len(bands),
        bands_kept=",".join(bands),
    )

    internal_skip_keys = {
        "log_sigma_center0",
        "log_tau_slow_center0",
        "log_tau_fast_center0",
        "log_jitter_active",
    }
    internal_skip_prefixes = (
        "dlog_amp_blr_raw",
        "dlog_amp_blr2_raw",
        "log_lag_blr_raw",
        "log_lag_blr2_raw",
    )

    # per flat param computation
    for k, v in flat_samples.items():
        if model_variant == "shared_latent_blr" and k == "eta_tau":
            continue
        if k in internal_skip_keys or any(k.startswith(prefix) for prefix in internal_skip_prefixes):
            continue
        if v.ndim > 1:
            logging.warning(f"Warning: {k} has shape {v.shape}, expected flat samples")
        # Convert to base 10
        if 'log_' in k:
            v = v / np.log(10)
        # Calculate median and 1-sigma error
        median, err = sym_percentile(v)
        result[k] = median
        result[f"{k}_err"] = err

    # generalized per-band computation
    # Power Law Params
    log_sigma_uv = np.asarray(flat_samples["log_sigma_uv"]) if "log_sigma_uv" in flat_samples else None
    shared_latent = model_variant == "shared_latent_blr"
    log_tau_uv = np.asarray(flat_samples["log_tau_uv"]) if "log_tau_uv" in flat_samples else None
    log_tau_fast_uv = np.asarray(flat_samples["log_tau_fast_uv"]) if "log_tau_fast_uv" in flat_samples else None
    has_fast_pole = log_tau_fast_uv is not None
    eta_sigma = np.asarray(flat_samples["eta_sigma"])
    eta_tau = None if shared_latent else np.asarray(flat_samples["eta_tau"])
    lambda_ref = 2500
    lam_ref_arr = np.full_like(eta_sigma, lambda_ref, dtype=float)

    if shared_latent:
        from qvc.light_curve.multiband_model_shared_latent_blr import (
            continuum_effective_timescale,
        )

        required = ("tau_fast_driver", "tau_slow_driver", "lag0")
        missing = [key for key in required if key not in flat_samples]
        if missing:
            raise KeyError(
                "Missing shared-latent samples required for the 2500 A "
                f"continuum timescale: {missing}."
            )
        tau_fast_driver = np.asarray(flat_samples["tau_fast_driver"], dtype=float)
        tau_slow_driver = np.asarray(flat_samples["tau_slow_driver"], dtype=float)
        lag0_draws = np.asarray(flat_samples["lag0"], dtype=float)
        lag_disk_2500 = lag0_draws * (2500.0 / lambda_center_rf) ** (4.0 / 3.0)
        effective_tau_uv_obs = np.asarray(
            jax.jit(
                jax.vmap(
                    lambda tf, ts, lag: continuum_effective_timescale(
                        tf,
                        ts,
                        lag,
                        disk_order=int(disk_order),
                    )
                )
            )(
                jnp.asarray(tau_fast_driver),
                jnp.asarray(tau_slow_driver),
                jnp.asarray(lag_disk_2500),
            )
        )
        log_tau_uv = np.log(effective_tau_uv_obs)
        log_tau_driver_rf = np.log10(tau_fast_driver + tau_slow_driver) - np.log10(
            1.0 + data["z"]
        )
        log_tau_driver_fast_rf = np.log10(tau_fast_driver) - np.log10(1.0 + data["z"])
        log_tau_driver_slow_rf = np.log10(tau_slow_driver) - np.log10(1.0 + data["z"])

    if "eta_sigma" not in result:
        result["eta_sigma"], result["eta_sigma_err"] = sym_percentile(eta_sigma)
    if not shared_latent and "eta_tau" not in result:
        result["eta_tau"], result["eta_tau_err"] = sym_percentile(eta_tau)

    if "log_sigma_uv" not in result:
        result["log_sigma_uv"], result["log_sigma_uv_err"] = sym_percentile(log_sigma_uv / np.log(10))
    if "log_sigma_fast_uv" not in result:
        result["log_sigma_fast_uv"], result["log_sigma_fast_uv_err"] = sym_percentile(log_sigma_uv / np.log(10))
    if shared_latent:
        # Always replace any legacy/base-driver value carried by input samples.
        # Under this model variant the public quantity is the synthetic,
        # continuum-only 2500 A integral-correlation timescale.
        result["log_tau_uv"], result["log_tau_uv_err"] = sym_percentile(
            log_tau_uv / np.log(10)
        )
    elif "log_tau_uv" not in result:
        result["log_tau_uv"], result["log_tau_uv_err"] = sym_percentile(log_tau_uv / np.log(10))
    if has_fast_pole and not shared_latent and "log_tau_fast_uv" not in result:
        result["log_tau_fast_uv"], result["log_tau_fast_uv_err"] = sym_percentile(log_tau_fast_uv / np.log(10))
    samples_log_tau_uv_rf = log_tau_uv / np.log(10) - np.log10(1 + data['z'])
    if not shared_latent:
        samples_log_tau_uv_rf = samples_log_tau_uv_rf + log_single_pl(
            lambda_ref,
            lam_ref_arr,
            eta_tau,
        )
    result["log_tau_uv_rf"], result["log_tau_uv_rf_err"] = sym_percentile(samples_log_tau_uv_rf)
    if has_fast_pole and not shared_latent:
        samples_log_tau_fast_uv_rf = log_tau_fast_uv / np.log(10) - np.log10(1 + data['z']) + log_single_pl(lambda_ref, lam_ref_arr, eta_tau)
        result["log_tau_fast_uv_rf"], result["log_tau_fast_uv_rf_err"] = sym_percentile(samples_log_tau_fast_uv_rf)
    if shared_latent:
        result["log_tau_driver_rf"], result["log_tau_driver_rf_err"] = sym_percentile(
            log_tau_driver_rf
        )
        result["log_tau_driver_fast_rf"], result["log_tau_driver_fast_rf_err"] = sym_percentile(
            log_tau_driver_fast_rf
        )
        result["log_tau_driver_slow_rf"], result["log_tau_driver_slow_rf_err"] = sym_percentile(
            log_tau_driver_slow_rf
        )

    log_sigma_band = []
    for band in bands:
        lam_eff = lambda_pivot[band] / (1 + data['z'])
        val = log_sigma_uv / np.log(10) + log_single_pl(lam_eff, lam_ref_arr, eta_sigma)
        log_sigma_band.append(val)
    log_sigma_band = np.array(log_sigma_band).T

    log_tau_band = None
    if not shared_latent:
        log_tau_band = []
        for band in bands:
            lam_eff = lambda_pivot[band] / (1 + data['z'])
            val = log_tau_uv / np.log(10) - np.log10(1 + data['z']) + log_single_pl(lam_eff, lam_ref_arr, eta_tau)
            log_tau_band.append(val)
        log_tau_band = np.array(log_tau_band).T

    if model_variant == "shared_latent_blr":
        from qvc.light_curve.multiband_model_shared_latent_blr import (
            SharedLatentDiskBLRQS,
        )

        required = [
            "tau_fast_driver",
            "tau_slow_driver",
            *(f"lag_disk_{band}" for band in bands),
            *(f"lag_blr_{band}" for band in bands),
            *(f"amp_cont_relflux_{band}" for band in bands),
            *(f"amp_blr_relflux_{band}" for band in bands),
        ]
        missing = [key for key in required if key not in flat_samples]
        if missing:
            raise KeyError(
                "Missing shared-latent samples required for effective tau: "
                + ", ".join(missing)
            )

        tau_fast_draws = np.asarray(flat_samples["tau_fast_driver"])
        tau_slow_draws = np.asarray(flat_samples["tau_slow_driver"])
        lag_disk_draws = np.column_stack(
            [np.asarray(flat_samples[f"lag_disk_{band}"]) for band in bands]
        )
        lag_blr_draws = np.column_stack(
            [np.asarray(flat_samples[f"lag_blr_{band}"]) for band in bands]
        )
        amp_cont_draws = np.column_stack(
            [np.asarray(flat_samples[f"amp_cont_relflux_{band}"]) for band in bands]
        )
        amp_blr_draws = np.column_stack(
            [np.asarray(flat_samples[f"amp_blr_relflux_{band}"]) for band in bands]
        )
        # Component-echo fits add shared Fe II and Balmer-continuum echoes.
        echo_draws = {}
        for name, lag_stem, amp_stem in (
            ("feii", "lag_feii", "amp_feii_relflux"),
            ("bc", "lag_bc_shared", "amp_bc_shared_relflux"),
        ):
            lag_key = f"{lag_stem}_{bands[0]}"
            amp_keys = [f"{amp_stem}_{band}" for band in bands]
            if lag_key in flat_samples and all(key in flat_samples for key in amp_keys):
                echo_draws[f"lag_{name}"] = jnp.asarray(flat_samples[lag_key])[:, None]
                echo_draws[f"amp_{name}"] = jnp.asarray(
                    np.column_stack([np.asarray(flat_samples[key]) for key in amp_keys])
                )

        def band_moments_one(
            tau_fast, tau_slow, lag_disk, lag_blr, amp_cont, amp_blr, echoes
        ):
            kernel = SharedLatentDiskBLRQS(
                tau_fast=jnp.atleast_1d(tau_fast),
                tau_slow=jnp.atleast_1d(tau_slow),
                lag_disk=lag_disk,
                lag_blr=lag_blr,
                amp_cont=amp_cont,
                amp_blr=amp_blr,
                **echoes,
                disk_order=int(disk_order),
                blr_order=int(erlang_order),
            )
            return (
                kernel.effective_timescales(),
                kernel.stationary_rms(),
                kernel.continuum_effective_timescales(),
            )

        effective_tau_obs, total_rms_relflux, continuum_tau_obs = (
            np.asarray(value)
            for value in jax.jit(jax.vmap(band_moments_one))(
                jnp.asarray(tau_fast_draws),
                jnp.asarray(tau_slow_draws),
                jnp.asarray(lag_disk_draws),
                jnp.asarray(lag_blr_draws),
                jnp.asarray(amp_cont_draws),
                jnp.asarray(amp_blr_draws),
                echo_draws,
            )
        )
        log_tau_band = np.log10(effective_tau_obs) - np.log10(1.0 + data["z"])
        log_tau_cont_band_rf = np.log10(continuum_tau_obs) - np.log10(
            1.0 + data["z"]
        )
        log_sigma_total_rms_band = np.log10(
            total_rms_relflux * (2.5 / np.log(10.0))
        )

    log_tau_fast_band = None
    if has_fast_pole and not shared_latent:
        fast_by_band = []
        for band in bands:
            lam_eff = lambda_pivot[band] / (1 + data['z'])
            val = log_tau_fast_uv / np.log(10) - np.log10(1 + data['z']) + log_single_pl(lam_eff, lam_ref_arr, eta_tau)
            fast_by_band.append(val)
        log_tau_fast_band = np.array(fast_by_band).T

    # Both retained continuum kernels normalize amp_cont to stationary RMS.
    sigma_rms_band = np.asarray(log_sigma_band)

    for i, band in enumerate(bands):
        median, err = sym_percentile(log_sigma_band[:, i])
        result[f"log_sigma_band_{band}"] = median
        result[f"log_sigma_band_{band}_err"] = err
        median, err = sym_percentile(sigma_rms_band[:, i])
        result[f"log_sigma_rms_band_{band}"] = median
        result[f"log_sigma_rms_band_{band}_err"] = err
        if model_variant == "shared_latent_blr":
            median, err = sym_percentile(log_sigma_total_rms_band[:, i])
            result[f"log_sigma_total_rms_band_{band}"] = median
            result[f"log_sigma_total_rms_band_{band}_err"] = err
        median, err = sym_percentile(log_tau_band[:, i])
        result[f"log_tau_band_{band}_RF"] = median
        result[f"log_tau_band_{band}_RF_err"] = err
        if model_variant == "shared_latent_blr":
            result[f"log_tau_effective_{band}_RF"] = median
            result[f"log_tau_effective_{band}_RF_err"] = err
        if has_fast_pole and not shared_latent:
            median, err = sym_percentile(log_tau_fast_band[:, i])
            result[f"log_tau_fast_band_{band}_RF"] = median
            result[f"log_tau_fast_band_{band}_RF_err"] = err
        lag_disk_key = f"lag_disk_{band}"
        if lag_disk_key in flat_samples:
            lag_disk = np.asarray(flat_samples[lag_disk_key], dtype=float)
            valid_disk = np.isfinite(lag_disk) & (lag_disk > 0.0)
            if np.any(valid_disk):
                log_lag_disk_rf = (
                    np.log10(lag_disk[valid_disk]) - np.log10(1.0 + data["z"])
                )
                median, err = sym_percentile(log_lag_disk_rf)
                result[f"log_lag_disk_{band}_RF"] = median
                result[f"log_lag_disk_{band}_RF_err"] = err
        for lag_suffix in ("", "2"):
            log_lag_blr_key = f"log_lag_blr{lag_suffix}_{band}"
            if log_lag_blr_key in flat_samples:
                samples_log_lag_blr_rf = (
                    np.asarray(flat_samples[log_lag_blr_key]) / np.log(10) - np.log10(1 + data['z'])
                )
                median, err = sym_percentile(samples_log_lag_blr_rf)
                result[f"log_lag_blr{lag_suffix}_{band}_RF"] = median
                result[f"log_lag_blr{lag_suffix}_{band}_RF_err"] = err
        lag_bc_key = f"lag_bc_{band}"
        lam_eff = lambda_pivot[band] / (1.0 + data['z'])
        bc_weight = float(_balmer_continuum_weight(lam_eff))
        result[f"bc_weight_{band}"] = bc_weight
        if lag_bc_key in flat_samples and bc_weight > BALMER_EDGE_SUMMARY_WEIGHT_MIN:
            samples_lag_bc = np.asarray(flat_samples[lag_bc_key], dtype=float)
            mask_bc = np.isfinite(samples_lag_bc) & (samples_lag_bc > 0.0)
            if np.any(mask_bc):
                samples_log_lag_bc_rf = np.log10(samples_lag_bc[mask_bc]) - np.log10(1 + data['z'])
                median, err = sym_percentile(samples_log_lag_bc_rf)
                result[f"log_lag_bc_{band}_RF"] = median
                result[f"log_lag_bc_{band}_RF_err"] = err

    samples_log_sigma_uv = log_sigma_uv / np.log(10)

    vx, vy, cov_log_sigma_tau_reg = percentile_rank_cov(samples_log_sigma_uv, samples_log_tau_uv_rf)
    result['cov_log_sigma_uv_log_tau_uv_rf'] = cov_log_sigma_tau_reg
    print("Regularized covariance: ", cov_log_sigma_tau_reg)

    C_old = psd_cov_from_samples(samples_log_sigma_uv, samples_log_tau_uv_rf, shrink_rho=0.05)
    _, _, sxy_old = C_old[0,0], C_old[1,1], C_old[0,1]
    result['log_sigma_uv_log_tau_uv_rf_cov_psd_old'] = sxy_old
    print("Old PSD covariance: ", sxy_old)

    result['log_sigma_uv_log_tau_uv_rf_cov_psd'] = cov_log_sigma_tau_reg
    result['log_sigma_uv_std_psd'] = np.sqrt(vx)
    result['log_tau_uv_rf_std_psd'] = np.sqrt(vy)
    print("Hubble covariance term: ", cov_log_sigma_tau_reg)
    print("Hubble std terms: ", np.sqrt(vx), np.sqrt(vy))

    if not shared_latent:
        log_tau_cont_band_rf = log_tau_band

    result[LIGHT_CURVE_POSTERIOR_DRAW_PAYLOAD_KEY] = (
        compact_log_sigma_tau_posterior_draws(
            log_sigma_uv,
            log_tau_uv,
            log_sigma_band={
                band: log_sigma_band[:, index]
                for index, band in enumerate(bands)
            },
            log_tau_cont_band_rf={
                band: log_tau_cont_band_rf[:, index]
                for index, band in enumerate(bands)
            },
            bands=bands,
            redshift=data["z"],
            object_id=data["object_id"],
            selection_seed=0,
            disk_order=int(disk_order) if shared_latent else 0,
        )
    )

    return result

def safe_log_jitter_mean(obj_row):
    # obj_row[:,3] is yerr after padding
    yerr = jnp.array(obj_row[:, 3])
    good = yerr < 10.0
    # fallback prior mean jitter if no "good" points exist
    fallback = jnp.log(0.05)  # pick something conservative in log space
    m = jnp.where(good.any(), jnp.log(jnp.mean(yerr[good])), fallback)
    # return a length-5 vector (one per band)
    return jnp.full(5, 1e-6) + m

def resort_by_kernel_key(obj_matrix_np: np.ndarray) -> np.ndarray:
    """Resort a padded object's matrix by the kernel's coord_to_sortable key."""
    # obj_matrix columns: [time, band, y, yerr]
    t = obj_matrix_np[:, 0]
    b = obj_matrix_np[:, 1].astype(t.dtype, copy=False)
    eps = 10.0 * np.finfo(t.dtype).eps
    key = t + b * eps
    order = np.argsort(key, kind="mergesort")  # stable
    return obj_matrix_np[order]

def summarize_fake_true_vs_recovered(
    obj,
    diagnostics,
    compare_pairs=None,
):
    """
    Parameters
    ----------
    obj : dict
        Holds true (ground-truth) values, e.g. obj['alpha_sigma'], obj['log_tau_fake'] (natural log), etc.
    samples : Mapping[str, array_like]
        Posterior draws for recovered params, e.g. samples['eta_sigma'], samples['log_tau_uv'], ...
    diagnostics : Mapping[str, float]
        Diagnostics such as rhat stored under f"{param}_rhat".
    compare_pairs : list of tuples, optional
        Each tuple is (inj_key, rec_key) or (inj_key, rec_key, transform, label).
        - inj_key: key in obj for true value.
        - rec_key: key in samples for posterior draws.
        - transform: optional function to apply to both true and recovered values for display.
        - label: optional label for display (defaults to inj_key if not provided).
    """
    # ANSI colors
    _GREEN = "\033[92m"
    _YELLOW = "\033[93m"
    _RED = "\033[91m"
    _RESET = "\033[0m"


    def _in_bounds(val, p16, p84):
        center = 0.5 * (p16 + p84)
        half_1sigma = 0.5 * (p84 - p16)
        half_2sigma = 2.0 * half_1sigma
        in_1sigma = (center - half_1sigma) <= val <= (center + half_1sigma)
        in_2sigma = (center - half_2sigma) <= val <= (center + half_2sigma)
        return in_1sigma, in_2sigma, center, half_1sigma

    def _colorize(text, in_1sigma, in_2sigma):
        if in_1sigma:
            return f"{_GREEN}{text}{_RESET}"
        elif in_2sigma:
            return f"{_YELLOW}{text}{_RESET}"
        else:
            return f"{_RED}{text}{_RESET}"

    # Header
    print(f"[INJECT FAKE] Object {obj.get('object_id', '<?>')}:")
    # One line per requested comparison
    for r in compare_pairs:
        if len(r) == 2:
            inj_key, rec_key = r
            transform = lambda x: x  # identity
            label = rec_key
        elif len(r) == 3:
            inj_key, rec_key, label = r
        else:
            raise ValueError("compare_pairs entries must be (inj_key, rec_key) or (inj_key, rec_key, label)")
            
        # true value (from obj)
        if inj_key not in obj:
            print(f"  {label}: true=<?> (missing '{inj_key}'), recovered=<?> (key '{rec_key}')")
            continue
        true_val = obj[inj_key]

        # recovered: posterior draws in samples[rec_key]
        if rec_key not in obj:
            print(f"  {label}: true=<?> (key '{inj_key}'), recovered=<?> (missing '{rec_key}')")
            continue
            
        # optional transform for *display* (applies to true, median, bounds, and ±)
        median = obj[rec_key]
        half_1sigma_disp = obj[rec_key + "_err"]
        p16_disp, p84_disp = median - half_1sigma_disp, median + half_1sigma_disp

        in_1sigma, in_2sigma, _, _ = _in_bounds(true_val, p16_disp, p84_disp)
        colored_med = _colorize(f"{median:.3f}", in_1sigma, in_2sigma)

        rhat_key = f"{rec_key}_rhat"
        if rec_key == "log_tau_uv":
            rhat_key = "log_tau_uv_rf_rhat"
        rhat = diagnostics.get(rhat_key, np.nan)
        print(
            f"   {label}: true = {true_val:.3f}, "
            f"recovered = {colored_med} ± {half_1sigma_disp:.3f} "
            f"(in 1σ: {in_1sigma}, in 2σ: {in_2sigma}, rhat={rhat:.3f})"
        )
