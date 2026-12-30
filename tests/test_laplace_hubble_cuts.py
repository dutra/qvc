"""Tier-1 spectral R-hat cuts and --fit-method laplace rows.

Laplace draws have no chains, so their m_2500 R-hat columns are NaN. Those two cuts pass
NaN only for rows whose fit_method is "laplace"; NUTS rows, rows without fit_method and
finite values are cut exactly as before.
"""
import h5py
import numpy as np
import pandas as pd

from qvc.hubble.cuts import AGN_TIER1_FIT_QUALITY_CUTS, NO_CHAIN_EXEMPT_RHAT_COLUMNS
from qvc.hubble.hubble_utils import _scalar_parameter_cut_mask
from qvc.hubble.minimal_inputs import (
    MANIFEST_ATTR,
    SPECTRA_FIELDS,
    export_minimal_hubble_inputs,
    read_minimal_spectra_hdf5,
)

import test_hubble_minimal_inputs as M


def _bounds(column):
    (lower, upper), = [(lo, hi) for name, lo, hi in AGN_TIER1_FIT_QUALITY_CUTS if name == column]
    return lower, upper


def test_exempt_columns_are_exactly_the_tier1_spectral_rhat_cuts():
    tier1 = {name for name, _, _ in AGN_TIER1_FIT_QUALITY_CUTS}
    assert NO_CHAIN_EXEMPT_RHAT_COLUMNS == {"m_2500_dereddened_rhat", "m_2500_attenuated_model_rhat"}
    assert NO_CHAIN_EXEMPT_RHAT_COLUMNS <= tier1


def test_nan_rhat_passes_only_for_laplace_rows():
    frame = pd.DataFrame({
        "m_2500_dereddened_rhat": [np.nan, np.nan, np.nan, 1.001, 1.5, 1.5, np.nan],
        "fit_method": ["laplace", "optax+nuts", np.nan, "nuts", "nuts", "laplace", " Laplace "],
    })
    for column in NO_CHAIN_EXEMPT_RHAT_COLUMNS:
        frame[column] = frame["m_2500_dereddened_rhat"]
        mask = _scalar_parameter_cut_mask(frame, column, *_bounds(column))
        # NaN passes for Laplace rows only; a finite value is cut as before, also for Laplace.
        assert mask.tolist() == [True, False, False, True, False, False, True]


def test_without_fit_method_column_the_cut_is_unchanged():
    frame = pd.DataFrame({"m_2500_dereddened_rhat": [np.nan, 1.001, 1.5]})
    mask = _scalar_parameter_cut_mask(frame, "m_2500_dereddened_rhat", *_bounds("m_2500_dereddened_rhat"))
    assert mask.tolist() == [False, True, False]


def test_other_cuts_ignore_fit_method():
    frame = pd.DataFrame({"log_tau_uv_rf_rhat": [np.nan], "fit_method": ["laplace"]})
    assert not _scalar_parameter_cut_mask(frame, "log_tau_uv_rf_rhat", None, 1.01).any()


def test_minimal_inputs_carry_fit_method_only_when_present(tmp_path):
    light, spectra = M._write_sources(tmp_path)
    with h5py.File(spectra, "r+") as handle:
        del handle["catalog/fit_method"]
    out = tmp_path / "without.h5"
    export_minimal_hubble_inputs(light, spectra, tmp_path / "l1.h5", out)
    with h5py.File(out, "r") as handle:
        manifest = handle.attrs[MANIFEST_ATTR]
    assert "fit_method" not in manifest
    assert "fit_method" not in read_minimal_spectra_hdf5(out)

    with h5py.File(spectra, "r+") as handle:
        handle["catalog"].create_dataset("fit_method", data=["laplace"] * 3, dtype=h5py.string_dtype("utf-8"))
    out = tmp_path / "with.h5"
    export_minimal_hubble_inputs(light, spectra, tmp_path / "l2.h5", out)
    frame = read_minimal_spectra_hdf5(out)
    assert frame["fit_method"].tolist() == ["laplace", "laplace"]
    assert "fit_method" in SPECTRA_FIELDS
