"""End-to-end checks for the spectral NUTS selection sample product."""

import h5py
import numpy as np
import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as fit
from qvc.spectra import selection_draws as sd
from qvc.spectra.catalog_hdf5 import read_spectra_catalog_hdf5
from qvc.spectra.merge_results import deduplicate_h5_catalog, load_and_merge_h5


def product(n, oid, *, bad=None):
    # The ordering is intentionally unlike a conventional optical filter list.
    a = np.linspace(0.0, 0.9, n)
    h = 0.1 + 0.5 * a
    total = np.ones((n, 2))
    constant = np.full_like(total, 0.15)
    variable = total - constant - np.column_stack((a * 0.2, h))
    if bad == "total":
        total[0, 1] = 0
    if bad == "host":
        variable[0, 1] = 1
    if bad == "alignment":
        variable = variable[:-1]
    result = {"_joint_posterior_source_draw_count": n}
    return fit._nuts_selection_payload(
        result,
        {"pred_fluxes": total, "constant_agn_fluxes": constant,
         "variable_agn_fluxes": variable},
        {"m_2500_dereddened_draws": 20 - a, "a_2500_total_draws": a},
        ["i_sdss", "g_sdss"], oid, 3,
    )


@pytest.mark.parametrize("n", [1, 64, 256, 500, 512, 2000])
def test_alignment_and_budget(n):
    values = product(n, "11")
    ind = values["posterior_index"]
    valid = ind >= 0
    assert valid.sum() == min(n, 500)
    assert values.nbytes * 38000 == 304_000_000
    expected = np.linspace(0, 0.9, n)[ind[valid]]
    for name, field in zip(sd.FIELDS, (20 - expected, expected, 0.1 + 0.5 * expected)):
        np.testing.assert_allclose(values[name][valid], field, rtol=1e-6)
        assert np.isnan(values[name][~valid]).all()
    np.testing.assert_array_equal(ind, product(n, "11")["posterior_index"])
    if n > sd.MAX_DRAWS:
        assert not np.array_equal(ind, product(n, "12")["posterior_index"])
    else:
        np.testing.assert_array_equal(ind[valid], np.arange(n))


@pytest.mark.parametrize("bad", ["total", "host", "alignment"])
def test_reject_bad_predictions(bad):
    with pytest.raises(ValueError):
        product(500, "3", bad=bad)


def test_read_and_merge_with_failures(tmp_path):
    from test_spectra_merge_results import _write_v3_catalog

    paths = [tmp_path / f"{i}.h5" for i in range(2)]
    for i, path in enumerate(paths):
        # _write_v3_catalog uses 250 source draws per successful fit.
        _write_v3_catalog(path, {"object_id": [str(i), "10"]}, [0.5, None])
        assert read_spectra_catalog_hdf5(path).nuts_selection_draws is None
        data = sd.empty(2)
        data[0] = product(250, str(i))
        with h5py.File(path, "r+") as handle:
            sd.write(handle, data, [250, 0])
        assert read_spectra_catalog_hdf5(
            path, include_fraction_draws=False
        ).nuts_selection_draws is None
    merged = load_and_merge_h5(paths)
    assert len(merged.frame) == 4
    assert merged.nuts_selection_draws.shape == (4, sd.MAX_DRAWS)
    unique = deduplicate_h5_catalog(merged, ["object_id"])
    assert len(unique.frame) == 3
    counts = (unique.nuts_selection_draws["posterior_index"] >= 0).sum(axis=1)
    np.testing.assert_array_equal(counts, 250 * unique.frame.fit_ok.to_numpy())
    with h5py.File(paths[0], "r+") as handle:
        ds = handle[sd.DATASET]
        ds[0, 2] = ds[0, 1]
    with pytest.raises(ValueError, match="order"):
        read_spectra_catalog_hdf5(paths[0])


def test_mixing_incomplete_and_complete_shards_is_explicit():
    good = product(500, "9")[None]
    with pytest.raises(ValueError, match="with and without"):
        sd.combine([good, None], [[500], [250]])
    joined = sd.combine([good, None], [[500], [0]])
    assert np.all(joined[1]["posterior_index"] == -1)
    assert sd.combine([None], [[500]]) is None


def test_failure_removes_partial_sample():
    row = {"_nuts_selection_draws": product(500, "9")}
    fit._clear_compact_posterior_payloads(row)
    assert "_nuts_selection_draws" not in row
