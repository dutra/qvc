"""Per-object spectrum seeing, read by default from the seeing master file."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint


def _table():
    return pd.DataFrame(
        {
            "object_id": [11, 22],
            "sdss_name": ["a", "b"],
            "plate": [1001, 1002],
            "mjd": [50001, 50002],
            "seeing_fwhm": [1.5, 2.5],
        }
    )


def _write(tmp_path, table, suffix=".csv"):
    path = tmp_path / f"seeing{suffix}"
    if suffix == ".csv":
        table.to_csv(path, index=False)
    else:
        from astropy.table import Table

        Table.from_pandas(table).write(path)
    return path


def _records():
    # Another order than the file, with the integer and string ids that both occur.
    return [
        {"object_id": "22", "plate": 1002, "mjd": 50002},
        {"object_id": "11", "plate": 1001, "mjd": 50001},
    ]


@pytest.mark.parametrize("suffix", [".csv", ".fits"])
def test_seeing_is_matched_by_object_id(tmp_path, suffix):
    records = _records()
    joint.add_spectrum_seeing(records, _write(tmp_path, _table(), suffix))
    assert [rec["_joint_spectrum_seeing_arcsec"] for rec in records] == [2.5, 1.5]


def test_missing_object_stops(tmp_path):
    path = _write(tmp_path, _table().iloc[:1])
    with pytest.raises(ValueError, match=r"lacks 1 selected object ID\(s\): \['22'\]"):
        joint.add_spectrum_seeing(_records(), path)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf, "bad"])
def test_unusable_value_stops(tmp_path, value):
    table = _table().astype({"seeing_fwhm": object})
    table.loc[0, "seeing_fwhm"] = value
    with pytest.raises(ValueError, match="no positive seeing for 1 selected"):
        joint.add_spectrum_seeing(_records(), _write(tmp_path, table))


@pytest.mark.parametrize("column", ["plate", "mjd"])
def test_other_spectrum_stops(tmp_path, column):
    table = _table()
    table.loc[1, column] += 1
    with pytest.raises(ValueError, match="another plate or MJD"):
        joint.add_spectrum_seeing(_records(), _write(tmp_path, table))


def test_duplicates_and_missing_columns_stop(tmp_path):
    table = _table()
    with pytest.raises(ValueError, match="duplicate object IDs"):
        joint.load_spectrum_seeing(_write(tmp_path, pd.concat([table, table.iloc[:1]])))
    with pytest.raises(ValueError, match="lacks seeing columns"):
        joint.load_spectrum_seeing(_write(tmp_path, table.drop(columns="seeing_fwhm")))


def _build_records(monkeypatch, path, **resume):
    monkeypatch.setattr(joint.legacy, "build_records", lambda args: _records())
    monkeypatch.setattr(joint, "load_saved_sed_photometry", lambda path: pd.DataFrame())
    args = {"resume": None, "sed_photometry_path": "unused", "spectrum_seeing_path": path, **resume}
    return joint.build_records(SimpleNamespace(**args))


def test_build_records_sets_seeing(monkeypatch, tmp_path):
    path = _write(tmp_path, _table())
    for resume in ({}, {"resume": "old", "resume_only": False}):  # a hybrid resume can fit afresh
        records = _build_records(monkeypatch, path, **resume)
        assert [rec["_joint_spectrum_seeing_arcsec"] for rec in records] == [2.5, 1.5]


def test_missing_file_stops_except_for_strict_resume(monkeypatch, tmp_path):
    path = tmp_path / "absent.fits"
    with pytest.raises(FileNotFoundError, match="Spectrum seeing file not found"):
        _build_records(monkeypatch, path)
    records = _build_records(monkeypatch, path, resume="old", resume_only=True)
    assert all("_joint_spectrum_seeing_arcsec" not in rec for rec in records)


def test_master_file_is_the_default(monkeypatch, tmp_path):
    base = [str(tmp_path / "out.h5"), "--mode", "fit", "--filter_object_id", "11", "--sed-photometry-path", "sed.csv"]
    monkeypatch.setenv("QVC_DATA_DIR", str(tmp_path))
    assert joint.parse_args(base).spectrum_seeing_path == str(tmp_path / "qvc_seeing_master.fits")
    monkeypatch.delenv("QVC_DATA_DIR")
    assert joint.parse_args(base).spectrum_seeing_path == "data/qvc_seeing_master.fits"
    assert joint.parse_args([*base, "--spectrum-seeing-path", "s.csv"]).spectrum_seeing_path == "s.csv"
    assert joint.parse_args([*base, "--no-spectrum-seeing"]).spectrum_seeing_path is None


def test_config_refuses_a_record_without_seeing():
    with pytest.raises(RuntimeError, match="Object 11 has no spectrum seeing"):
        joint.build_joint_config(
            {"object_id": "11"}, pd.DataFrame(), lam=None, flux=None, err=None, resolving_power=2000.0,
            args=SimpleNamespace(spectrum_seeing_path="s.csv"), aperture_diameter_arcsec=2.0,
        )
