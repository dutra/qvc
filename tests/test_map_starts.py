"""QVC exports the pinned JAXSEDFit backend's native four-start MAP diagnostics."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint


@pytest.mark.parametrize("retry", [False, True])
def test_native_map_diagnostics(tmp_path, monkeypatch, retry):
    monkeypatch.setattr(joint, "joint_saved_name", lambda rec: "test")
    starts = [
        {"seed": 3 + i * 10, "loss": float(4 - i), "tail_finite": True}
        for i in range(4)
    ]
    if retry:
        starts.append({"method": "dust_retry", "parent_start": 3, "seed": 33, "loss": 0.5})
    best = len(starts) - 1
    fitter = SimpleNamespace(map_result={"starts": starts, "best_start": best})
    row = joint.map_starts_columns(fitter, tmp_path, {"object_id": "test"})
    assert row.keys() == joint.empty_map_starts_columns().keys()
    assert row["map_best_seed"] == 33
    assert row["map_best_start"] == best
    assert [row[f"map_loss_start{i}"] for i in range(4)] == [4, 3, 2, 1]
    assert np.isnan(joint.empty_map_starts_columns()["map_loss_start3"])
    saved = json.loads((tmp_path / "test_map_starts.json").read_text())
    assert saved["starts"] == starts
    assert saved["best_seed"] == 33 and saved["best_start"] == best


@pytest.mark.parametrize("seeds", [[3, 13, 23], [3, 13, 23, 23]])
def test_reject_incomplete_or_duplicate_native_starts(tmp_path, seeds):
    fitter = SimpleNamespace(map_result={"starts": [{"seed": seed} for seed in seeds]})
    with pytest.raises(RuntimeError, match="four distinct"):
        joint.map_starts_columns(fitter, tmp_path, {})


def _cli(tmp_path, *extra):
    return joint.parse_args(
        ["--mode", "fit", str(tmp_path / "out.h5"), "--sed-photometry-path", str(tmp_path / "phot.csv"),
         "--filter_object_id", "1", *extra]
    )


def test_no_outer_start_control(tmp_path):
    with pytest.raises(SystemExit):
        _cli(tmp_path, "--map-starts", "4")


@pytest.mark.parametrize("count", [6, 8, 9, 10])
def test_extra_start_is_exported_and_catalog_columns_stay_fixed(tmp_path, count):
    rec = dict(z=1., object_id=7, sdss_name="toy")
    fit = SimpleNamespace(map_result={
        "starts": [dict(seed=3 + 10 * i, loss=float(count-i)) for i in range(count)],
        "best_start": count - 1,
    })
    cols = joint.map_starts_columns(fit, tmp_path, rec)
    assert cols["map_best_start"] == count - 1 and cols["map_best_seed"] == 3 + 10 * (count - 1)
    assert set(cols) == set(joint.empty_map_starts_columns())
    saved = json.loads(next(tmp_path.glob("*_map_starts.json")).read_text())
    assert saved["starts"] == fit.map_result["starts"]
