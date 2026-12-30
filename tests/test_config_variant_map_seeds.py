"""QVC delegates all four optimizations to JAXSEDFit."""
import json
from types import SimpleNamespace

import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint


@pytest.mark.parametrize("seeds", [[], [3, 3], [3.0], [-1], [True], "3", 3])
def test_bad_map_seeds_are_refused(tmp_path, seeds):
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"map_seeds": seeds}))
    with pytest.raises(ValueError, match="map_seeds"):
        joint.load_config_variant(path)


def _cli(tmp_path, *extra):
    return joint.parse_args(
        ["--mode", "fit", str(tmp_path / "out.h5"), "--sed-photometry-path", str(tmp_path / "phot.csv"),
         "--filter_object_id", "1", *extra]
    )


def test_no_outer_start_control(tmp_path):
    assert joint.map_starts_file_requested(_cli(tmp_path))
    with pytest.raises(SystemExit):
        _cli(tmp_path, "--map-starts", "4")


def test_native_records(tmp_path):
    rec = dict(z=1., object_id=7, sdss_name="toy")
    fit = SimpleNamespace(map_result={"starts": [], "best_start": 2})
    with pytest.raises(RuntimeError, match="four to ten native"):
        joint.map_starts_columns(fit, tmp_path, rec)
    fit.map_result["starts"] = [dict(seed=3+10*i, loss=(i-2)**2) for i in range(4)]
    cols = joint.map_starts_columns(fit, tmp_path, rec, write_file=True)
    assert cols["map_best_seed"] == 23
    saved = json.loads(next(tmp_path.glob("*_map_starts.json")).read_text())
    assert saved["starts"] == fit.map_result["starts"]
    fit.map_result["starts"][3]["seed"] = fit.map_result["starts"][0]["seed"]
    with pytest.raises(RuntimeError, match="four distinct"):
        joint.map_starts_columns(fit, tmp_path, rec)


@pytest.mark.parametrize("count", [6, 8, 9, 10])
def test_extra_start_is_exported_and_catalog_columns_stay_fixed(tmp_path, count):
    rec = dict(z=1., object_id=7, sdss_name="toy")
    fit = SimpleNamespace(map_result={
        "starts": [dict(seed=3 + 10 * i, loss=float(count-i)) for i in range(count)],
        "best_start": count - 1,
    })
    cols = joint.map_starts_columns(fit, tmp_path, rec, write_file=True)
    assert cols["map_best_start"] == count - 1 and cols["map_best_seed"] == 3 + 10 * (count - 1)
    assert set(cols) == set(joint.empty_map_starts_columns())
    saved = json.loads(next(tmp_path.glob("*_map_starts.json")).read_text())
    assert saved["starts"] == fit.map_result["starts"]
