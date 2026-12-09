"""Several MAP starts: on by default (--map-starts 3), single start with --map-starts 1,
explicit seeds through the "map_seeds" key of --config-variant."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint


@pytest.mark.parametrize("seeds", [[], [3, 3], [3.0], [-1], [True], "3", 3])
def test_bad_map_seeds_are_refused(tmp_path, seeds):
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"map_seeds": seeds}))
    with pytest.raises(ValueError, match="map_seeds"):
        joint.load_config_variant(path)


def test_map_starts_keep_the_lowest_loss_and_restore_the_seed(tmp_path):
    try:
        import jaxsedfit.fitting.core as core
    except ImportError:
        core = pytest.importorskip("jaxsedfit.core")
    steps = core._run_svi_steps
    loss = {3: 5.0, 13: 2.0, 23: np.nan}

    class Fitter:
        config = SimpleNamespace(inference=SimpleNamespace(seed=3))

        def fit_map(self, **kwargs):
            s = self.config.inference.seed
            self.map_result = {"median": {"a": np.array(float(s)), "v": np.ones(2)}, "losses": np.array([9.0, loss[s]])}

        def _reset_fit_state(self):
            self.map_result = None

        def _make_result(self, method):
            return method

    fitter = Fitter()
    joint.enable_map_starts(fitter, [3, 13, 23])
    assert fitter.fit_map(steps=1) == "map"
    assert fitter.config.inference.seed == 3 and core._run_svi_steps is steps
    assert fitter.map_result["median"]["a"] == 13.0 and fitter.samples["a"].shape == (1,)
    rec = {"object_id": "7", "z": 1.0, "sdss_name": "000000.00+000000.0"}
    columns = joint.map_starts_columns(fitter, tmp_path, rec)
    assert columns["map_best_seed"] == 13 and columns["map_loss_seed3"] == 5.0
    saved = json.loads(next(tmp_path.glob("*_map_starts.json")).read_text())
    assert [s["parameters"] for s in saved["starts"]] == [{"a": 3.0}, {"a": 13.0}, {"a": 23.0}]
    other = tmp_path / "no_file"
    other.mkdir()
    assert joint.map_starts_columns(fitter, other, rec, write_file=False) == columns
    assert not list(other.iterdir())


def _cli(tmp_path, *extra):
    return joint.parse_args(
        ["--mode", "fit", str(tmp_path / "out.h5"), "--sed-photometry-path", str(tmp_path / "phot.csv"),
         "--filter_object_id", "1", *extra]
    )


def test_three_starts_are_the_default(tmp_path):
    args = _cli(tmp_path)
    assert args.map_starts == 3
    assert joint.resolve_map_seeds(args) == [3, 13, 23]
    assert joint.map_starts_file_requested(args) is False


def test_map_starts_follow_the_seed(tmp_path):
    assert joint.resolve_map_seeds(_cli(tmp_path, "--seed", "5", "--map-starts", "2")) == [5, 15]


def test_map_starts_one_is_the_single_start_map(tmp_path):
    assert joint.resolve_map_seeds(_cli(tmp_path, "--map-starts", "1")) is None


@pytest.mark.parametrize("value", ["0", "-2"])
def test_map_starts_below_one_are_refused(tmp_path, value):
    with pytest.raises(SystemExit):
        _cli(tmp_path, "--map-starts", value)


def test_variant_map_seeds_override_map_starts(tmp_path):
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"map_seeds": [7, 8], "map_starts_file": True}))
    args = SimpleNamespace(config_variant=str(path), map_starts=1, seed=3)
    assert joint.resolve_map_seeds(args) == [7, 8]
    assert joint.map_starts_file_requested(args) is True
    path.write_text(json.dumps({"comment": "no map keys"}))
    args = SimpleNamespace(config_variant=str(path), map_starts=3, seed=3)
    assert joint.resolve_map_seeds(args) == [3, 13, 23]
    assert joint.map_starts_file_requested(args) is False
