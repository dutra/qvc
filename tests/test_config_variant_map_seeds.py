"""The "map_seeds" key of --config-variant: several MAP starts, off when absent."""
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
    core = pytest.importorskip("jaxsedfit.fitting.core")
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
