"""Several MAP starts: on by default (--map-starts 3), single start with --map-starts 1,
explicit seeds through the "map_seeds" key of --config-variant."""
import inspect
import json
from types import SimpleNamespace

import h5py

import numpy as np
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


def test_empty_columns_have_a_stable_index_based_schema(tmp_path):
    assert joint.empty_map_starts_columns(1).keys() == {
        "map_best_start", "map_best_seed", "map_all_starts_nonfinite", "map_loss_start0"
    }
    assert joint.map_start_column_count(_cli(tmp_path)) == 3
    assert joint.map_start_column_count(_cli(tmp_path, "--map-starts", "1")) == 1
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"map_seeds": [1, 2, 3, 4]}))
    assert joint.map_start_column_count(SimpleNamespace(config_variant=str(path), map_starts=1, seed=3)) == 4


def _write_bundle(path, parsed_args):
    with h5py.File(path, "w") as handle:
        if parsed_args is not None:
            handle.attrs["qvc_provenance_json"] = json.dumps({"module": {"parsed_args": parsed_args}})


@pytest.mark.parametrize(
    ("parsed_args", "extra", "expected"),
    [
        ({"seed": 3}, (), 1),  # run made before --map-starts: one start
        (None, (), 1),  # no provenance: one start
        ({"seed": 3, "map_starts": 3}, (), 3),  # the resumed run's value
        ({"seed": 3}, ("--map-starts", "3"), 3),  # explicit value wins
    ],
)
def test_resume_fallback_fits_keep_the_resumed_runs_map_starts(tmp_path, parsed_args, extra, expected):
    resume = tmp_path / "old" / "all"
    resume.mkdir(parents=True)
    _write_bundle(resume / "z1.000_x_samples.h5", parsed_args)
    args = _cli(tmp_path, "--resume", str(resume), *extra)
    assert args.map_starts == expected


class _Fitter:
    """Stands in for JAXSEDFit: fit_map sets map_result from the seed's loss."""

    def __init__(self, losses, plot_init=False):
        self.config = SimpleNamespace(
            inference=SimpleNamespace(seed=3, plot_init=plot_init), output=SimpleNamespace(plot_init=False)
        )
        self.losses = losses
        self.calls = []

    def fit_map(self, **kwargs):
        seed = self.config.inference.seed
        self.calls.append((seed, kwargs.get("plot_init")))
        loss = self.losses[seed]
        self.map_result = {
            "median": {"a": np.array(float(seed)), "v": np.ones(2)},
            "losses": np.array([] if loss is None else [9.0, loss]),
        }
        if kwargs.get("plot_init"):
            self.init_map_samples = {"a": float(seed)}
            return "plotted"

    def _reset_fit_state(self):
        self.map_result = None

    def _make_result(self, method):
        return method

    def fit_laplace(self, **kwargs):
        # As jaxsedfit: the MAP, then the Gaussian approximation around self.map_result.
        self.fit_map(**kwargs)
        return float(self.map_result["median"]["a"])


def _core():
    try:
        import jaxsedfit.fitting.core as core
    except ImportError:
        core = pytest.importorskip("jaxsedfit.core")
    return core


def test_map_starts_keep_the_lowest_loss_and_restore_the_seed(tmp_path):
    core = _core()
    steps = core._run_svi_steps
    fitter = _Fitter({3: 5.0, 13: 2.0, 23: np.nan})
    joint.enable_map_starts(fitter, [3, 13, 23])
    assert fitter.fit_map(steps=1) == "map"
    assert fitter.calls == [(3, False), (13, False), (23, False)]
    assert fitter.config.inference.seed == 3 and core._run_svi_steps is steps
    assert fitter.map_result["median"]["a"] == 13.0 and fitter.samples["a"].shape == (1,)
    rec = {"object_id": "7", "z": 1.0, "sdss_name": "000000.00+000000.0"}
    columns = joint.map_starts_columns(fitter, tmp_path, rec, n_starts=3)
    assert columns["map_best_start"] == 1 and columns["map_best_seed"] == 13
    assert columns["map_loss_start0"] == 5.0 and np.isnan(columns["map_loss_start2"])
    assert columns["map_all_starts_nonfinite"] is False
    assert not list(tmp_path.iterdir())  # no per-start file by default
    assert joint.map_starts_columns(fitter, tmp_path, rec, n_starts=3, write_file=True) == columns
    saved = json.loads(next(tmp_path.glob("*_map_starts.json")).read_text())
    assert [s["parameters"] for s in saved["starts"]] == [{"a": 3.0}, {"a": 13.0}, {"a": 23.0}]


def test_laplace_starts_from_the_kept_map():
    _core()
    fitter = _Fitter({3: 5.0, 13: 2.0, 23: 4.0})
    joint.enable_map_starts(fitter, [3, 13, 23])
    assert fitter.fit_laplace() == 13.0


@pytest.mark.parametrize("losses", [{3: np.nan, 13: np.inf, 23: np.nan}, {3: None, 13: None, 23: None}])
def test_all_nonfinite_or_zero_step_starts_keep_start_zero_and_are_flagged(tmp_path, losses):
    _core()
    fitter = _Fitter(losses)
    joint.enable_map_starts(fitter, [3, 13, 23])
    fitter.fit_map()
    assert fitter.map_result["median"]["a"] == 3.0
    rec = {"object_id": "7", "z": 1.0, "sdss_name": "000000.00+000000.0"}
    columns = joint.map_starts_columns(fitter, tmp_path, rec, n_starts=3)
    assert columns["map_all_starts_nonfinite"] is True and columns["map_best_start"] == 0


def test_plot_init_plots_once_for_the_kept_start():
    _core()
    fitter = _Fitter({3: 5.0, 13: 2.0, 23: 4.0}, plot_init=True)
    joint.enable_map_starts(fitter, [3, 13, 23])
    assert fitter.fit_map(steps=1) == "plotted"
    assert fitter.calls == [(3, False), (13, False), (23, False), (13, True)]
    assert fitter.init_map_samples == {"a": 13.0}
    assert fitter.map_result["median"]["a"] == 13.0
    assert fitter.config.inference.seed == 3


def _tiny_svi():
    import numpyro
    import numpyro.distributions as dist
    import optax
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoDelta

    data = np.array([0.3, -1.2, 2.5, 0.7])

    def tiny_model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        numpyro.sample("y", dist.Normal(mu, 1.0), obs=data)

    return SVI(tiny_model, AutoDelta(tiny_model), optax.adam(0.05), Trace_ELBO())


def test_reused_svi_step_is_identical_to_a_fresh_jit():
    import jax

    core = _core()
    updates = {}
    runner = joint.reusing_svi_steps(updates)
    reference = core._run_svi_steps(_tiny_svi(), jax.random.PRNGKey(13), 30)
    first = runner(_tiny_svi(), jax.random.PRNGKey(3), 30)
    compiled = updates["tiny_model"]
    second = runner(_tiny_svi(), jax.random.PRNGKey(13), 30, progress_bar=True)
    assert updates["tiny_model"] is compiled  # the second start reused the compiled step
    np.testing.assert_array_equal(np.asarray(second.losses), np.asarray(reference.losses))
    for name, value in reference.params.items():
        np.testing.assert_array_equal(np.asarray(second.params[name]), np.asarray(value))
    assert not np.array_equal(np.asarray(first.losses), np.asarray(second.losses))
    assert np.asarray(runner(_tiny_svi(), jax.random.PRNGKey(3), 0).losses).shape == (0,)


def test_jaxsedfit_paths_after_the_map_call_the_wrapped_fit_map():
    """fit, fit_nuts and the Laplace MAP look fit_map up on the instance, so they use the kept start."""
    jaxsedfit = pytest.importorskip("jaxsedfit")
    fit_cls = jaxsedfit.JAXSEDFit
    names = ["fit", "fit_nuts"] + (["_map_for_gaussian_approx"] if hasattr(fit_cls, "_map_for_gaussian_approx") else [])
    for name in names:
        assert "self.fit_map(" in inspect.getsource(getattr(fit_cls, name))
    for name in ("_reset_fit_state", "_make_result"):
        assert callable(getattr(fit_cls, name))
    assert "plot_init" in inspect.signature(fit_cls.fit_map).parameters


def test_launcher_forwards_map_starts_only_when_given(tmp_path, monkeypatch):
    from test_config_variant_option import _launch
    import test_sfitspectra as L

    for extra, expected in (((), None), (("--map-starts", "1"), "1")):
        root, script_path, result = _launch(tmp_path / (expected or "default"), *extra)
        assert result.returncode == 0, result.stderr
        with monkeypatch.context() as patch:  # _generated_fit_command patches subprocess.run
            command = L._generated_fit_command(root, script_path, L._only_sbatch(root).read_text(), patch)
        if expected is None:
            assert "--map-starts" not in command
        else:
            assert command[command.index("--map-starts") + 1] == expected
            assert joint.parse_args(command[command.index("--mode"):]).map_starts == 1
