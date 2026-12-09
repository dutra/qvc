"""Default parent / completeness LF of the Hubble fit: Wang et al. (2026) LADE-A for the default latent-lf fit."""

import ast
import inspect
from types import SimpleNamespace

import pytest

from qvc.hubble import hubble_fit
from qvc.hubble.hubble_eiv_lf import EIV_DEFAULT_LF_MODEL


def _args(**kw):
    base = dict(completeness_lf_model=None, only_sna=False, completeness_magnitude="attenuated", run="single",
                use_jax=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _cli_default():
    tree = ast.parse(inspect.getsource(hubble_fit))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            if any(isinstance(a, ast.Constant) and a.value == "--completeness_lf_model" for a in node.args):
                return next(k.value for k in node.keywords if k.arg == "default")
    raise AssertionError("--completeness_lf_model not found")


def test_cli_default_is_resolved_later():
    node = _cli_default()
    assert isinstance(node, ast.Constant) and node.value is None


def test_default_fit_uses_wang():
    assert hubble_fit.DEFAULT_COMPLETENESS_LF_MODEL == EIV_DEFAULT_LF_MODEL == "wang2026_type1_lade_a"
    for run in ("single", "full"):
        args = _args(run=run)
        assert hubble_fit.resolve_completeness_lf_model(args) == "wang2026_type1_lade_a"
        assert args.completeness_lf_model == "wang2026_type1_lade_a"


@pytest.mark.parametrize(
    "kw",
    [dict(completeness_magnitude="dereddened"), dict(use_jax=True), dict(run="grid"), dict(only_sna=True)],
)
def test_configurations_without_empirical_lf_fall_back_to_shen(kw):
    assert hubble_fit.resolve_completeness_lf_model(_args(**kw)) == "shen"


@pytest.mark.parametrize("model", ["shen", "kulkarni2019_type1_model2"])
def test_explicit_choice_is_kept(model):
    assert hubble_fit.resolve_completeness_lf_model(_args(completeness_lf_model=model)) == model
