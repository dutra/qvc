"""Fe II basis through --config-variant, and the jaxsedfit package-layout imports.

The Fe II template is chosen with the existing --config-variant mechanism
({"set": {"agn.feii_template.name": ...}}); no new option. Without a variant the
built FitConfig keeps jaxsedfit's default Fe II template. The import fallbacks let
the fitter run on a jaxsedfit with the package layout (upstream #182) and change
nothing on the flat layout.
"""
import json
import pickle

import pytest

from qvc.spectra import fit_spectra_jaxsedfit_joint as joint

import test_config_variant_option as V

jaxsedfit = pytest.importorskip("jaxsedfit")


def _has_desi_nmf():
    try:
        from jaxsedfit.config import FEII_BUILTIN_TEMPLATE_NAMES
    except ImportError:
        return False
    return "desi_nmf" in FEII_BUILTIN_TEMPLATE_NAMES


@pytest.fixture(autouse=True)
def _allow_missing_reference_chi2(monkeypatch):
    monkeypatch.setattr(joint, "_ALLOW_MISSING_REFERENCE_CHI2", True)


def _variant(tmp_path, name):
    path = tmp_path / f"feii_{name}.json"
    path.write_text(json.dumps({"comment": "test", "set": {"agn.feii_template.name": name}}))
    return path


def test_default_config_keeps_the_jaxsedfit_default_feii_template(tmp_path):
    from jaxsedfit.config import FEII_TEMPLATE_NAME

    config, _ = V._build(tmp_path)
    assert config.agn.feii_template.name == FEII_TEMPLATE_NAME
    assert config.agn.feii_template.wave is None


def test_composite_variant_equals_the_default_config(tmp_path):
    from jaxsedfit.config import FEII_TEMPLATE_NAME

    default, _ = V._build(tmp_path)
    variant = joint.load_config_variant(_variant(tmp_path, FEII_TEMPLATE_NAME))
    changed = joint.apply_config_variant(V._build(tmp_path)[0], variant)
    assert pickle.dumps(changed) == pickle.dumps(default)


@pytest.mark.skipif(not _has_desi_nmf(), reason="this jaxsedfit has no desi_nmf Fe II basis")
def test_desi_nmf_variant_selects_the_basis_and_changes_nothing_else(tmp_path):
    default, _ = V._build(tmp_path)
    variant = joint.load_config_variant(_variant(tmp_path, "desi_nmf"))
    changed = joint.apply_config_variant(V._build(tmp_path)[0], variant)
    assert changed.agn.feii_template.name == "desi_nmf"
    assert changed.agn.feii_template.wave is None and changed.agn.feii_template.basis is None
    assert pickle.dumps(changed) != pickle.dumps(default)
    changed.agn.feii_template = default.agn.feii_template  # the only difference
    assert pickle.dumps(changed) == pickle.dumps(default)


def test_layout_imports_resolve():
    """The symbols the fitter imports from jaxsedfit submodules exist on the installed layout."""
    from qvc.spectra import fit_spectra as legacy

    assert callable(legacy.reconstruct_posterior_components)
    assert joint._config_variant_dist({"dist": "TruncatedLogNormal", "loc": 0.0, "scale": 1.0, "high": 2.0}) is not None
