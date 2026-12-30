import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_kept_fraction_catalog.py"
spec = importlib.util.spec_from_file_location("build_kept_fraction_catalog", SCRIPT)
bk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bk)


def _box_filters():
    """Flat-topped filters so the tests do not need jaxsedfit's filter files."""
    edges = {"u": (3000, 4000), "g": (4000, 5500), "r": (5500, 7000), "i": (7000, 8500), "z": (8500, 10500)}
    out = {}
    for b, (lo, hi) in edges.items():
        w = np.linspace(lo - 200, hi + 200, 2000)
        out[b] = (w, ((w > lo) & (w < hi)).astype(float))
    return out


def _shares(n=6, seed=1):
    rng = np.random.default_rng(seed)
    cont = rng.uniform(0.6, 0.8, n)
    feii = rng.uniform(0.0, 0.08, n)
    bc = rng.uniform(0.0, 0.05, n)
    broad = rng.uniform(0.02, 0.15, n)
    return dict(AGN=cont + feii + bc + broad, cont=cont, feii=feii, bc=bc, broad=broad), broad


def _treatment(feii_amount=1.0, inside=1.0, outside=1.0, R=None):
    R = R or {}
    return dict(feii_amount=feii_amount,
                amount_inside={g: inside for g in bk.GROUPS}, amount_outside={g: outside for g in bk.GROUPS},
                responsivity={k: R.get(k, 0.0) for k in ("feii", "bc", *bk.GROUPS)})


Z = np.linspace(0.5, 2.8, 6)
LINES = [(bk.LINE_CENTRE[s], 1., s) for s in bk.SPECIES]


def test_line_weights_sum_to_one_or_flag_empty_band():
    W = bk.line_weights(Z, lines=LINES, filters=_box_filters())
    for b in bk.BANDS:
        tot = sum(W[b][s] for s in bk.SPECIES)
        assert np.allclose(np.where(W[b]["_none"], 1.0, tot), 1.0)


def test_responsivity_zero_keeps_continuum_and_one_keeps_agn():
    sh, _ = _shares()
    W = bk.line_weights(Z, lines=LINES, filters=_box_filters())["r"]
    k0 = bk.kept_fraction(sh, Z, W, _treatment())["K"]
    assert np.allclose(k0, sh["cont"])
    k1 = bk.kept_fraction(sh, Z, W, _treatment(R={k: 1.0 for k in ("feii", "bc", *bk.GROUPS)}))["K"]
    assert np.allclose(k1, sh["AGN"])


def test_baseline_equals_literature_sum():
    sh, broad = _shares()
    W = bk.line_weights(Z, lines=LINES, filters=_box_filters())["g"]
    r = bk.kept_fraction(sh, Z, W, _treatment(R=dict(feii=0.2, bc=1., MgII=0.45, CIV_CIII=0.40, Lya_UV=0.45, Balmer=0.45)))
    lit = dict(Lya=0.45, otherUV=0.45, Balmer=0.45, MgII=0.45, CIV=0.40, CIII=0.40)
    expect = sh["cont"] + 0.20 * sh["feii"] + 1.0 * sh["bc"] + sum(lit[s] * r[s] for s in bk.SPECIES)
    assert np.allclose(r["K"], expect)
    assert np.allclose(sum(r[s] for s in bk.SPECIES), broad)


def test_amounts_move_light_to_and_from_the_continuum():
    sh, _ = _shares()
    W = bk.line_weights(Z, lines=LINES, filters=_box_filters())["i"]
    base = bk.kept_fraction(sh, Z, W, _treatment())
    T = _treatment(feii_amount=2.0, inside=1.3, outside=0.5)
    r = bk.kept_fraction(sh, Z, W, T)
    out = bk.outside_spectrum(Z)
    moved = (2.0 - 1.0) * sh["feii"] + sum(np.where(out[s], -0.5, 0.3) * base[s] for s in bk.SPECIES)
    assert np.allclose(r["cont_mod"], sh["cont"] - moved)
    # with all responsivities zero only the modified continuum varies
    assert np.allclose(r["K"], r["cont_mod"])
    # total light is conserved when the continuum is not clipped
    assert np.allclose(r["cont_mod"] + 2.0 * sh["feii"] + sh["bc"]
                       + sum(np.where(out[s], 0.5, 1.3) * base[s] for s in bk.SPECIES), sh["AGN"])


def test_only_explicit_broad_draw_summary_contributes_to_kept_line_light():
    sh, _ = _shares()
    sh["broad"] = np.zeros_like(sh["cont"])
    W = bk.line_weights(Z, lines=LINES, filters=_box_filters())["g"]
    res = bk.kept_fraction(sh, Z, W, _treatment(R=dict(feii=0.2, bc=1., MgII=0.45, CIV_CIII=0.40, Lya_UV=0.45, Balmer=0.45)))
    np.testing.assert_array_equal(sum(res[s] for s in bk.SPECIES), 0.0)


def test_continuum_clipped_at_zero():
    sh = dict(AGN=np.array([1.0]), broad=np.array([0.45]), cont=np.array([0.05]), feii=np.array([0.5]), bc=np.array([0.0]))
    W = bk.line_weights(np.array([1.0]), lines=LINES, filters=_box_filters())["r"]
    r = bk.kept_fraction(sh, np.array([1.0]), W, _treatment(feii_amount=2.0, R={"feii": 0.1}))
    assert r["cont_mod"][0] == 0.0 and r["n_cont_clipped"] == 1
    assert r["K"][0] == pytest.approx(0.1 * 2.0 * 0.5)


def test_inside_outside_rule():
    out = bk.outside_spectrum(np.array([0.3, 1.0, 2.0]))
    assert list(out["MgII"]) == [True, False, False]       # 3638, 5598, 8396 A
    assert list(out["Balmer"]) == [False, True, True]      # H alpha 8533, 13129, 19694 A
    assert list(out["CIV"]) == [True, True, False]         # 2014, 3098, 4647 A


def test_external_model_and_sdss_filters(tmp_path):
    config = tmp_path / "model.json"
    treatment = _treatment(feii_amount=1.1)
    config.write_text(json.dumps({"lines": LINES, "treatments": {"demo": treatment}}))
    lines, result = bk.read_model(config, "demo")
    assert result == treatment
    assert [tuple(line) for line in lines] == LINES
    assert set(bk.line_weights(Z, lines)) == set(bk.BANDS)
