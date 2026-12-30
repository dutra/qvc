"""Opt-in curvature in the batched latent-luminosity likelihood."""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from test_eiv_selection import _table
from test_hubble_eiv_lf import TRUTH, _mock, _pivot_context, _theta
from qvc.hubble import hubble_eiv_lf as E, hubble_eiv_jax as J, hubble_eiv_jax_gpu as G
from qvc.hubble.hubble_model import get_model_params
MODEL = "FlatLambdaCDM"
PROFILE = "centered_lcdm_om01"
from experiments.hubble_gpu_evidence import targets


@pytest.fixture
def inputs():
    data = _mock(n=11, seed=11)
    _, labels, _ = get_model_params(MODEL, only_agn=True, eiv_mode="latent-lf", prior_profile=PROFILE)
    theta = np.asarray(_theta(TRUTH, {"H0": 72., "Om0": .31}, labels), dtype=float)
    static = J.eiv_static_inputs(data, _pivot_context().values)
    return list(labels), theta, static, data["object_id"]


@pytest.mark.parametrize("mode", [None, "moment", "nodes"])
def test_nested_and_curved(inputs, mode, tmp_path):
    labels, x, static, ids = inputs
    opts = {}
    if mode:
        sel = E.load_selection_table(_table(tmp_path / "s.npz", ids, ns=51, nt=41), ids)
        opts.update(selection=sel, sel_numerator="true-x", sel_block=4, sel_lmode=mode,
                    sel_quad="adaptive" if mode == "moment" else "plain", sel_gh=5)
    base = G.BatchedLogL(static, MODEL, labels, **opts)
    curved = G.BatchedLogL(static, MODEL, labels + [G.BEND_PARAM], **opts)
    run = jax.jit(curved.per_object)
    zero, valid = run(np.r_[x, 0.])
    assert valid
    np.testing.assert_allclose(zero, jax.jit(base.per_object)(x)[0], atol=1e-10, rtol=1e-10)
    y = np.r_[x, -.4]
    ll, valid = run(y)
    assert valid and np.isfinite(ll).all() and not np.allclose(ll, zero)
    assert not run(np.r_[x, 1.])[1]
    if mode:
        off = G.BatchedLogL(static, MODEL, labels + [G.BEND_PARAM])
        assert not np.allclose(ll - off.per_object(y)[0], zero - off.per_object(np.r_[x, 0.])[0])
    else:
        w = curved.node_terms(y)
        p = dict(zip(labels, x))
        mag = np.asarray(w["cM"])[:, None] + w["offs"] + p["M0_agn"]
        expected = (mag - p["M0_agn"] - p["beta_agn"] * w["tbar"]
                    - .4 * np.log(np.cosh(mag + 24))) / p["alpha_agn"]
        np.testing.assert_allclose(w["sbar"], expected, atol=1e-12)
        assert np.isfinite(jax.grad(curved.single)(y)).all()


def test_sampler_target(inputs, tmp_path, monkeypatch):
    labels, x, static, _ = inputs
    bounds = {k: [v-.1, v+.1] for k, v in zip(labels, x) if k != "H0"}
    meta = dict(model=MODEL, early_de_guard=False, labels=list(bounds), bounds=bounds)
    (tmp_path / "meta_lcdm.json").write_text(json.dumps(meta))
    np.savez(tmp_path / "static_lcdm.npz", **static)
    monkeypatch.setattr(targets, "WORK", str(tmp_path))
    base = targets.build("lcdm")
    curved = targets.build("lcdm", agn_relation="logcosh")
    assert curved["labels"] == base["labels"] + ["eiv_bend"]
    assert curved["info"]["bounds"]["eiv_bend"] == [-.85, .85]
    u = np.full(base["d"], .5)
    np.testing.assert_allclose(base["loglike"](u), curved["loglike"](np.r_[u, .5]), atol=1e-10)


def test_prediction_rejects_straight_draws(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.hubble_gpu_evidence import selection_prediction

    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", 0.)
    (tmp_path / "off.json").write_text("{}")
    (tmp_path / "meta_lcdm.json").write_text("{}")
    args = SimpleNamespace(target="lcdm", agn_relation="logcosh", predict_selection=tmp_path / "off.npz")
    with pytest.raises(ValueError, match="same AGN relation"):
        selection_prediction.predict(args, tmp_path)


@pytest.mark.parametrize("mode", ["nodes", "moment"])
def test_selected_effective_magnitude(inputs, tmp_path, mode):
    # With one latent magnitude and no luminosity term in tau, a curved model
    # must agree with a straight model on independently shifted magnitudes.
    labels, x, static, ids = inputs
    x[labels.index("eiv_tau_lum")] = 0.
    sel = E.load_selection_table(_table(tmp_path / "s.npz", ids, ns=51, nt=41), ids)
    opts = dict(selection=sel, sel_numerator="true-x", sel_lmode=mode, sel_quad="plain", sel_gh=7)
    curve = G.BatchedLogL(static, MODEL, labels, fixed={"eiv_bend": .35}, **opts)
    base = G.BatchedLogL(static, MODEL, labels, **opts)
    curve.g = base.g = jax.numpy.zeros(1)
    curve.lnw = base.lnw = jax.numpy.zeros(1)
    mag = curve.node_terms(x)["cM"] + x[labels.index("M0_agn")]
    base.v["m"] = base.v["m"] + .35 * np.log(np.cosh(mag + 24.))
    np.testing.assert_allclose(curve.per_object(x)[0], base.per_object(x)[0], atol=1e-10, rtol=1e-10)


def test_selection_proposal_uses_preview_labels(inputs):
    from experiments.hubble_gpu_evidence.selection_prediction import estimate

    labels, x, _, _ = inputs
    bounds = {k: [v-.1, v+.1] for k, v in zip(labels, x) if k != "H0"}
    centre = np.mean(list(bounds.values()), axis=1)
    draws = np.random.default_rng(7).normal(centre, .02, (120, len(centre)))

    def loglike(theta):
        return -0.5 * np.sum(((theta - centre) / .02)**2, axis=-1)

    points, weights, stats = estimate(draws, list(bounds), bounds, loglike, loglike,
                                      seed=8, candidates=300, training=50, checks=100)
    assert points.shape == (weights.size, len(bounds))
    assert weights.sum() == pytest.approx(1.)
    assert np.isfinite(stats["lnZ"])
