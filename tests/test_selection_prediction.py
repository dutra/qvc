"""Check the AGN selection prediction independently of BlackJAX and survey files."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

pytest.importorskip("jax")
from experiments.hubble_gpu_evidence import selection_prediction as screen


def synthetic():
    rng = np.random.default_rng(20)
    labels = ["Om0", "log_f", "M0_agn", "alpha_agn", "beta_agn", "eiv_log_eta",
              "eiv_tau0", "eiv_tau_lum", "eiv_log_tau_std"]
    bounds = dict.fromkeys(labels, [-5., 5.])
    bounds.update(Om0=[0., 1.], log_f=[-6., -2.])
    draws = rng.normal(size=(4000, len(labels)))
    draws[:, 0] = rng.random(len(draws))
    draws[:, 1] = rng.uniform(-6., -2., len(draws))
    return labels, bounds, draws


def test_known_tilt_and_normalization():
    labels, bounds, draws = synthetic()

    def off(x):
        return -0.5 * (x[:, 2:] ** 2).sum(axis=1)

    def on(x):
        return off(x[None])[0] + 1.4 * x[2]

    rows, weights, info = screen.estimate(
        draws, labels, bounds, off, on, seed=5, candidates=16384, checks=1500, omega_shape=2.
    )
    expected = (7 * np.log(np.sqrt(2 * np.pi) / 10) + 1.4**2 / 2
                + 6 * np.log(ndtr(5)-ndtr(-5)) + np.log(ndtr(3.6)-ndtr(-6.4)))
    assert info["lnZ"] == pytest.approx(expected, abs=.05)
    assert weights.sum() == pytest.approx(1.)
    assert weights @ rows[:, 2] == pytest.approx(1.4, abs=.09)
    assert weights @ rows[:, 0] == pytest.approx(.5, abs=.035)
    assert info["selection_evaluations"] == len(weights) + 160
    assert info["ess"] <= len(weights) <= 1500


def test_changed_ids_and_invalid_source(tmp_path, monkeypatch):
    labels, bounds, draws = synthetic()
    monkeypatch.setattr(screen.E, "EIV_TAU_Z_FIXED", 0.)
    meta = dict(model="FlatLambdaCDM", labels=labels, bounds=bounds, early_de_guard=False)
    (tmp_path/"meta_lcdm.json").write_text(json.dumps(meta))
    ids = tmp_path/"ids_lcdm.txt"
    ids.write_text("1\n2\n")
    np.savez(tmp_path/"static_lcdm.npz", z=[.1,.2])
    source = tmp_path/"off.npz"
    np.savez(source, post=draws)
    run = dict(sampler="blackjax.nss", seed=1, target="lcdm", status="converged",
               input_sha256=screen.fingerprint(tmp_path,"lcdm"),
               posterior={k:dict(median=np.median(x)) for k,x in zip(labels,draws.T)})
    source.with_suffix(".json").write_text(json.dumps(run))
    args = SimpleNamespace(target="lcdm", predict_selection=source)
    ids.write_text("2\n1\n")
    with pytest.raises(ValueError, match="changed"):
        screen.predict(args,tmp_path)
    run["info"] = dict(selection="already selected")
    source.with_suffix(".json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="selection-off"):
        screen.predict(args,tmp_path)


def test_invalid_training_size():
    labels, bounds, draws = synthetic()
    with pytest.raises(ValueError, match="training"):
        screen.estimate(draws, labels, bounds, None, None, seed=1, training=len(draws)+1)
