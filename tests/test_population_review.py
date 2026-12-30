"""Reporting checks on synthetic fits without running the optimizer."""

from types import SimpleNamespace

import numpy as np
import pytest

from qvc.hubble import two_drw as hd


@pytest.fixture
def synthetic_fit(monkeypatch):
    obj = hd.IndependentPopulationFit.__new__(hd.IndependentPopulationFit)
    obj.object_ids = np.array([51, 12, 35, 78])
    obj.prior_digest = "synthetic"
    arr = (np.arange(4),)
    obj.spectra = SimpleNamespace(arrays=lambda: arr)
    obj._rows = [np.array([0, 2]), np.array([1, 3])]
    obj.blocks = [(None, "u0", "d0"), (None, "u1", "d1")]
    mean = np.arange(12.).reshape(4, 3)
    cov = np.tile(np.eye(3), (4, 1, 1))
    obj._guides = [
        hd.Guide(mean[0], cov[0]),
        hd.Guide(mean[1] + 4., cov[1]),
        None,
        hd.Guide(mean[3], cov[3]),
    ]
    params = np.ones(2)
    optimizer = dict(p=params, agree=4, best=0, starts=[dict(converged=True)])
    monkeypatch.setattr(hd.ConditionalPopulationFit, "fit", lambda *args: optimizer.copy())
    monkeypatch.setattr(obj, "audit", lambda p: dict(
        flagged=np.zeros(4, dtype=bool), integration_ok=True,
    ))

    def moments(p, arrays):
        assert p is params
        assert arrays is arr
        return mean, cov

    monkeypatch.setattr(hd, "population_moments", moments)
    influence = dict(
        omega_delete=np.array([-.03, 0., 0., 0.]),
        lc_omega_error=np.array([0., 0., 0., .003]),
        target_omega_error=np.array([0., 0., 0., .003]),
        omega_sigma=.1,
        influence_valid=True,
        influence_note="test",
    )

    def diagnose(p, arrays, blocks):
        assert p is params
        assert arrays is arr
        for supplied, expected in zip(blocks, obj._rows, strict=True):
            np.testing.assert_array_equal(supplied[0], expected)
        return influence.copy()

    monkeypatch.setattr(hd, "diagnose_influence", diagnose)
    return obj, optimizer, influence


def test_final_review_warns_even_with_healthy_integration(synthetic_fit):
    obj, _, _ = synthetic_fit
    with pytest.warns(RuntimeWarning) as records:
        out = obj.fit(None)
    messages = [str(w.message) for w in records]
    for message, oid in [("overlap BC", 12), ("history unavailable", 35),
                         ("deletion influence", 51), ("stream sensitivity", 78)]:
        assert any(message in m and f"IDs {oid}" in m for m in messages)
    assert out["integration_ok"] and not out["flagged"].any()
    assert out["provisional"] and out["review_flagged"].all()
    np.testing.assert_array_equal(out["guide_unknown"], [0, 0, 1, 0])
    np.testing.assert_array_equal(out["high_influence"], [1, 0, 0, 0])
    np.testing.assert_array_equal(out["numerical_risk"], [0, 0, 0, 1])
    np.testing.assert_allclose(out["guide_overlap"][[0, 3]], 1.)
    assert out["omega_delete"][0] == -.03


def test_missing_influence_and_bad_optimizer_are_provisional(synthetic_fit):
    obj, optimizer, influence = synthetic_fit
    optimizer["agree"] = 1
    influence.update(influence_valid=False, influence_note="active bound", omega_sigma=np.nan)
    for key in ("omega_delete", "lc_omega_error", "target_omega_error"):
        influence[key][:] = np.nan
    with pytest.warns(RuntimeWarning) as records:
        out = obj.fit(None)
    messages = [str(w.message) for w in records]
    assert any("active bound" in m for m in messages)
    assert any("optimizer starts disagree" in m for m in messages)
    assert out["provisional"] and not out["optimizer_ok"] and not out["influence_valid"]
    assert np.isnan(out["omega_delete"]).all()
    assert out["integration_ok"]


def test_overlap_failure_is_provisional(synthetic_fit, monkeypatch):
    obj, _, _ = synthetic_fit

    def fail(*args):
        raise np.linalg.LinAlgError("Cholesky failed")

    monkeypatch.setattr(hd, "guide_overlap", fail)
    with pytest.warns(RuntimeWarning):
        out = obj.fit(None)
    assert out["integration_ok"]
    assert out["provisional"]
    assert out["guide_unknown"].all()
    assert np.isnan(out["guide_overlap"]).all()


@pytest.mark.parametrize("legacy", [False, True])
def test_refinement_targets_numerical_risk_not_leverage(legacy):
    from qvc.hubble.conditional_population import BOUNDS, SpectralInputs

    ids = np.array([51, 12, 35, 78, 91, 42])
    n = len(ids)
    spectra = SpectralInputs(
        np.linspace(.25, 2., n),
        np.linspace(17., 21., n),
        np.tile(np.eye(5) * .01, (n, 1, 1)),
        np.zeros(n), np.ones(n),
    )
    fit = dict(p=BOUNDS.mean(axis=1), object_id=ids,
               flagged=np.array([True, False, False, False, False, False]))
    if not legacy:
        fit.update(
            numerical_risk=ids == 12,
            guide_flagged=ids == 35,
            guide_unknown=ids == 78,
            high_influence=ids == 91,
            review_flagged=ids != 42,
        )
    runs = dict(fits={"all": fit}, training=[],
                keep={"all": np.ones(n, dtype=bool)})
    checks = hd.refinement_checks(runs, spectra, ids)
    assert set(checks) == ({51} if legacy else {51, 12, 35, 78})
    for oid, items in checks.items():
        assert len(items) == 1
        assert items[0].refresh_lc == (oid != 51)
        expected = hd.population_checks(
            spectra.take(np.flatnonzero(ids == oid)), [fit["p"]]
        )[0][0]
        np.testing.assert_allclose(items[0].population.mean, expected.population.mean)
        np.testing.assert_allclose(items[0].population.covariance,
                                   expected.population.covariance)
