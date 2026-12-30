"""Independent checks of the visit screen and the joint Gaussian mixture."""

from dataclasses import replace
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import logsumexp, softmax

from qvc.light_curve.two_drw import Design, Likelihood
from qvc.light_curve.two_drw.priors import FIXED
from qvc.light_curve.two_drw.visits import classify, VISIT_ODDS
from test_two_drw import dense


pytestmark = pytest.mark.usefixtures("synthetic_two_drw_template")

def visits(n=12):
    rng = np.random.default_rng(299)
    size = n * 4
    contrasts = np.zeros((size, 4))
    contrasts[:4] = np.eye(4)
    contrasts[4:] = -np.tile(np.eye(4), (n - 1, 1)) / (n - 1)
    return Design(
        time=(np.repeat(4.0 * np.arange(n), 4) + np.tile(np.arange(4), n) * 0.002) / 2,
        band=np.tile(np.arange(4), n),
        survey=np.zeros(size),
        flux=np.ones(size),
        error=np.full(size, 0.025),
        jitter=rng.uniform(0.01, 0.04, size),
        calibration=rng.normal(0.0, 0.012, size=(size, 3)),
        wavelength=np.linspace(1800.0, 4500.0, 4),
        response=rng.uniform(0.005, 0.05, size=(4, 7)),
        contrasts=contrasts,
        extra_variance=np.linspace(0.0, 0.002, size),
        redshift=1.0,
        object_id=1,
    )


def test_screen_protects_target_and_ordinary_bands():
    d = visits()
    d.flux[:4] += 2
    # With constant neighbours this error unit includes the point's own error.
    unit = np.hypot(d.error[0], d.error[1])
    d.flux[16:20] -= unit * np.array([6.0, 5.0, 3.5, 2.8])
    d.flux[32:36] += unit * np.array([9.0, 3.9, 2.0, 0.0])
    copy = d.flux.copy()
    z = classify(d)
    assert_array_equal(np.flatnonzero(z["mask"]), [16, 17, 18, 32])
    assert_array_equal(z["visit"][z["mask"]], [16, 16, 16, 32])
    assert_allclose(z["score"][16:20], [-6, -5, -3.5, -2.8])
    assert_array_equal(d.flux, copy)
    assert not Likelihood(d, FIXED).visits


def test_opposite_directions_distinct_bands_and_independent_exposures():
    d = visits()
    d.flux[12:14] += [0.2, -0.2]
    assert not classify(d)["mask"].any()
    d.flux[13] += 0.4
    assert classify(d)["mask"].sum() == 2
    survey = replace(
        d,
        flux=d.flux.copy(),
        contrasts=np.zeros_like(d.contrasts),
        survey=np.ones(len(d.time)),
    )
    assert not classify(survey)["mask"].any()
    survey.flux[12] = -1.0
    assert_array_equal(np.flatnonzero(classify(survey)["mask"]), [12])
    bands = d.band.copy()
    bands[13] = bands[12]
    repeated = replace(d, contrasts=np.zeros_like(d.contrasts), band=bands)
    assert not classify(repeated)["mask"].any()


def test_observer_time_and_independent_reference_nights():
    d = visits(7)
    d.flux[-1] = -2.0
    assert classify(d)["mask"][-1]
    d.time[-4:] += 14.0  # Last separation is 32 d in the observed frame.
    assert not classify(d)["mask"].any()
    d.time[-4:] -= 14.0
    d.time[8:12] = d.time[4:8][-1] + 0.04
    assert not classify(d)["mask"].any()  # Two exposures count as one night.


def test_sparse_visit_likelihood_matches_independent_dense_sum():
    d = visits(9)
    d.flux[12:16] += [0.22, 0.18, 0.11, 0.025]
    d.flux[24] -= 0.37
    before = d.fingerprint()
    gp = Likelihood(d)
    assert gp.band.shape == (4, 10) and np.all(gp.band[:, 8] > 0.0)
    rows = gp.visits.rows
    assert_array_equal(rows, [12, 13, 14, 24])
    p = gp.prior
    z = np.random.default_rng(241).normal(0.0, 0.2, p.center.size)
    v = p.center + p.root @ z
    x = p.physical(v)
    terms = []
    states = np.array(list(product((0, 1), repeat=2)))
    for state in states:
        e = d.error.copy()
        e[rows] = np.hypot(e[rows], state[gp.visits.group])
        nll, target = dense(replace(d, error=e), x, False)
        lp = state.sum() * np.log(VISIT_ODDS) - 2 * np.log1p(VISIT_ODDS)
        terms.append(np.array([-nll, target]) + lp)
    l, t = logsumexp(terms, axis=0)
    assert_allclose(gp.log_target(x), t, atol=2.0e-9, rtol=0.0)
    assert_allclose(gp.cost(np.tile(x, (9, 1))), -l, atol=2.0e-9, rtol=0.0)
    loss, grad = gp.value(v, True)
    assert_allclose(loss, -l, atol=2.0e-9, rtol=0.0)
    step = np.eye(len(v)) * 2.0e-5
    fd = (gp.value(v + step) - gp.value(v - step)) / 4.0e-5
    assert_allclose(grad, fd, atol=2.0e-6, rtol=3.0e-5)
    log = gp.visit_record(z)
    assert_allclose(
        log["visit_p_extra_map"],
        softmax(np.array(terms)[:, 0]) @ states,
        atol=5.0e-10,
        rtol=0.0,
    )
    assert d.fingerprint() == before
    assert gp.matches_visits(log)
    assert not gp.matches_visits({})
    assert not gp.matches_visits(dict(log, visit_odds=0.005))
    assert Likelihood(visits()).matches_visits({})


def test_many_visits():
    d = visits(25)
    # Alternating signs keep the local baseline slow.
    for j in range(2, 23, 3):
        d.flux[4 * j : 4 * j + 2] += (-1) ** j * 0.55
    gp = Likelihood(d)
    assert len(gp.visits.ids) == 7
    p = gp.prior
    v = p.center.copy()
    value, grad = gp.value(v, True)
    assert np.isfinite(value) and np.isfinite(grad).all()
    direction = np.linspace(-0.03, 0.05, len(v))
    fd = (gp.value(v + direction * 1.0e-4) - gp.value(v - direction * 1.0e-4)) / 2.0e-4
    assert_allclose(grad @ direction, fd, atol=2.0e-6, rtol=2.0e-5)
    with pytest.raises(ValueError):
        classify(replace(d, time=d.time[::-1]))


def test_default_fitter_records_visits_and_prevents_stale_reuse(tmp_path, capsys):
    from qvc.light_curve.two_drw.cli import main
    from qvc.light_curve.two_drw.fit import load
    from qvc.light_curve.two_drw.integration import _validate_previous
    from qvc.light_curve.two_drw.priors import INDEPENDENT

    d = visits()
    d.response[:, 0] = 0.7
    d.flux[12:14] -= 0.85
    source = tmp_path / "light.npz"
    dest = tmp_path / "fit.npz"
    d.save(source)
    # A small particle budget deliberately triggers the precision warning.
    with pytest.warns(RuntimeWarning, match="integration"):
        main(
            [
                "--design",
                str(source),
                "--output-fit",
                str(dest),
                "--smc-power",
                "6",
                "--smc-max-power",
                "6",
            ]
        )
    result = load(dest)
    assert str(result["model"]) == INDEPENDENT
    assert "extra noise 1  Eligible measurements retained 2" in capsys.readouterr().out
    assert len(np.unique(result["starts"], axis=0)) == 4
    assert result["loss"].argmin() == result["winner"]
    assert result["nobs"] == len(d.time) and result["removed"] == 0
    assert result["design_digest"] == d.fingerprint()
    assert_array_equal(result["visit_ids"], [12])
    assert_array_equal(result["visit_rows"], [12, 13])
    assert_array_equal(result["visit_groups"], [0, 0])
    assert 0.99 < result["visit_p_extra_map"][0] <= 1
    gp = Likelihood(d)
    # This particular synthetic saturated posterior triggered the previous
    # weight-normalization roundoff. Compare its fitted value to both
    # explicitly enumerated visit states, marginalizing the imaging mix.
    p = gp.prior
    x = p.physical(p.center + p.root @ result["modes"][result["winner"]])
    terms = []
    for state in (0, 1):
        error = d.error.copy()
        error[gp.visits.rows] = np.hypot(error[gp.visits.rows], state)
        nll, _ = dense(replace(d, error=error), x, False)
        terms.append(-nll + state * np.log(VISIT_ODDS) - np.log1p(VISIT_ODDS))
    assert_allclose(result["visit_p_extra_map"][0], softmax(terms)[1], rtol=0, atol=2e-12)
    _validate_previous(gp, result, 314, str(result["schema"]))
    stale = {k: v for k, v in result.items() if not k.startswith("visit_")}
    with pytest.raises(ValueError, match="design"):
        _validate_previous(gp, stale, 314, str(result["schema"]))



def test_saturated_visit_probabilities_normalized_and_invalid_native_values_rejected(monkeypatch):
    from qvc.light_curve.two_drw import _native

    d = visits()
    d.flux[12:14] -= 0.85
    gp = Likelihood(d)
    assert len(gp.visits.ids) == 1 and gp.mixture
    x = gp._matrix(gp.prior.physical(gp.prior.center))
    m = len(gp.visits.rows)
    # A large common loss with a small difference previously let
    # exp(logw - logaddexp.reduce(logw)) sum to >1 at saturation.
    probability = np.ones(2)
    loss = np.array([1000.0, 1000.3125])

    def native(obs, *_args):
        i = 0 if obs is gp.laws[0] else 1
        moments = np.zeros(m * (m + 2))
        moments[-m:] = probability[i]
        return np.array([loss[i]]), moments

    monkeypatch.setattr(_native, "visit_likelihood", native)
    assert_array_equal(gp.visits.probabilities(gp, x), np.ones(1))
    # A handful of ulps from the native conditional summation can be
    # sanitized, but substantial errors must never be hidden by clipping.
    probability[0] = np.nextafter(1.0, np.inf)
    assert_array_equal(gp.visits.probabilities(gp, x), np.ones(1))
    for invalid in (-1e-6, 1.0 + 1e-6, np.nan, np.inf):
        probability[0] = invalid
        with pytest.raises(ArithmeticError, match="conditional visit probability"):
            gp.visits.probabilities(gp, x)
    probability[0] = 1.0
    loss[0] = -np.inf
    with pytest.raises(ArithmeticError, match="invalid MAP"):
        gp.visits.probabilities(gp, x)

def test_ordinary_curve_is_identical_to_gaussian_calculation():
    from qvc.light_curve.two_drw import _native

    d = visits(17)
    d.flux[:] += np.repeat(0.19 * np.sin(np.linspace(0.0, 3.0, 17)), 4)
    gp = Likelihood(replace(d, extra_variance=np.zeros_like(d.extra_variance)))
    assert not gp.visits
    x = gp.prior.physical(gp.prior.center)
    assert_array_equal(gp.cost(x), _native.evaluate(gp.laws[0], gp.band, x[None, :]))
    assert gp.visit_record(np.zeros_like(x)) == {}


def test_too_many_suspects_fails_loudly_instead_of_culling():
    d = visits(100)
    for j in range(2, 98, 4):
        d.flux[4 * j] += 1.4
    with pytest.raises(ValueError, match="integration budget"):
        Likelihood(d)
