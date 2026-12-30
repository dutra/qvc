"""Independent checks on the EIV measurement integrals. All inputs generated here."""

from dataclasses import replace
import warnings

import numpy as np
import pytest
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal
from test_two_drw import example

from qvc.light_curve.two_drw import Likelihood
from qvc.light_curve.two_drw.priors import prior
from qvc.light_curve.two_drw import integration as eiv
from qvc.light_curve.two_drw import sampler
from qvc.light_curve.two_drw.fit import reliable


pytestmark = pytest.mark.usefixtures("synthetic_two_drw_template")

def guide():
    b = np.array([[0.24, 0, 0], [0.15, 0.43, 0], [0.11, -0.3, 0.9]])
    return eiv.Guide(np.array([0.04, 0.62, -0.12]), b @ b.T)


def test_normalization_and_interim_removal():
    g = guide()
    gp = Likelihood(example().clean())
    p = gp.prior
    tilted = eiv.Guided(gp, g)
    x = p.center + p.root @ np.linspace(-1.1, 0.6, len(p.center))
    y = p.physical(x)
    q = p.coordinates(y)
    value, grad = tilted.value(x, True)
    reference = multivariate_normal.logpdf(q, g.mean, g.covariance)
    assert value == pytest.approx(gp.value(x)[0] - reference + p.log_interim(y))
    h = 2.0e-5
    basis = h * np.eye(len(x))
    approx = (tilted.value(x + basis) - tilted.value(x - basis)) / (2 * h)
    np.testing.assert_allclose(grad, approx, atol=1.0e-5, rtol=1.0e-5)
    # Changing the guide must leave the same integrand once restored at q.
    second = eiv.Guide(g.mean + 0.2, g.covariance * 1.8)
    assert value + g.log_density(q) == pytest.approx(
        eiv.Guided(gp, second).value(x)[0] + second.log_density(q)
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_conditional_truncation_tails(sign):
    p = prior()
    lo, hi = (p.bounds[:, :2] - p.pivot[:2]) / p.units[:2]
    B = guide().factor
    g = eiv.Guide(np.array([sign * 18.0, sign * 23.0, -0.1]), B @ B.T)
    q, density = g.draw(p, eiv._normal_nodes([56, 56], 9, 3))
    assert np.isfinite(density).all()
    assert (q[:, :2] > lo).all() and (q[:, :2] < hi).all()
    # Full support divided by the product of conditional CDF widths.
    from scipy.stats import truncnorm

    z = np.linalg.solve(B, (q - g.mean).T).T
    ref = -0.5 * (z[:, 2] ** 2 + np.log(2 * np.pi)) - np.log(B[2, 2])
    for k in range(2):
        center = g.mean[k] + z[:, :k] @ B[k, :k]
        scale = B[k, k]
        ref += truncnorm.logpdf(
            q[:, k],
            (lo[k] - center) / scale,
            (hi[k] - center) / scale,
            loc=center,
            scale=scale,
        )
    np.testing.assert_allclose(density, ref, atol=2.0e-10)


def test_no_contrast_support_integral_and_cut():
    obj = example()
    gp = Likelihood(replace(obj, contrasts=np.zeros_like(obj.contrasts)).clean())
    assert not len(gp.targets)
    p = gp.prior
    lower, upper = (p.bounds[:, :2] - p.pivot[:2]) / p.units[:2]
    sd = np.array([1.2, 1.0, 0.6])
    mean = np.r_[lower[0] + 0.01, upper[1] + 0.02, -0.3]
    target = eiv.Guide(mean, np.diag(sd**2))
    exact = (
        ndtr((upper - mean[:2]) / sd[:2]) - ndtr((lower - mean[:2]) / sd[:2])
    ).prod()
    check = eiv.Check(target, lambda q, side: np.log(ndtr(q[..., 2])))
    for method, tol in ((eiv._targeting, 1.0e-4), (eiv._tilted_targeting, 1.8e-2)):
        table = method(gp, target, 54, 27, 13)
        mass = np.exp(logsumexp(table[:, :, 3] + check.density(table, "targeting")))
        assert mass == pytest.approx(
            exact * ndtr(mean[2] / np.sqrt(1 + sd[2] ** 2)), abs=tol
        )


def test_defensive_bridge_against_integrable_skew():
    # E[e^(.35 X_1 - .2 X_2^2)] with independent N(0,1) variates.
    target = lambda x: 0.35 * x[:, 0] - 0.2 * x[:, 1] ** 2
    x, w, ancestors = sampler.anneal(
        (np.array([0.3, 0.15]), np.diag([1.1, 0.92])), target, [37, 6], 14
    )
    assert np.mean(np.exp(w)) == pytest.approx(
        np.exp(0.35**2 / 2) / np.sqrt(1.4), abs=0.012
    )
    assert np.average(x[:, 0], weights=np.exp(w)) == pytest.approx(0.35, abs=0.025)
    assert len(np.unique(ancestors)) < len(w)


def test_two_drws_full_tables_keep_failed_audit():
    g = guide()
    checks = [eiv.Check(g)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = eiv.integrate(example(), checks, seed=177, index=22, max_power=11)
    assert result["n_target"] == 4
    assert result["prior_digest"] == prior().fingerprint()
    assert len(np.unique(result["starts"], axis=0)) == 4
    assert result["winner"] == np.argmin(result["loss"])
    up, down = eiv.audit(result, checks)
    assert result["integration_ok"] == (reliable(up[0]) and reliable(down[0]))

    # Skipping a pass probability on either side changes this test.
    def gate(q, side):
        if side == "light_curve":
            return np.where(q[..., 0] == result["lc_nodes"][0, 0, 0], 0.0, -500.0)
        return np.full(q.shape[:-1], -0.2)

    a, b = eiv.audit(result, [eiv.Check(g, gate)])
    assert not reliable(a[0])
    np.testing.assert_allclose(b, down, atol=1.0e-10)
    copied = {**result, "ancestor": np.zeros_like(result["ancestor"])}
    assert eiv.audit(copied, checks)[0][0, 1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        eiv.audit(result, [eiv.Check(g, lambda q, _: np.ones(q.shape[:-1]))])


def test_conditional_likelihood_with_different_budgets_and_gates(monkeypatch):
    from qvc.hubble import conditional_population as cp
    from qvc.hubble import two_drw as hd
    from qvc.hubble.quality_cuts import log_selection, LightCurveGate
    from qvc.hubble.host_cut import HostGate
    from scipy.special import log_expit

    ids = np.arange(11, 15)
    z = np.linspace(0.33, 2.4, 4)
    sp = cp.SpectralInputs(
        z,
        np.linspace(19.0, 22.0, 4),
        np.tile(0.0025 * np.eye(5), (4, 1, 1)),
        np.zeros(4),
        np.ones(4),
    )
    pars = cp.BOUNDS.mean(axis=1)
    pars[cp.NAMES.index("rho_sigma_eta")] = .45
    p = prior()
    true_gates = [
        (
            "independent",
            HostGate("logistic", np.r_[0.55, 0.65, 0.11, 0.05], 1, 3, 0.5, 0.01, {}),
        ),
        ("light_curve", LightCurveGate(np.r_[0.19, -0.41, 0.07, 0.23], 1, {})),
    ]
    gates = [hd.Selection(tuple(true_gates), np.ones(1)) for _ in ids]
    check = hd.population_checks(sp, [pars], gates)
    rows = []
    rng = np.random.default_rng(344)
    for i in range(len(ids)):

        def sample(n):
            pop = check[i][0].population
            q = rng.multivariate_normal(pop.mean, pop.covariance, size=(2, n))
            return eiv.table(q, -pop.log_density(q))

        n = (128, 512, 128, 512)[i]
        rows.append(
            dict(
                object_id=ids[i],
                schema="qvc.two-drw.eiv.v1",
                model=p.name,
                source="smc",
                population_pivot=p.pivot,
                population_units=p.units,
                redshift=z[i],
                lc_nodes=sample(n),
                ancestor=np.tile(np.arange(n), (2, 1)),
                target_nodes=sample(512),
            )
        )
    rows[-1]["ancestor"][:] = 0
    with pytest.raises(ValueError, match="Mixed independent"):
        hd.IndependentPopulationFit(sp, ids, [{**rows[0], "prior_digest":p.fingerprint()}, *rows[1:]], selection=gates)
    obj = hd.IndependentPopulationFit(sp, ids, rows, selection=gates)
    assert obj.prior_digest == "historical-unversioned"
    current = hd.IndependentPopulationFit(sp, ids, [{**row, "prior_digest":p.fingerprint()} for row in rows], selection=gates)
    assert current.prior_digest == p.fingerprint()
    vals = obj.per_object(pars)[0]
    status = obj.audit(pars)
    assert len(obj.blocks) == 2 and status["lc_flagged"][-1]
    assert not status["target_flagged"][1]

    def manually(r, col):
        q = r[col][..., :3]
        s, t, c = ((q - np.r_[0.0, 0.4, 0.0]) / np.r_[0.2, 0.45, 1.0]).T
        f = log_expit(0.55 + 0.65 * s + 0.11 * t + 0.05 * c)
        if col == "target_nodes":
            f += log_expit(0.19 - 0.41 * s + 0.07 * t + 0.23 * c)
        return logsumexp(f) - np.log(f.size)

    for j, row in enumerate(rows):
        assert vals[j] == pytest.approx(
            manually(row, "lc_nodes") - manually(row, "target_nodes"), abs=2.0e-10
        )
        up, dn = eiv.audit(row, check[j])
        np.testing.assert_allclose(
            up[0], status["lc_stats"][j], rtol=1.0e-10, atol=1.0e-10
        )
        np.testing.assert_allclose(
            dn[0], status["target_stats"][j], rtol=1.0e-10, atol=1.0e-10
        )
    # The scaled training draws use both streams before multiplying any gates.
    from qvc.hubble.quality_cuts import latent_draws

    sub = rows[0]
    A = sub["lc_nodes"].reshape(-1, 4).T.copy()
    A[3] = np.exp(A[3] - A[3].max())
    pre = sp.take(np.array([0]))
    expected = latent_draws(pars, pre, A[None], np.random.default_rng(103))
    q = hd.training_draws(pars, pre, ids[:1], [sub], np.random.default_rng(103))
    np.testing.assert_allclose(q, expected)
    draws = hd.training_draws(pars, sp, ids, rows, np.random.default_rng(65), draws=32)
    assert draws.shape == (len(ids), 32, 3)
    assert np.isfinite(draws).all()
    with pytest.raises(ValueError, match="Unmatched"):
        hd.training_draws(pars, sp, ids[::-1], rows, np.random.default_rng(65))
    loss, grad = obj.loss(pars)
    assert -loss == pytest.approx(vals.sum(), abs=2.0e-9)
    jac = np.array(
        [
            (obj.loss(pars + h)[0] - obj.loss(pars - h)[0]) / (2.0 * abs(h).max())
            for h in np.diag(cp.SCALE * 1.0e-5)
        ]
    )
    np.testing.assert_allclose(grad, jac, rtol=2.0e-5, atol=2.0e-5)
    with pytest.raises(ValueError, match="Unmatched"):
        hd.IndependentPopulationFit(sp, ids[::-1], rows)
    with pytest.raises(ValueError, match="independent cuts"):
        log_selection(
            true_gates[::-1], np.ones((1, 1)), np.zeros((1, 5, 3)), "targeting"
        )
    with pytest.raises(ValueError, match="population definition"):
        hd.IndependentPopulationFit(
            sp, ids, [{**r, "population_units": p.units * 2} for r in rows]
        )
    # Isolate reporting from the optimizer. A final check cannot be satisfied
    # by passing pilot statistics or by a nominal particle count.
    monkeypatch.setattr(
        cp.ConditionalPopulationFit, "fit", lambda self, s, t: dict(p=pars)
    )
    with pytest.warns(RuntimeWarning, match="Unresolved final integration"):
        out = obj.fit(None)
    assert out["lc_stats"][-1, 1] == pytest.approx(1)
    assert not out["integration_ok"]


def test_simultaneous_epochs_and_thread_local_history():
    """Shared likelihood objects must not share the reverse-pass workspace."""
    from concurrent.futures import ThreadPoolExecutor

    data = example()
    rng = np.random.default_rng(4608)
    cases = []
    for length in (20, 13, 9, 18):
        kwargs = {
            key: np.asarray(getattr(data, key))[:length]
            for key in (
                "time",
                "band",
                "survey",
                "error",
                "jitter",
                "flux",
                "calibration",
                "extra_variance",
                "contrasts",
            )
        }
        gp = Likelihood(replace(data, **kwargs))
        p = gp.prior
        for _ in range(3):
            x = p.physical(p.center + p.root @ rng.normal(size=len(p.center)))
            cases.append((gp, x))

    def run(index):
        model, params = cases[index]
        v, grad = model.cost(params, True)
        return np.r_[v, grad]

    expected = np.stack([run(i) for i in range(len(cases))])
    assert np.isfinite(expected).all()
    active = rng.integers(0, len(cases), 150)
    with ThreadPoolExecutor(max_workers=3) as workers:
        actual = np.stack(list(workers.map(run, active)))
    np.testing.assert_array_equal(actual, expected[active])


def test_fold_trained_selection_on_whole_parent(monkeypatch):
    """Check training membership, redraws, order, dependence and warning propagation."""
    from qvc.hubble import (
        two_drw as hd,
        conditional_population as cp,
        quality_cuts as qc,
    )

    n = 120
    rng = np.random.default_rng(217819)
    ids = rng.permutation(n) + 1
    plate = np.repeat(np.arange(n // 2) + 1, 2)
    z = rng.uniform(0.4, 3.0, n)
    sp = cp.SpectralInputs(
        z,
        rng.normal(20.0, 0.8, n),
        np.tile(0.005 * np.eye(5), (n, 1, 1)),
        np.zeros(n),
        np.ones(n),
    )
    par = cp.BOUNDS.mean(1)
    pri = prior()
    pops = hd.population_checks(sp, [par])
    rows = []
    for j, (check,) in enumerate(pops):
        pop = check.population
        m = 64 * (1 + j % 2)
        x = rng.multivariate_normal(pop.mean, pop.covariance, (2, m))
        a = eiv.table(x, -pop.log_density(x))
        rows.append(
            dict(
                object_id=ids[j],
                schema="qvc.two-drw.eiv.v1",
                model=pri.name,
                source="smc",
                redshift=z[j],
                nobs=300 + j,
                population_pivot=pri.pivot,
                population_units=pri.units,
                lc_nodes=a,
                ancestor=np.tile(np.arange(m), (2, 1)),
                target_nodes=a.copy(),
            )
        )
    start = par + rng.normal(size=(4, len(par))) * 0.001
    fits = []

    # The estimator is tested separately. Hold it fixed to test which objects
    # train each gate and which warnings propagate.
    def solve(self, starts):
        np.testing.assert_array_equal(starts, start)
        fits.append(self.object_ids)
        return dict(
            p=par,
            best=0,
            agree=4,
            starts=[dict(converged=True) for _ in starts],
            integration_ok=len(fits) != 3,
            object_id=self.object_ids,
            flagged=(np.arange(len(self.object_ids)) == 0) & (len(fits) == 3),
        )

    monkeypatch.setattr(hd.IndependentPopulationFit, "fit", solve)
    spectral = qc.Cut("spectrum", rng.uniform(size=n) < 0.73)
    loocv = qc.Cut("LC quality", rng.uniform(size=n) < 0.79, "light_curve")
    out = hd.fit_samples(
        sp,
        ids,
        rows,
        start,
        samples={"s": [spectral], "both": [spectral, loocv]},
        plate=plate,
        survey=np.repeat("SDSS", n),
    )
    folds = qc.plate_folds(plate)
    assert len(fits) == 1 + qc.FOLDS + 2
    np.testing.assert_array_equal(ids, fits[0])
    for f in range(qc.FOLDS):
        np.testing.assert_array_equal(ids[folds != f], fits[f + 1])
        one, two = out["gates"]["both"][f]
        assert one[1].fit["n"] == np.count_nonzero(folds != f)
        assert two[1].fit["n"] == np.count_nonzero((folds != f) & spectral.passed)
        assert len(one[1].fit["starts"]) == len(two[1].fit["starts"]) == 4
    np.testing.assert_array_equal(fits[-1], ids[loocv.passed & spectral.passed])
    assert out["fits"]["all"]["integration_ok"]
    assert out["fits"]["both"]["own_integration_ok"]
    assert not out["fits"]["both"]["integration_ok"]
    checks = hd.refinement_checks(out, sp, ids)
    oid = fits[2][0]
    assert set(checks) == {oid}
    expected = sum(oid in q for q in fits)
    assert len(checks[oid]) == expected
    assert sum(c.log_pass is None for c in checks[oid]) == qc.FOLDS
    with pytest.raises(ValueError, match="Parent order"):
        hd.refinement_checks(out, sp, ids[::-1])
    with pytest.raises(ValueError, match="designs differ"):
        hd.fit_samples(sp, ids, rows, start, standalone={int(k): {} for k in ids})
    with pytest.raises(ValueError, match="independent"):
        hd.fit_samples(sp, ids, rows, start, samples={"wrong": [loocv, spectral]})


@pytest.mark.parametrize("tilted", [False, True])
def test_defensive_targeting_over_physical_rectangle(tilted):
    """Closed-form check with a pass law, a nuisance and distant populations."""
    g = guide()
    p = prior()
    # Independent nuisance in the calibrated noise prior.
    k = 17
    assert np.count_nonzero(p.root[k]) == 1

    class Analytic:
        prior = p

        @staticmethod
        def log_target(x):
            # A nonconstant targeting likelihood, including nuisance dependence.
            v = (x[:, k] - p.center[k]) / p.root[k, k]
            return -0.5 * v**2

    gp = Analytic()
    proposal = eiv._tilted_targeting if tilted else eiv._targeting
    a = proposal(gp, g, 7097, 34, 13)
    orig = a.copy()
    y = eiv._cover_targeting(gp, g, 7097, 34, a, tilted=tilted)
    np.testing.assert_array_equal(orig, a)
    assert y.shape == (2, 8192 + 4096, 4)
    assert np.isfinite(y).all()
    lo, hi = (p.bounds[:, :2] - p.pivot[:2]) / p.units[:2]
    assert (y[..., :2] >= lo).all() and (y[..., :2] <= hi).all()
    for mu in (np.array([0.02, 0.54, -0.2]), np.array([-1.23, -1.69, 1.25])):
        sd = np.array([0.25, 0.44, 0.92])
        pop = eiv.Guide(mu, np.diag(sd**2))
        check = eiv.Check(pop, lambda q, side: np.log(ndtr(q[..., 2])))
        exact = (ndtr((hi - mu[:2]) / sd[:2]) - ndtr((lo - mu[:2]) / sd[:2])).prod()
        exact *= ndtr(mu[2] / np.sqrt(1 + sd[2] ** 2)) / np.sqrt(2)
        mass = np.exp(logsumexp(y[..., 3] + check.density(y, "targeting")))
        assert mass == pytest.approx(exact, rel=0.045)
        if mu[0] < -1:
            # Reweighting the local samples alone gives a false tiny denominator.
            narrow = np.exp(logsumexp(a[..., 3] + check.density(a, "targeting")))
            assert abs(mass - exact) < abs(narrow - exact) / 10



def test_only_failed_targeting_is_replaced(monkeypatch):
    data = example().clean()
    g = guide()
    checks = [eiv.Check(g)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pilot = eiv.integrate(data, checks, seed=8162, max_power=11)
    # A verified numerator and a degenerate reference targeting integral.
    n = 512
    q = np.broadcast_to(g.mean, (2, n, 3))
    pilot.update(
        lc_nodes=eiv.table(q, np.zeros((2, n))),
        ancestor=np.tile(np.arange(n), (2, 1)),
        target_nodes=eiv.table(q, np.pad(np.full((2, 1), 200.0), ((0, 0), (0, n - 1)))),
    )
    up, down = eiv.audit(pilot, checks)
    assert reliable(up[0]) and not reliable(down[0])

    def unexpected(*args):
        pytest.fail("a targeting-only failure must not refit the light curve")

    monkeypatch.setattr(eiv, "_search", unexpected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = eiv.integrate(data, checks, seed=9128, previous=pilot, index=5)
    assert result["target_power"] == 14
    assert result["target_index"] == 5
    assert result["target_broad_per_stream"] == 2**12
    assert result["target_seed"] == 9128 and result["lc_seed"] == 8162
    np.testing.assert_array_equal(result["seeds_used"], [8162, 9128])
    np.testing.assert_array_equal(result["lc_nodes"], pilot["lc_nodes"])
    np.testing.assert_array_equal(result["ancestor"], pilot["ancestor"])
    np.testing.assert_array_equal(result["previous_target_stats"], down)
    assert result["target_nodes"].shape == (2, 2**14 + 2**12, 4)
    assert result["target_stats"][0, 1] > down[0, 1]
    with pytest.raises(ValueError, match="fresh seed"):
        eiv.integrate(data, checks, previous=result, seed=8162)

    # The final fit can also uncover missed proposal support, even when
    # both light-curve streams agree. Targeting-only replay is then unsafe.
    class FreshSearch(Exception):
        pass

    def reached_search(*args):
        raise FreshSearch

    monkeypatch.setattr(eiv, "_search", reached_search)
    with pytest.raises(FreshSearch):
        eiv.integrate(data, [eiv.Check(g, refresh_lc=True)], seed=9237, previous=pilot)
