"""Numerical checks of the two-DRW measurement proposal. No survey data."""

import numpy as np
import pytest
from scipy.special import expit, logsumexp, softmax
from scipy.stats import norm
from qvc.light_curve.two_drw import Likelihood, refinement, transport
from qvc.light_curve.two_drw.integration import Guide
from qvc.light_curve.two_drw.priors import prior
from test_two_drw import example


pytestmark = pytest.mark.usefixtures("synthetic_two_drw_template")

def test_transform_and_change_of_measure():
    rng = np.random.default_rng(400)
    x = rng.normal(size=(1400, 26))
    x[:, 3] += rng.choice([-4.0, 4.0], len(x))
    x[:, 1] += 0.4 * x[:, 5] ** 2
    x[:, 21] *= np.exp(0.2 * x[:, 20])
    h = transport.Proposal(x)
    assert h.split_axis == 3
    for m in h.maps:
        v, ld = m.inverse(x)
        np.testing.assert_allclose(m.forward(v), x, atol=1.0e-10)
        i = 23
        dx = 1.0e-5 * np.eye(x.shape[1])
        jac = (m.forward(v[i] + dx) - m.forward(v[i] - dx)) / 2.0e-5
        assert np.linalg.slogdet(jac)[1] == pytest.approx(ld[i], abs=1.0e-8)
    # h as the target has constant weights and every proposal must be accepted.
    _, w, root, rate = transport.sample(
        h, lambda x: logsumexp(h.score(x), 1), [735], 8, 8
    )
    np.testing.assert_allclose(w, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(rate, 1.0)
    assert len(np.unique(root)) == len(w)


@pytest.mark.parametrize("axis", [3, 23])
def test_mode_counts_do_not_set_probability(axis):
    # Deliberately reverse the two masses in the pilot.
    rng = np.random.default_rng(472)
    pilot = rng.normal(size=(3500, 26))
    pilot[:, axis] += rng.choice([-4.0, 4.0], len(pilot), p=[0.8, 0.2])
    h = transport.Proposal(pilot)
    assert h.split_axis == axis

    def f(x):
        u = x[:, axis]
        common = -0.5 * (x * x).sum(1) + 0.5 * u * u - 12.5 * np.log(2 * np.pi)
        return common + np.logaddexp(
            np.log(0.2) + norm.logpdf(u, -4.0), np.log(0.8) + norm.logpdf(u, 4.0)
        )

    x, w, _, _ = transport.sample(h, f, [2411], 12, 12)
    assert np.average(x[:, axis] > 0, weights=softmax(w)) == pytest.approx(
        0.8, abs=0.038
    )
    assert np.exp(logsumexp(w)) / len(w) == pytest.approx(1.0, abs=0.055)


def test_physical_coordinate_jacobian():
    # Test independently of transport by taking a numerical derivative of q(z).
    r = np.random.default_rng(425)
    model = Likelihood(example())
    p = model.prior
    g = Guide(np.zeros(3), np.diag([1.0, 0.3, 0.5]))
    z = r.normal(size=(12, 26))
    x = refinement.physical(p, z)
    dq = []
    for delta in 1.0e-5 * np.eye(26)[:3]:
        qp = p.coordinates(refinement.physical(p, z + delta))
        qm = p.coordinates(refinement.physical(p, z - delta))
        dq.append((qp - qm) / 2.0e-5)
    jac = np.linalg.slogdet(np.stack(dq, axis=2))[1]
    ref = (
        -model.cost(x)
        + g.log_density(p.coordinates(x))
        + norm.logpdf(z[:, 3:]).sum(1)
        + jac
    )
    np.testing.assert_allclose(
        refinement.log_density(model, g, z), ref, rtol=0, atol=3.0e-9
    )


def test_pilot_preserves_physical_coordinates():
    p = prior()
    v = np.random.default_rng(750).normal(size=(2, 220, 26))
    pts = refinement.pilot_points(p, v, np.zeros(v.shape[:2]), [1, 2])
    np.testing.assert_allclose(
        refinement.physical(p, pts),
        p.physical(p.center + v.reshape(-1, 26) @ p.root.T),
        atol=1.0e-12,
    )
    with pytest.raises(ValueError):
        transport.Proposal(v)


def test_exploration_preserves_the_physical_log_density():
    from qvc.light_curve.two_drw import exploration, sampler
    from qvc.light_curve.two_drw.integration import Guided

    gp = Likelihood(example())
    g = Guide(
        np.array([0.07, 0.43, 0.5]),
        np.array([[0.16, 0.03, 0.01], [0.03, 0.4, 0.02], [0.01, 0.02, 1.0]]),
    )
    z, C, meta = sampler.search(Guided(gp, g))
    cost, raw, initial = exploration.kernel(gp, g, z, C, meta["modes"])
    p = gp.prior
    np.testing.assert_allclose(
        refinement.physical(p, raw(initial)[0]),
        p.physical(p.center + meta["modes"] @ p.root.T),
        atol=5.0e-9,
    )
    rng = np.random.default_rng(78)
    pts = rng.normal(size=(4, 26)) * 0.3
    x, jac = raw(pts)
    actual = np.stack([cost(v) for v in pts])
    constant = actual[:, 0] + refinement.log_density(gp, g, x) + jac
    np.testing.assert_allclose(constant, constant[0], atol=1.0e-9)
    for v, a in zip(pts, actual):
        eps = 2.0e-5
        numerical = [
            (cost(v + j)[0] - cost(v - j)[0]) / (2 * eps) for j in eps * np.eye(26)
        ]
        np.testing.assert_allclose(numerical, a[1:], atol=2.0e-5, rtol=2.0e-5)


def test_precision_audit_uses_reported_prior_and_parent_masses():
    from qvc.hubble import conditional_population as cp
    from qvc.hubble.two_drw import prediction_audit

    pars = np.zeros(len(cp.NAMES))
    pars[[2, 3, 7, 8]] = [6.0, -3.0, 0.18, -0.3]
    rng = np.random.default_rng(826)
    q = rng.normal(size=(2, 512, 3)) * 0.2
    a = np.concatenate([q, rng.normal(size=(2, 512, 1)) * 0.1], axis=-1)
    J = rng.normal(size=(2, 512)) * 0.2
    item = dict(
        schema="qvc.two-drw.v1",
        model=prior().name,
        lc_nodes=a,
        object_id=92,
        log_jeffreys=J,
        ancestor=np.zeros((2, 512), dtype=int),
    )
    fit = dict(p=pars, object_id=np.array([92]))
    with pytest.warns(RuntimeWarning, match="Unresolved direct"):
        result = prediction_audit(fit, {92: item})
    assert result["flagged"][0] and result["stats"][0, 1] == pytest.approx(1.0)
    table = a.reshape(-1, 4).T.copy()
    table[3] = softmax(table[3])
    expected = cp.light_curve_summary(pars, table[None], J.reshape(1, -1))
    np.testing.assert_allclose(result["term"], expected["term"], rtol=1.0e-10)
    np.testing.assert_allclose(result["variance"], expected["variance"], rtol=1.0e-10)
    with pytest.raises(ValueError, match="Unmatched"):
        prediction_audit(fit, {92: {**item, "object_id": 93}})


def test_replay_keeps_the_likelihood_and_changes_only_the_proposal(monkeypatch):
    import warnings
    from qvc.light_curve.two_drw import integration as iv

    gp = Likelihood(example())
    g = Guide(np.zeros(3), np.diag([0.16, 0.4, 1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pilot = iv.integrate(gp.design, [iv.Check(g)], max_power=11, seed=2583)
    with pytest.raises(ValueError, match="fresh seed"):
        iv.integrate(gp.design, [iv.Check(g)], previous=pilot, seed=2583)

    from dataclasses import replace

    # Same ID, redshift and observation count, updated calibration or line fractions.
    for field in ("response", "flux", "error", "time"):
        changed = replace(gp.design, **{field: getattr(gp.design, field) * 1.001})
        with pytest.raises(ValueError, match="this design"):
            iv.integrate(changed, [iv.Check(g)], previous=pilot, seed=2584)

    # Test the exact replay algebra with a deliberately displaced, independent pilot.
    def mock(guided, z, C, meta, index, seed):
        rng = np.random.default_rng(5907)
        return rng.normal(size=(1024, 26)), dict(pilot_seeds=np.arange(4))

    monkeypatch.setattr(iv, "_explore", mock)
    store = {}
    original = refinement.draw

    def remember(model, guide, *args):
        x, w, r, info = original(model, guide, *args)
        store.update(q=model.prior.coordinates(x), w=w, g=guide)
        return x, w, r, info

    monkeypatch.setattr(refinement, "draw", remember)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = iv.integrate(
            gp.design, [iv.Check(g)], seed=8001, max_power=11, previous=pilot
        )
    np.testing.assert_allclose(result["lc_nodes"][..., :3], store["q"])
    np.testing.assert_allclose(
        result["lc_nodes"][..., 3] + store["g"].log_density(store["q"]),
        store["w"] - np.log(store["w"].size),
        atol=1.0e-10,
    )
    assert result["previous_seed"] == 2583 and result["seed"] == 8001
    with pytest.raises(ValueError, match="fresh seed"):
        iv.integrate(gp.design, [iv.Check(g)], previous=result, seed=2583)
    assert len(np.unique(result["starts"], axis=0)) == 4


def test_forecast_replay_removes_guide_even_when_jeffreys_interpolation_is_off(
    monkeypatch,
):
    from qvc.light_curve.two_drw import integration as iv
    import warnings

    gp = Likelihood(example())
    data = gp.design.clean()
    prev = dict(
        schema="qvc.two-drw.v1",
        model=gp.prior.name,
        object_id=data.object_id,
        nobs=len(data.time),
        design_digest=data.fingerprint(),
        prior_digest=gp.prior.fingerprint(),
        index=8,
        redshift=data.redshift,
        seed=7854,
        target_nodes=np.empty((2, 0, 4)),
    )
    # Deliberately bias the proposal relative to the true evaluation.
    monkeypatch.setattr(
        iv._PredictionGuide, "log_density", lambda self, q: 0.4 * q[..., 0] + q[..., 1]
    )

    def synthetic(gp, guide, cloud, index, seed, power, steps):
        x = refinement.physical(gp.prior, cloud[:512]).reshape(2, 256, 26)
        r = np.tile(np.arange(256), (2, 1))
        w = guide.log_density(gp.prior.coordinates(x))
        return x, w, r, {}

    monkeypatch.setattr(refinement, "draw", synthetic)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        report = iv.refine_prediction(
            data, prev, np.array([0.02, 128.0, 0.02]), seed=3005
        )
    np.testing.assert_allclose(report["lc_nodes"][..., 3], -np.log(512), atol=1.0e-11)
    assert report["nobs"] == prev["nobs"] and report["seed"] != prev["seed"]
    assert report["target_seed"] == prev["seed"] and len(report["starts"]) == 4
    with pytest.raises(ValueError, match="Invalid"):
        iv.refine_prediction(data, prev, np.array([0.1, 0.0, 0.9]), seed=3005)


def test_prediction_warns_when_weights_agree_but_distances_do_not():
    from qvc.hubble import conditional_population as cp
    from qvc.hubble.two_drw import prediction_audit

    p = cp.BOUNDS.mean(1)
    z = np.array([1.6])
    sp = cp.SpectralInputs(
        z, np.array([22.0]), np.eye(5)[None] * 0.001, np.zeros(1), np.ones(1)
    )
    nodes = np.zeros((2, 256, 4))
    nodes[1, :, 0] = 0.06
    row = dict(
        schema="qvc.two-drw.v1",
        model=prior().name,
        object_id=2,
        lc_nodes=nodes,
        log_jeffreys=np.zeros((2, 256)),
        ancestor=np.tile(np.arange(256), (2, 1)),
    )
    with pytest.warns(RuntimeWarning, match="Large distance split"):
        report = prediction_audit(dict(object_id=[2], p=p), {2: row}, spectra=sp)
    assert report["stats"][0, 0] == pytest.approx(0.0)
    assert report["large_split"][0] and not report["integration_ok"]
    assert report["split_mag"][0] == pytest.approx(0.06 * p[2])
    assert report["term"][0] == pytest.approx(0.03 * p[2])


def test_repeated_exploration_parents_do_not_collapse_proposal_support():
    rng = np.random.default_rng(2938)
    for n in (1, 12, 150):
        x = np.repeat(rng.normal(size=(n, 26)), 256 // n + 1, axis=0)
        h = transport.Proposal(x)
        u = h.initial(rng.uniform(size=(512, 27)))
        assert np.linalg.matrix_rank(u - u.mean(0)) == 26
        assert np.isfinite(h.score(u)).all()
        for part in h.maps:
            v, _ = part.inverse(u)
            np.testing.assert_allclose(part.forward(v), u, atol=1e-9)


def test_bound_roundoff_preserves_a_finite_pilot():
    from qvc.light_curve.two_drw import exploration

    gp = Likelihood(example())
    g = Guide(np.zeros(3), np.eye(3))
    v = np.zeros(26)
    v[:2] = [13.0, -13.0]
    fun, state = exploration._precondition(gp, g, v, np.eye(26), np.tile(v, (4, 1)))
    assert np.linalg.matrix_rank(state["B"]) == 26
    assert np.isfinite(state["offset"]).all()
    assert np.isfinite(fun(np.zeros(26))).all()
    assert np.all(np.abs(state["center"][:2]) < 24)


def test_prior_stamp_prevents_old_integration_resume():
    import qvc.light_curve.two_drw.integration as iv

    data=example().clean()
    gp=Likelihood(data)
    old=dict(schema="qvc.two-drw.v1", model=gp.prior.name, object_id=data.object_id,
             redshift=data.redshift, design_digest=data.fingerprint(), nobs=len(data.time), seed=19)
    with pytest.raises(ValueError,match="prior differs"):
        iv._validate_previous(gp,old,20,"qvc.two-drw.v1")
    with pytest.raises(ValueError,match="prior differs"):
        iv._validate_previous(gp,{**old,"prior_digest":"a"*64},20,"qvc.two-drw.v1")
    with pytest.raises(ValueError,match="prior differs"):
        iv.refine_prediction(data,old,np.array([.01,200.,.01]),seed=20)
    guide=Guide(np.zeros(3),np.eye(3))
    with pytest.raises(ValueError,match="prior differs"):
        iv.integrate(data,[iv.Check(guide)],previous={**old,"schema":"qvc.two-drw.eiv.v1"},seed=20)
    current = dict(old, prior_digest=gp.prior.fingerprint(), **gp.visit_record(np.zeros(26)))
    iv._validate_previous(gp,current,20,"qvc.two-drw.v1")


def test_prediction_archive_rejects_mixed_prior_laws():
    from qvc.hubble import conditional_population as cp
    from qvc.hubble.two_drw import prediction_audit

    p=prior(); nums=np.zeros((2,256,4)); anc=np.tile(np.arange(256),(2,1))
    base=dict(schema="qvc.two-drw.v1",model=p.name,lc_nodes=nums,log_jeffreys=np.zeros((2,256)),ancestor=anc)
    fit=dict(p=cp.BOUNDS.mean(1),object_id=np.array([2,3]))
    old={2:{**base,"object_id":2},3:{**base,"object_id":3}}
    # Ordinary historical physical processing remains legal.
    result=prediction_audit(fit,old)
    assert result["prior_digest"]=="historical-unversioned"
    current={k:{**v,"prior_digest":p.fingerprint()} for k,v in old.items()}
    with pytest.raises(ValueError,match="prior differs"):
        prediction_audit(fit,current)
    with pytest.raises(ValueError,match="Mixed independent"):
        prediction_audit(fit,{2:current[2],3:old[3]})
    result=prediction_audit({**fit,"prior_digest":p.fingerprint()},current)
    assert result["prior_digest"]==p.fingerprint()
