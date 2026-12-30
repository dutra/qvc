"""Test physical sample mean pivots without changing native inference."""
import warnings
import numpy as np
import pytest
from scipy.special import softmax
from qvc.hubble import conditional_population as cp
from qvc.hubble.prediction_pivots import pivot_coordinates
from qvc.hubble.two_drw import prediction_audit
from qvc.light_curve.two_drw.priors import MAG, prior

P = np.array([.32, -23.1, 8.2, -2.8, np.log(.12), .31, -.08,
              np.log(.29), .2, np.log(.8), .4])


def spectra():
    z = np.array([.65, 1.4, 2.4])
    m = cp.distance(z, P[0])[0] - 24. + np.array([.3, -.4, .45])
    root = np.diag([.18, .09, .03, .04, .13])
    root[1, 0], root[2, 1], root[3, 0] = -.06, .02, -.015
    cov = np.repeat((root @ root.T)[None], len(z), axis=0)
    return cp.SpectralInputs(z, m, cov, np.array([.2, .5, .1]),
                             np.array([.92, .76, .85]))


def test_physical_pivot_equal_mean_over_retained_agns():
    rng = np.random.default_rng(12052)
    rows, expected = {}, []
    for i, oid in enumerate((17, 29, 63)):
        n = 128 * (i + 1)
        nodes = rng.normal(size=(2, n, 4)) * [.3, .4, .7, .1]
        nodes[..., :3] += [i * .15 - .25, i * .2, .08]
        j = .2 * rng.normal(size=(2, n))
        rows[oid] = dict(schema="qvc.two-drw.v1", model=prior().name,
                         object_id=oid, lc_nodes=nodes, log_jeffreys=j,
                         ancestor=np.tile(np.arange(n), (2, 1)))
        s, t, u, m = np.moveaxis(nodes, -1, 0)
        lw = m + j - .5 * ((u - P[8]) / np.exp(P[9]))**2
        lw -= .5 * ((t - np.log10(940 / 200)) / .55)**2
        w = softmax(lw)
        expected.append([np.sum(w * .2 * 10**s), np.sum(w * 200 * 10**t)])
    rows[17]["ancestor"][:] = 0
    ids = list(rows)
    original = P.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = prediction_audit(dict(p=P, object_id=ids), rows, spectra=spectra())
        pair = prediction_audit(dict(p=P, object_id=ids), rows, spectra=spectra(),
                                reference_pivots=(.24, 410.))
    expected = np.asarray(expected)
    np.testing.assert_allclose(out["pivots"], expected.mean(0), rtol=1e-13)
    np.testing.assert_allclose(out["mean_sigma"], expected[:, 0], rtol=1e-13)
    np.testing.assert_allclose(out["mean_tau"], expected[:, 1], rtol=1e-13)
    np.testing.assert_allclose(out["mean_sigma_fractional"], expected[:, 0] / MAG)
    assert out["pivot_units"] == ("mag-equivalent RMS", "rest day")
    np.testing.assert_allclose(np.exp(prior().pivot[0]), .2 / MAG)
    assert out["mean_sigma_fractional_unit"] == "fractional flux RMS"
    assert out["flagged"][0] and not np.allclose(out["pivots"], expected[1:].mean(0))
    assert not np.allclose(out["pivots"], [.2, 200.] * 10**np.array(
        [out["log_sigma"].mean(), out["log_tau"].mean()]))
    np.testing.assert_array_equal(P, original)
    residual, variance = cp.prediction_residual(P, spectra(), out)
    np.testing.assert_allclose(out["residual"], residual, atol=2e-14)
    np.testing.assert_allclose(out["total_variance"], variance, atol=2e-14)
    np.testing.assert_allclose(out["p_centered"][1] + out["centered_term"],
                               P[1] + out["term"], atol=2e-14)
    np.testing.assert_allclose(np.ptp(out["centered_stream_terms"], axis=1),
                               out["split_mag"], atol=2e-14)
    np.testing.assert_array_equal(pair["pivots"], [.24, 410.])
    np.testing.assert_allclose(pair["sample_mean_pivots"], out["pivots"])
    np.testing.assert_allclose(pair["residual"], out["residual"], atol=2e-14)
    np.testing.assert_array_equal(pair["variance"], out["variance"])


def test_translation_preserves_population_and_both_integrals():
    sp = spectra()
    centers, shift = pivot_coordinates(P, [.29, 425.])
    dm = np.r_[shift, 0.]
    old_mean, old_cov, old_modulus, old_lens = cp.population_moments(P, sp.arrays())
    new_mean, new_cov, new_modulus, new_lens = cp.population_moments(centers, sp.arrays())
    np.testing.assert_allclose(new_mean, old_mean - dm, atol=1e-14)
    np.testing.assert_array_equal(new_cov, old_cov)
    np.testing.assert_array_equal(new_modulus, old_modulus)
    np.testing.assert_array_equal(new_lens, old_lens)
    rng = np.random.default_rng(592)
    up, dn = np.empty((3, 4, 64)), np.empty((3, 5, 77))
    for i in range(3):
        for table in (up, dn):
            n = table.shape[2]
            table[i, :3] = rng.multivariate_normal(old_mean[i], old_cov[i], n).T
            table[i, 3:] = np.exp(rng.normal(size=table[i, 3:].shape))
    up_centered, dn_centered = up.copy(), dn.copy()
    up_centered[:, :3] -= dm[:, None]
    dn_centered[:, :3] -= dm[:, None]
    f_native = cp.ConditionalPopulationFit(sp, up, dn)
    f_centered = cp.ConditionalPopulationFit(sp, up_centered, dn_centered)
    np.testing.assert_allclose(f_native.per_object(P), f_centered.per_object(centers),
                               atol=1e-13)
    loss, grad = f_native.loss(P)
    centered_loss, centered_grad = f_centered.loss(centers)
    assert loss == pytest.approx(centered_loss, abs=1e-13)
    jac = np.eye(len(P))
    jac[1, 2:4] = shift
    np.testing.assert_allclose(grad, jac.T @ centered_grad, atol=1e-10)
    assert centers[1] == pytest.approx(P[1] + P[2:4] @ shift)
    assert centers[5] == pytest.approx(P[5] - shift[1])
    for pivots in ([0., 425.], [.29, -3.], [.29, np.nan], [.29]):
        with pytest.raises(ValueError, match="positive physical"):
            pivot_coordinates(P, pivots)


def test_fit_samples_passes_native_starts_and_reports_centered_population(monkeypatch):
    from qvc.hubble import two_drw as hd

    sp = spectra()
    ids = np.array([13, 27, 51])
    p = prior()
    rng = np.random.default_rng(409)
    starts = P + rng.normal(size=(4, len(P))) * .001
    nodes = rng.normal(size=(2, 80, 4)) * .2
    eiv, stand = [], {}
    for oid, z in zip(ids, sp.z):
        common = dict(object_id=int(oid), model=p.name, design_digest=f"design_{oid}",
                      lc_nodes=nodes.copy(), ancestor=np.tile(np.arange(80), (2, 1)))
        eiv.append(dict(**common, schema="qvc.two-drw.eiv.v1", source="smc", redshift=z,
                        population_pivot=p.pivot, population_units=p.units,
                        target_nodes=nodes.copy()))
        stand[int(oid)] = dict(**common, schema="qvc.two-drw.v1",
                               log_jeffreys=np.zeros((2, 80)))

    def fit(self, actual):
        np.testing.assert_array_equal(actual, starts)
        return dict(p=P.copy(), loss=2.5, agree=4, best=0,
                    starts=[dict(converged=True, start=x.copy()) for x in actual],
                    object_id=self.object_ids, integration_ok=True)

    monkeypatch.setattr(hd.IndependentPopulationFit, "fit", fit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = hd.fit_samples(sp, ids, eiv, starts, standalone=stand,
                             reference_pivots=(.3, 420.))
    fit, prediction = out["fits"]["all"], out["predictions"]["all"]
    np.testing.assert_array_equal(fit["p"], P)
    np.testing.assert_array_equal(fit["reporting_pivots"], [.3, 420.])
    np.testing.assert_array_equal(fit["p_centered"], prediction["p_centered"])
    np.testing.assert_array_equal([x["start"] for x in fit["starts"]], starts)
    np.testing.assert_array_equal(eiv[0]["lc_nodes"], nodes)
    assert fit["loss"] == 2.5
