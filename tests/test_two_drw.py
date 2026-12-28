"""Generated visits and independent dense linear-system references, no catalogs."""

from dataclasses import replace
import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov, expm
from scipy.special import expit, softmax
from scipy.stats import multivariate_normal

from qvc.light_curve.two_drw import (
    DEFAULT_MODEL,
    MODELS,
    Design,
    Likelihood,
    spectral_response,
    spectral_response_from_catalog,
    continuum,
)
from qvc.light_curve.two_drw.fit import fit, save, load, diagnostics, likelihood_table
from qvc.light_curve.two_drw.priors import (
    FIXED, INDEPENDENT, MAG, MAX_RESPONSE, RESPONSE,
    HISTORICAL_INDEPENDENT_PRIOR, prior,
)
from qvc.light_curve.two_drw.sampler import forward, law


def example():
    gen = np.random.default_rng(614)
    n = 20
    bands = np.arange(n) % 4
    survey = np.arange(n) // 8
    weights = np.zeros((n, 4))
    weights[:4] = 0.5 * np.eye(4)
    weights[4:8] = -0.5 * np.eye(4)
    responses = gen.uniform(0.005, 0.04, (4, 7))
    responses[:, 0] = gen.uniform(0.4, 0.8, 4)
    return Design(
        time=np.repeat(np.cumsum(gen.uniform(1, 500, n // 2)), 2),
        band=bands,
        survey=survey,
        flux=1.0 + gen.normal(0.0, 0.1, n),
        error=gen.uniform(0.03, 0.08, n),
        jitter=gen.uniform(0.04, 0.16, n),
        calibration=gen.normal(size=(n, 3)) * 0.017,
        wavelength=np.linspace(1600.0, 4900.0, 4),
        response=responses,
        contrasts=weights,
        extra_variance=np.r_[0.1, np.zeros(n - 1)],
        redshift=1.2,
        object_id=17,
    )


def dense(data, x, fixed):
    """Use serial filters, not the kernel's signed parallel expansion."""
    T = np.exp(x[1])
    logw = np.log(data.wavelength / 2500.0)
    f, r, d, gap = (
        (0.55, 9.0, 2.0, 0.75)
        if fixed
        else (expit(x[15]), 1 + np.exp(x[16]), np.exp(x[24]), x[25])
    )
    fast = T / (1 + f * (r - 1))
    slow = r * fast
    tau = [fast, slow]
    parents = [None, None]

    def echo(time, driver=0):
        tau.append(time)
        parents.append(driver)
        return len(tau) - 1

    if fixed:
        e2, e12, blr = echo(2.0), echo(12.0), echo(68.0)
    else:
        disks = [echo(v) for v in d * np.exp(4 * logw / 3)]
        slow_disk = echo(d, 1)
        lines = [echo(0.35 * v, echo(0.65 * v)) for v in np.exp(x[3:8])] + [
            echo(np.exp(x[8]))
        ]
    matrix = np.diag(-1.0 / np.array(tau))
    for j in range(2, len(tau)):
        matrix[j, parents[j]] = 1.0 / tau[j]
    noise = np.zeros_like(matrix)
    noise[0, 0] = 2.0 / fast
    noise[1, 1] = 2.0 / slow
    stationary = solve_continuous_lyapunov(matrix, -noise)
    H = np.zeros((4, len(matrix)))
    norm = np.sqrt(
        (1.0 - f) * fast / (fast + d) + f * (1.0 if fixed else slow / (slow + d))
    )
    for i, (lam, amp) in enumerate(zip(logw, data.response)):
        a = amp[0] * np.exp(x[2] * lam) / norm
        pre = a * np.sqrt(1.0 - f) * np.exp(-gap * f * lam)
        red = a * np.sqrt(f) * np.exp(gap * (1.0 - f) * lam)
        if fixed:
            delta = d * np.exp(lam * 4 / 3)
            H[i, [0, e2, e12]] = pre * np.array(
                [np.interp(delta, [0, 2, 12], v) for v in np.eye(3)]
            )
            H[i, 1] = red
            H[i, blr] = 0.5 * np.sum(amp[1:5]) / np.sqrt(stationary[blr, blr])
            H[i] /= MAG
        else:
            H[i, disks[i]] = pre
            H[i, slow_disk] = red
            H[i, lines] = amp[1:] * np.exp(x[9:15]) * np.sqrt(1 - f) / norm
            H[i] *= np.exp(x[20 + i])
    H *= np.exp(x[0])
    B = H[data.band]
    C = np.zeros((len(B), len(B)))
    for i in range(len(B)):
        for j in range(i + 1):
            C[i, j] = C[j, i] = (
                B[i] @ expm(matrix * (data.time[i] - data.time[j])) @ stationary @ B[j]
            )
    C += data.calibration @ data.calibration.T
    if fixed:
        C += 0.6**2 * (data.band[:, None] == data.band)
    C += np.diag(
        data.error**2
        + data.jitter**2 * np.exp(2 * x[(3 if fixed else 17) + data.survey])
    )
    y = data.flux - (1.0 if fixed else np.exp(x[20 + data.band]))

    def score(P):
        def part(C):
            return multivariate_normal.logpdf(P.T @ y, cov=P.T @ C @ P)

        return np.logaddexp(
            np.log(0.99) + part(C),
            np.log(0.01) + part(C + np.diag(data.extra_variance)),
        )

    return -score(np.eye(len(B))), score(data.contrasts)


@pytest.mark.parametrize("name", MODELS)
def test_exact_flux_and_projection(name):
    data = example()
    gp = Likelihood(data, name)
    p = gp.prior
    rng = np.random.default_rng(124)
    # Include simultaneous cross-band visits and the fourth band in survey 2.
    v = p.center + rng.normal(size=len(p.center)) @ p.root.T
    x = p.physical(v)
    expected, imaging = dense(data, x, p.fixed)
    np.testing.assert_allclose(gp.cost(np.tile(x, (11, 1))), expected, atol=2.0e-9)
    np.testing.assert_allclose(gp.log_target(x), imaging, atol=2.0e-9)
    value, grad = gp.value(v, True)
    assert abs(value - expected) < 2.0e-9
    delta = 1e-5 * np.eye(len(v))
    diff = (gp.value(v + delta) - gp.value(v - delta)) / 2.0e-5
    np.testing.assert_allclose(diff, grad, rtol=5.0e-5, atol=2.0e-6)
    if not p.fixed:
        # A repeated eigenvalue must not induce a singular transition.
        x[24] = np.log(continuum(x)["tau_fast"]) - 4.0 / 3.0 * np.log(
            data.wavelength[0] / 2500.0
        )
        np.testing.assert_allclose(gp.cost(x), dense(data, x, False)[0], atol=2e-9)
        a = gp.log_jeffreys(x[None])
        np.testing.assert_allclose(
            a, Likelihood(replace(data, flux=-data.flux)).log_jeffreys(x[None])
        )


def test_epoch_filter_and_spectrum():
    data = example()
    n = 12
    flux = np.ones(n)
    flux[0] = 80.0
    weights = np.zeros((n, 4))
    weights[:, 0] = -1 / n
    weights[1, 0] += 1.0
    obj = replace(
        data,
        time=np.arange(n) * 14.0,
        band=np.zeros(n),
        survey=np.zeros(n),
        flux=flux,
        contrasts=weights,
        error=np.full(n, 0.01),
        jitter=np.full(n, 0.02),
        calibration=np.zeros((n, 0)),
        extra_variance=np.zeros(n),
    )
    cleaned = obj.clean()
    assert cleaned.removed == 1 and cleaned.clean() is cleaned
    np.testing.assert_allclose(cleaned.contrasts.sum(0), 0.0, atol=1.0e-13)
    assert replace(obj, flux=np.roll(flux, 1)).clean().removed == 0
    assert replace(obj, flux=np.where(flux > 1.0, -0.01, flux)).clean().removed == 0
    rng = np.random.default_rng(620)
    narrow = rng.uniform(0.05, 0.07, (19, 4))
    cont = np.full_like(narrow, 0.6)
    zero = np.zeros_like(narrow)
    response = spectral_response(cont, narrow + 0.15, narrow, zero, zero, np.eye(4))
    np.testing.assert_allclose(response[:, 0], 0.6)
    np.testing.assert_allclose(response[:, 1:].sum(1), 0.15)
    with pytest.raises(ValueError):
        replace(data, survey=np.full(len(data.time), 3))
    with pytest.raises(ValueError):
        replace(data, time=data.time[::-1])


def test_spectral_response_from_catalog():
    rng = np.random.default_rng(101)
    grouped = rng.uniform(0.003, 0.02, (4, 4))
    grouped[1] = 0
    names = ("mgii", "civ", "ciii", "other_broad")
    row = {}
    for band, values in zip("ugri", grouped):
        broad = values.sum()
        row[f"f_line_psf_{band}"] = broad + 0.07
        row[f"f_broad_psf_{band}"] = broad
        # The independent narrow median differs from line minus broad.
        row[f"f_narrow_psf_{band}"] = 0.06
        row[f"f_cont_psf_{band}"] = 0.5
        row[f"f_bc_psf_{band}"] = 0.08
        row[f"f_feii_psf_{band}"] = 0.03
        for name, value in zip(names, values):
            row[f"f_broad_{name}_psf_{band}"] = value
    r = spectral_response_from_catalog(row)
    np.testing.assert_allclose(r[:, 1:5], grouped)
    np.testing.assert_allclose(r.sum(axis=1), 0.61 + grouped.sum(axis=1))
    np.testing.assert_array_equal(r[1, 1:5], np.zeros(4))
    key = "f_broad_civ_psf_r"
    for wrong in (-1.0, np.nan, 0.1):
        with pytest.raises(ValueError, match="broad"):
            spectral_response_from_catalog({**row, key: wrong})
    row.pop(key)
    row["f_civ_psf_r"] = 0.04
    with pytest.raises(ValueError, match="Regenerate"):
        spectral_response_from_catalog(row)


def test_prior_removal_and_ancestry():
    p = prior()
    x = p.physical(
        p.center + np.random.default_rng(5).normal(size=(2, 256, 26)) @ p.root.T
    )
    W = np.random.default_rng(71).normal(size=x.shape[:2])
    mass = likelihood_table(p, x, W)
    np.testing.assert_allclose(
        mass[..., 3] + p.log_interim(x) + np.log(W.size), W, atol=1e-14
    )
    assert diagnostics(np.zeros_like(W), np.zeros_like(W, dtype=int))[1] == 1.0
    assert diagnostics(np.zeros_like(W))[1] == 256
    q = continuum(x)
    np.testing.assert_allclose(
        q["T"],
        q["tau_fast"] * (1.0 - expit(x[..., 15])) + q["tau_slow"] * expit(x[..., 15]),
    )
    assert np.all(q["tau_uv"] > q["T"]) and np.all(q["sf100"] > 0)
    assert DEFAULT_MODEL == INDEPENDENT
    assert prior(FIXED).center.size == 6
    assert p.center.size == 26


def test_triangular_jacobian():
    rng = np.random.default_rng(83)
    for n in (6, 26):
        v = rng.normal(size=n)
        H = np.tril(rng.normal(size=(n, n)), k=-1) * 0.06 + np.eye(n)
        coeff = law(rng.normal(size=(n, n, n)), 0.84)

        def f(x):
            return forward(x, np.zeros(n), H, coeff)

        delta = 1.0e-5 * np.eye(n)
        J = (f(v + delta)[0] - f(v - delta)[0]) / 2.0e-5
        np.testing.assert_allclose(np.linalg.slogdet(J)[1], f(v[None])[1], atol=1.0e-7)


@pytest.mark.parametrize("name", MODELS)
def test_full_fit_and_schema(tmp_path, name):
    path = tmp_path / "input.npz"
    data = example()
    data.save(path)
    with pytest.warns(RuntimeWarning, match="integration"):
        result = fit(Design.load(path), model=name, power=6, max_power=6)
    assert len(np.unique(result["starts"], axis=0)) == 4
    assert np.argmin(result["loss"]) == result["winner"]
    assert result["lc_nodes"].shape == result["target_nodes"].shape == (2, 64, 4)
    assert result["ancestor"].shape == (2, 64)
    assert np.isclose(np.exp(result["log_direct"]).sum(), 1.0)
    out = tmp_path / "out.npz"
    save(result, out)
    tab = load(out, model=name)
    assert tab["prior_digest"] == prior(name).fingerprint()
    if name == FIXED:
        assert np.all(tab["lag_days"] == 68.0)
        with pytest.raises(ValueError):
            load(out)
    else:
        assert tab["lag_days"].shape == tab["responsivity"].shape == (2, 64, 6)
        assert np.all((tab["responsivity"] > 0) & (tab["responsivity"] < MAX_RESPONSE))
        assert np.ptp(tab["lag_days"][..., 0]) > 0


def test_carbon_response_doubles_old_prior_at_entire_latent_support():
    from scipy.special import logit

    p = prior(INDEPENDENT)
    old_median = np.array([0.45, 0.70, 0.55, 0.65, 0.35, 0.70])
    grow = np.array([1., 2., 2., 1., 1., 1.])
    np.testing.assert_array_equal(RESPONSE, grow*old_median)
    np.testing.assert_array_equal(MAX_RESPONSE, grow*2.5)
    np.testing.assert_allclose(np.exp(p.physical(p.center)[9:15]), RESPONSE, rtol=1e-15)
    rng = np.random.default_rng(622)
    x = np.broadcast_to(p.center, (300, len(p.center))).copy()
    x[:, 9:15] = rng.uniform(-12., 12., size=(len(x), 6))
    physical = p.physical(x)
    old_u = logit(old_median/2.5) + 1.25*x[:, 9:15]
    old_response = 2.5*expit(old_u)
    np.testing.assert_allclose(np.exp(physical[:, 9:15]), grow*old_response, rtol=3e-15)
    np.testing.assert_allclose(
        p.derivative(x, physical)[:, 9:15],
        1.25*(1-old_response/2.5),
        atol=2e-15, rtol=1e-9,
    )
    # Stable logit maps retain the same log-responsivity Jacobian and
    # unchanged limits for all non-carbon groups.
    assert np.all(np.exp(physical[:, 9:15]) <= MAX_RESPONSE)
    assert prior(FIXED).physical(prior(FIXED).center).shape == (6,)


def test_carbon_prior_likelihood_gradient_matches_old_prior_double_design(monkeypatch):
    from scipy.special import logit

    data = example()
    gp_new = Likelihood(data, INDEPENDENT)
    doubled = data.response.copy()
    doubled[:, 2:4] *= 2.0
    gp_equivalent = Likelihood(replace(data, response=doubled), INDEPENDENT)
    p = gp_new.prior
    old_median = np.array([0.45, 0.70, 0.55, 0.65, 0.35, 0.70])
    for latent in (np.zeros(26), np.random.default_rng(109).normal(size=26)*.6):
        u = p.center + p.root@latent
        x_new = p.physical(u)
        x_old = x_new.copy()
        old_logit = logit(old_median/2.5) + 1.25*u[9:15]
        x_old[9:15] = np.log(2.5) - np.logaddexp(0., -old_logit)
        np.testing.assert_allclose(x_new[10:12]-x_old[10:12], np.log(2.), atol=1e-15)
        np.testing.assert_array_equal(x_new[:9],x_old[:9])
        np.testing.assert_array_equal(x_new[15:],x_old[15:])
        value_new, gradient_new = gp_new.value(u, True)
        value_old, gradient_old = gp_equivalent.cost(x_old, True)
        old_derivative = p.derivative(u, x_new)
        old_derivative[9:15] = 1.25*(1.-np.exp(x_old[9:15])/2.5)
        np.testing.assert_allclose(value_new, value_old, atol=2e-10)
        np.testing.assert_allclose(gradient_new, gradient_old*old_derivative, atol=2e-8, rtol=2e-8)
        np.testing.assert_allclose(gp_new.log_target(x_new), gp_equivalent.log_target(x_old), atol=2e-10)
        np.testing.assert_allclose(gp_new.cost(x_old), dense(data, x_old, False)[0], atol=2e-9)
        # The physical input is interpreted directly, even when it came
        # from a historical fit. Only the latent prior mapping was changed.
        np.testing.assert_array_equal(data.response, gp_new.design.response)

    # The standalone expected-information factor also changes through its
    # nominal response prior. Reproduce the historical doubled-design
    # sensitivity with the historical prior, including this factor.
    from qvc.light_curve.two_drw import priors as prior_module

    info_points = np.tile(x_new, (3, 1))
    info_points[:, 0] += [-.1, 0., .1]
    expected_information = gp_new.log_jeffreys(info_points)
    monkeypatch.setattr(prior_module, "RESPONSE", old_median)
    monkeypatch.setattr(prior_module, "MAX_RESPONSE", np.full(6, 2.5))
    np.testing.assert_allclose(
        gp_equivalent.log_jeffreys(info_points), expected_information,
        atol=1e-9, rtol=1e-9,
    )


def test_historical_physical_archive_and_latent_only_rejection(tmp_path):
    p = prior()
    path = tmp_path / "historical.npz"
    physical = np.array([[[.45,.7,.55,.65,.35,.70]]])
    latent = np.ones((4, 26))
    metadata = dict(schema="qvc.two-drw.v1", model=p.name, modes=latent, starts=latent)
    np.savez(path, **metadata, responsivity=physical)
    readback = load(path)
    assert readback["prior_digest"] == HISTORICAL_INDEPENDENT_PRIOR
    np.testing.assert_array_equal(readback["responsivity"], physical)
    assert "modes" not in readback and "starts" not in readback
    with np.load(path) as original:
        np.testing.assert_array_equal(original["modes"], latent)
    np.savez(path, **metadata)
    with pytest.raises(ValueError, match="prior differs"):
        load(path)
    np.savez(path, **metadata, prior_digest="")
    with pytest.raises(ValueError, match="Invalid two-DRW prior digest"):
        load(path)
    np.savez(path, **metadata, prior_digest=p.fingerprint())
    np.testing.assert_array_equal(load(path)["modes"], latent)
    fixed = prior(FIXED)
    np.savez(path, schema="qvc.two-drw.v1", model=FIXED, modes=np.zeros((4,6)))
    assert load(path,model=FIXED)["prior_digest"] == fixed.fingerprint()


def test_prior_stamp_changes_with_response_law_and_does_not_affect_design(monkeypatch):
    import qvc.light_curve.two_drw.priors as priors

    design = example()
    data_digest = design.fingerprint()
    independent = prior().fingerprint()
    fixed = prior(FIXED).fingerprint()
    monkeypatch.setattr(priors, "RESPONSE", np.array([.45,.70,.55,.65,.35,.70]))
    monkeypatch.setattr(priors, "MAX_RESPONSE", np.full(6, 2.5))
    assert prior().fingerprint() != independent
    assert prior(FIXED).fingerprint() == fixed
    assert design.fingerprint() == data_digest
