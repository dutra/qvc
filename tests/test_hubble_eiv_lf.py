"""Tests for the latent-luminosity errors-in-variables AGN likelihood."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from qvc.hubble import hubble_eiv_lf as E
from qvc.hubble.hubble_completeness_refactored import COMPLETENESS_MAG_COL, COMPLETENESS_MAG_ERR_COL
from qvc.hubble.hubble_likelihood import log_likelihood
from qvc.hubble.hubble_model import AgnPivotContext, get_model_params

PIVOTS = (np.log10(0.2), np.log10(200.0))
TRUTH = {
    "M0_agn": -22.0,
    "alpha_agn": 7.5,
    "beta_agn": -2.7,
    E.EIV_LOG_ETA_PARAM: np.log(0.08),
    E.EIV_TAU0_PARAM: 0.05,
    E.EIV_TAU_LUM_PARAM: -0.1,
    E.EIV_LOG_TAU_STD_PARAM: np.log(0.25),
}


def _pivot_context():
    return AgnPivotContext(
        observable_names=("log_sigma_uv", "log_tau_uv_rf"),
        values=PIVOTS,
        z_range=(0.44, 3.16),
        reference_object_ids=("a",),
        rule="fixed_sigma_tau_v1",
    )


def _quadratic_table(n, u0=10.0, u1=32.0, du=0.05, slope=1.5, curv=-0.08, centre=21.0):
    u = np.arange(u0, u1 + 0.5 * du, du)
    row = slope * (u - centre) + curv * (u - centre) ** 2
    return np.tile(row, (n, 1)), u0, du, (slope, curv, centre)


def _mock(n=3000, seed=3, sigma_m=0.0, eta=0.08, slope=1.5, curv=-0.08, centre=21.0, cosmo=None):
    """Draw from the latent-lf generative model with a quadratic ln psi(u) and a flux limit."""
    rng = np.random.default_rng(seed)
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3) if cosmo is None else cosmo
    z = rng.uniform(0.5, 3.0, 20 * n)
    # u ~ psi(u) on [17, 24.4]: rejection sampling of the quadratic log density
    grid = np.linspace(17.0, 24.4, 2000)
    lp = slope * (grid - centre) + curv * (grid - centre) ** 2
    cdf = np.cumsum(np.exp(lp - lp.max()))
    cdf /= cdf[-1]
    u = np.interp(rng.random(z.size), cdf, grid)
    mu = cosmo.distmod(z).value
    off = rng.normal(0.2, 0.05, z.size)
    L = u - mu - off
    p = TRUTH
    t = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT)
    t = t + rng.normal(0, np.exp(p[E.EIV_LOG_TAU_STD_PARAM]), z.size)
    s = (L - p["M0_agn"] - p["beta_agn"] * t) / p["alpha_agn"] + rng.normal(0, eta, z.size)
    m_err = np.full(z.size, 0.02)
    m = L + mu + rng.normal(0, sigma_m, z.size) + rng.normal(0, 1, z.size) * m_err
    m_att = m + off
    keep = np.flatnonzero(m_att < rng.uniform(22.5, 23.5, z.size))[:n]  # magnitude-only selection
    assert keep.size == n
    es = np.full(keep.size, 0.11)
    et = np.full(keep.size, 0.15)
    cv = 0.86 * es * et
    g1, g2 = rng.normal(size=(2, keep.size))
    s_obs = s[keep] + es * g1
    t_obs = t[keep] + cv / es * g1 + np.sqrt(et**2 - (cv / es) ** 2) * g2
    data = {
        "object_id": np.arange(keep.size).astype(str),
        "z": z[keep],
        "z_err": np.zeros(keep.size),
        "apparent_mag_2500": m[keep],
        "apparent_mag_2500_err": m_err[keep],
        COMPLETENESS_MAG_COL: m_att[keep],
        COMPLETENESS_MAG_ERR_COL: m_err[keep],
        "log_sigma_uv": s_obs + PIVOTS[0],
        "log_tau_uv_rf": t_obs + PIVOTS[1],
        "log_sigma_uv_std_psd": es,
        "log_tau_uv_rf_std_psd": et,
        "log_sigma_uv_log_tau_uv_rf_cov_psd": cv,
    }
    # compact (z, u) table: the quadratic ln psi is redshift independent here
    table, u0, du, _ = _quadratic_table(2, slope=slope, curv=curv, centre=centre)
    data.update({E.EIV_LNPSI_COL: table.astype(np.float32), E.EIV_Z0_COL: 0.0, E.EIV_DZ_COL: 5.0,
                 E.EIV_U0_COL: u0, E.EIV_DU_COL: du})
    return data


def _standard_labels(cosmo_model="FlatLambdaCDM"):
    """Relation and cosmology columns of a latent-lf run (its labels without the hyperparameters)."""
    _, labels, _ = get_model_params(cosmo_model, only_agn=True, eiv_mode="latent-lf", prior_profile="centered_lcdm_om01")
    hyper = E.eiv_hyper_labels()
    return [label for label in labels if label not in hyper]


def _theta(params, cosmo_values, labels):
    full = dict(params)
    full.update(cosmo_values)
    return np.array([full[k] for k in labels])


def test_default_model_params_unchanged_and_eiv_labels_appended():
    base = get_model_params("FlatLambdaCDM", only_agn=True, prior_profile="centered_lcdm_om01")
    eiv = get_model_params(
        "FlatLambdaCDM", only_agn=True, prior_profile="centered_lcdm_om01", eiv_mode="latent-lf"
    )
    assert base[1] == ["M0_agn", "alpha_agn", "beta_agn", "log_f", "H0", "Om0"]
    # latent-lf: no magnitude scatter parameter (log_f), the hyperparameters follow the other columns
    assert eiv[1] == ["M0_agn", "alpha_agn", "beta_agn", "H0", "Om0"] + E.eiv_hyper_labels()
    assert "log_f" not in eiv[0] and not hasattr(E, "EIV_LOG_F_PRIOR")
    free = get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", eiv_free_error_scale=True)
    assert free[1][-1] == E.EIV_LOG_ERR_SCALE_PARAM
    with pytest.raises(ValueError):
        get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", use_redshift_log_f_term=True)
    with pytest.raises(ValueError):
        E.normalize_eiv_mode("hierarchical")


def _x_marginal(p, L, s_obs, t_obs, C):
    """Analytic N(x_obs; xbar(L), Sigma + C) of the latent-lf model."""
    a, b = p["alpha_agn"], p["beta_agn"]
    st2 = np.exp(2 * p[E.EIV_LOG_TAU_STD_PARAM])
    eta2 = np.exp(2 * p[E.EIV_LOG_ETA_PARAM])
    tbar = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT)
    sbar = (L - p["M0_agn"] - b * tbar) / a
    S = np.array([[(b / a) ** 2 * st2 + eta2, -(b / a) * st2], [-(b / a) * st2, st2]]) + C
    r = np.stack([s_obs - sbar, t_obs - tbar], -1)
    q = np.einsum("...i,ij,...j->...", r, np.linalg.inv(S), r)
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(S)))


def test_regressor_marginal_matches_direct_integration():
    """N(x_obs; xbar, Sigma + C) equals int N(x_obs; x, C) p(t | L) p(s | L, t) ds dt."""
    p = TRUTH
    C = np.array([[0.11**2, 0.86 * 0.11 * 0.15], [0.86 * 0.11 * 0.15, 0.15**2]])
    Ci = np.linalg.inv(C)
    st = np.exp(p[E.EIV_LOG_TAU_STD_PARAM])
    eta = np.exp(p[E.EIV_LOG_ETA_PARAM])
    for L, s_obs, t_obs in ((-25.3, -0.3, 0.2), (-23.9, -0.1, -0.4), (-26.8, -0.6, 0.5)):
        tbar = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT)
        ts = tbar + np.linspace(-7 * st, 7 * st, 801)
        T = ts[:, None]
        sbar = (L - p["M0_agn"] - p["beta_agn"] * T) / p["alpha_agn"]
        u = np.linspace(-7, 7, 801)[None, :]
        S_ = sbar + eta * u  # (nt, ns) true s nodes, uniform in u
        dx_s = s_obs - S_
        dx_t = t_obs - T
        meas = np.exp(-0.5 * (Ci[0, 0] * dx_s**2 + 2 * Ci[0, 1] * dx_s * dx_t + Ci[1, 1] * dx_t**2)) / (
            2 * np.pi * np.sqrt(np.linalg.det(C))
        )
        inner = np.trapezoid(meas * np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi), u[0], axis=1)
        direct = np.trapezoid(inner * np.exp(-0.5 * ((ts - tbar) / st) ** 2) / (np.sqrt(2 * np.pi) * st), ts)
        assert _x_marginal(p, L, s_obs, t_obs, C) == pytest.approx(direct, rel=1e-6)


def test_conditional_matches_brute_force_integration():
    rng = np.random.default_rng(1)
    n = 5
    table, u0, du, (slope, curv, centre) = _quadratic_table(n)
    kw = dict(
        dm_obs=rng.normal(-25.0, 1.0, n),
        m_att=rng.uniform(18.0, 22.0, n),
        v_mag=rng.uniform(0.05, 0.6, n) ** 2,
        s_obs=rng.normal(0.0, 0.2, n),
        t_obs=rng.normal(0.0, 0.3, n),
        var_s=np.full(n, 0.11**2),
        var_t=np.full(n, 0.15**2),
        cov_st=np.full(n, 0.86 * 0.11 * 0.15),
    )
    ll = E.eiv_lf_conditional(TRUTH, lnpsi_table=table, u0=u0, du=du, **kw)
    for i in range(n):
        sd = np.sqrt(kw["v_mag"][i])
        g = np.linspace(-9, 9, 4001)
        L = kw["dm_obs"][i] + sd * g
        u = kw["m_att"][i] + sd * g
        prior = np.exp(slope * (u - centre) + curv * (u - centre) ** 2 - 0.5 * g * g)
        C = np.array([[kw["var_s"][i], kw["cov_st"][i]], [kw["cov_st"][i], kw["var_t"][i]]])
        px = _x_marginal(TRUTH, L, kw["s_obs"][i], kw["t_obs"][i], C)
        brute = np.log(np.trapezoid(prior * px, g) / np.trapezoid(prior, g))
        assert ll[i] == pytest.approx(brute, abs=1e-4)


def test_quadrature_converges_with_nodes():
    data = _mock(n=400)
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    kw = dict(mu_cosmo=cosmo.distmod(data["z"]).value, sigma_lens=np.zeros(400), sigma_mu_z=np.zeros(400), pivots=PIVOTS)
    ll24, blob = E.eiv_lf_agn_loglike(TRUTH, data, n_nodes=24, **kw)
    ll96, _ = E.eiv_lf_agn_loglike(TRUTH, data, n_nodes=96, **kw)
    assert ll24 == pytest.approx(ll96, abs=1e-3)
    assert blob.shape == (3, 400)
    assert np.all(blob[2] > 0)


def test_flat_lf_limit_is_gaussian_inverse_regression():
    n = 50
    rng = np.random.default_rng(4)
    table = np.zeros((n, 441))
    dm = rng.normal(-25, 1, n)
    s_obs = rng.normal(0, 0.2, n)
    t_obs = rng.normal(0, 0.3, n)
    p = dict(TRUTH)
    v = np.full(n, 1e-8)
    ll = E.eiv_lf_conditional(
        p, dm_obs=dm, m_att=np.full(n, 20.0), v_mag=v, s_obs=s_obs, t_obs=t_obs,
        var_s=np.full(n, 0.01), var_t=np.full(n, 0.02), cov_st=np.full(n, 0.005),
        lnpsi_table=table, u0=10.0, du=0.05,
    )
    a, b = p["alpha_agn"], p["beta_agn"]
    st2 = np.exp(2 * p[E.EIV_LOG_TAU_STD_PARAM])
    eta2 = np.exp(2 * p[E.EIV_LOG_ETA_PARAM])
    tbar = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (dm - E.EIV_TAU_LUM_PIVOT)
    sbar = (dm - p["M0_agn"] - b * tbar) / a
    S = np.array([[(b / a) ** 2 * st2 + eta2 + 0.01, -(b / a) * st2 + 0.005], [-(b / a) * st2 + 0.005, st2 + 0.02]])
    r = np.column_stack([s_obs - sbar, t_obs - tbar])
    expected = -0.5 * np.einsum("ni,ij,nj->n", r, np.linalg.inv(S), r) - 0.5 * np.log(np.linalg.det(S)) - np.log(2 * np.pi)
    np.testing.assert_allclose(ll, expected, atol=1e-9)



def _conditional_with_tau_z(params, tau_z, zeta, *, dm_obs, m_att, v_mag, s_obs, t_obs, var_s, var_t, cov_st,
                            lnpsi_table, u0, du, lnpsi_rows=None, n_nodes=E.EIV_DEFAULT_NODES):
    """ln p(x_obs | m, z) of the earlier model, tbar = tau0 + tau_L (L - L_ref) + tau_z zeta (reference copy)."""
    M0, alpha, beta = params["M0_agn"], params["alpha_agn"], params["beta_agn"]
    eta2 = np.exp(2.0 * params[E.EIV_LOG_ETA_PARAM])
    st2 = np.exp(2.0 * params[E.EIV_LOG_TAU_STD_PARAM])
    g, lnw = E._gh_nodes(n_nodes)
    offs = np.sqrt(v_mag)[:, None] * g[None, :]
    lnprior = lnw[None, :] + E._interp_rows(lnpsi_table, u0, du, m_att[:, None] + offs, rows=lnpsi_rows)
    L = dm_obs[:, None] + offs
    tbar = params[E.EIV_TAU0_PARAM] + params[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT) + (tau_z * zeta)[:, None]
    sbar = (L - M0 - beta * tbar) / alpha
    ratio = beta / alpha
    s_ss = ratio * ratio * st2 + eta2 + var_s
    s_tt = st2 + var_t
    s_st = -ratio * st2 + cov_st
    det = s_ss * s_tt - s_st * s_st
    rs = s_obs[:, None] - sbar
    rt = t_obs[:, None] - tbar
    quad = (s_tt[:, None] * rs * rs - 2.0 * s_st[:, None] * rs * rt + s_ss[:, None] * rt * rt) / det[:, None]
    a = lnprior - 0.5 * quad - 0.5 * np.log(det)[:, None] - np.log(2.0 * np.pi)
    return E._logsumexp_rows(a) - E._logsumexp_rows(lnprior)


def test_model_without_redshift_term_equals_earlier_model_at_tau_z_zero():
    """By default tau_z is fixed at 0: no eiv_tau_z parameter, and the likelihood is the earlier one at tau_z = 0."""
    assert E.EIV_TAU_Z_FIXED == 0.0
    assert E.eiv_hyper_labels() == [E.EIV_LOG_ETA_PARAM, E.EIV_TAU0_PARAM, E.EIV_TAU_LUM_PARAM, E.EIV_LOG_TAU_STD_PARAM]
    data = _mock(n=500)
    inputs = E._eiv_inputs(TRUTH, data, **_kw(data))
    zeta = np.log10((1.0 + data["z"]) / 2.5)  # earlier redshift variable, pivot z = 1.5
    np.testing.assert_array_equal(inputs.pop("zeta"), zeta)
    ll = E.eiv_lf_conditional(TRUTH, **inputs)
    np.testing.assert_allclose(ll, _conditional_with_tau_z(TRUTH, 0.0, zeta, **inputs), rtol=0, atol=1e-12)
    assert np.max(np.abs(ll - _conditional_with_tau_z(TRUTH, -0.6, zeta, **inputs))) > 1e-3


def test_free_tau_z_is_the_earlier_model(monkeypatch):
    """QVC_EIV_TAU_Z_FIXED=free samples eiv_tau_z; the likelihood is then the earlier model at that tau_z."""
    monkeypatch.setattr(E, "EIV_TAU_Z_FIXED", None)
    assert E.eiv_hyper_labels() == [E.EIV_LOG_ETA_PARAM, E.EIV_TAU0_PARAM, E.EIV_TAU_LUM_PARAM, E.EIV_LOG_TAU_STD_PARAM,
                                    E.EIV_TAU_Z_PARAM]
    assert E.eiv_hyper_labels(free_error_scale=True)[-1] == E.EIV_LOG_ERR_SCALE_PARAM
    data = _mock(n=500)
    p = dict(TRUTH, **{E.EIV_TAU_Z_PARAM: -0.6})
    inputs = E._eiv_inputs(p, data, **_kw(data))
    zeta = inputs.pop("zeta")
    ll = E.eiv_lf_conditional(dict(p), zeta=zeta, **inputs)
    np.testing.assert_allclose(ll, _conditional_with_tau_z(p, -0.6, zeta, **inputs), rtol=0, atol=1e-12)
    with pytest.raises(KeyError):
        E.eiv_lf_conditional(dict(TRUTH), zeta=zeta, **inputs)  # free tau_z must be in the parameter point
    # the functions built on a per-object tau0 see tau0 + tau_z zeta
    folded = E.eiv_params_at_redshift(p, data["z"])
    assert E.EIV_TAU_Z_PARAM not in folded
    np.testing.assert_allclose(folded[E.EIV_TAU0_PARAM], TRUTH[E.EIV_TAU0_PARAM] - 0.6 * zeta)

def test_luminosity_pivot_is_a_reparametrization_of_tau0(monkeypatch):
    """Moving L_ref by d equals shifting tau0 by tau_L * d; the pivot is -24 mag."""
    assert E.EIV_TAU_LUM_PIVOT == -24.0
    rng = np.random.default_rng(11)
    n = 200
    table = np.zeros((1, 400))
    kw = dict(
        dm_obs=rng.normal(-24.5, 1.0, n), m_att=np.full(n, 20.0), v_mag=np.full(n, 0.04),
        s_obs=rng.normal(0, 0.2, n), t_obs=rng.normal(0, 0.3, n),
        var_s=np.full(n, 0.01), var_t=np.full(n, 0.02), cov_st=np.full(n, 0.005),
        lnpsi_table=table, u0=10.0, du=0.05,
    )
    reference = E.eiv_lf_conditional(dict(TRUTH), **kw)
    d = -1.0
    monkeypatch.setattr(E, "EIV_TAU_LUM_PIVOT", E.EIV_TAU_LUM_PIVOT + d)
    shifted = dict(TRUTH)
    shifted[E.EIV_TAU0_PARAM] = TRUTH[E.EIV_TAU0_PARAM] + TRUTH[E.EIV_TAU_LUM_PARAM] * d
    np.testing.assert_allclose(E.eiv_lf_conditional(shifted, **kw), reference, atol=1e-10)


def test_log_likelihood_eiv_ignores_selection_and_prefers_truth():
    data = _mock(n=2500)
    ctx = _pivot_context()
    _, labels, _ = get_model_params(
        "FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf", prior_profile="centered_lcdm_om01"
    )
    common = dict(
        agn_data=data, pantheon_data=None, _sna_L=None, _sna_Lower=None, _sna_LogdetCov=None,
        cosmo_model="FlatLambdaCDM", z_pivot_agn=None, agn_pivot_context=ctx, only_agn=True,
        eiv_mode="latent-lf", prior_profile="centered_lcdm_om01",
    )
    theta = _theta(TRUTH, {"H0": 70.0, "Om0": 0.3}, labels)
    ll_none, blob = log_likelihood(theta, completeness_params=None, **common)
    ll_dummy, _ = log_likelihood(theta, completeness_params=(object(), np.linspace(16, 25, 10)), **common)
    assert np.isfinite(ll_none) and ll_none == ll_dummy
    assert blob.shape == (3, 2500)
    # The truth beats an attenuated slope and a high-Om0 cosmology.
    for change in ({"alpha_agn": 6.5}, {"alpha_agn": 8.5}):
        alt = dict(TRUTH, **change)
        assert log_likelihood(_theta(alt, {"H0": 70.0, "Om0": 0.3}, labels), completeness_params=None, **common)[0] < ll_none
    ll_high, _ = log_likelihood(_theta(TRUTH, {"H0": 70.0, "Om0": 0.95}, labels), completeness_params=None, **common)
    assert np.isfinite(ll_high) and np.isfinite(ll_none)
    assert ll_high < ll_none


def test_log_likelihood_eiv_rejects_unsupported_terms():
    data = _mock(n=100)
    _, labels, _ = get_model_params("FlatLambdaCDM", only_agn=True, eiv_mode="latent-lf")
    with pytest.raises(NotImplementedError):
        log_likelihood(
            _theta(TRUTH, {"H0": 70.0, "Om0": 0.3}, labels), agn_data=data, pantheon_data=None, _sna_L=None,
            _sna_Lower=None, _sna_LogdetCov=None, cosmo_model="FlatLambdaCDM", completeness_params=None,
            z_pivot_agn=None, agn_pivot_context=_pivot_context(), only_agn=True, eiv_mode="latent-lf",
            light_curve_uncertainty_mode="posterior-draws",
        )


def test_compact_table_bilinear_matches_per_object_rows():
    rng = np.random.default_rng(5)
    table = rng.normal(size=(7, 50))
    z = rng.uniform(0.0, 0.6, 30)
    u = rng.uniform(10.0, 12.4, (30, 4))
    data = {E.EIV_LNPSI_COL: table, E.EIV_Z0_COL: 0.0, E.EIV_DZ_COL: 0.1}
    j, f = E.eiv_lf_row_weights(data, z)
    rows = (1 - f)[:, None] * table[j] + f[:, None] * table[np.minimum(j + 1, 6)]
    np.testing.assert_allclose(
        E._interp_rows(table, 10.0, 0.05, u, rows=(j, f)), E._interp_rows(rows, 10.0, 0.05, u), atol=1e-12
    )


def test_lf_log_density_grid_recovers_exponential_slope():
    native = np.linspace(-33.0, -16.0, 341)
    zg = np.linspace(0.3, 3.3, 31)
    # log10 phi linear in M: d ln psi / du = -0.7 ln 10 for every z
    phi = -6.0 - 0.7 * (native[None, :] + 26.0) + 0.0 * zg[:, None]
    lf = SimpleNamespace(
        native_magnitude_grid=native, redshift_grid=zg, phi_log10=phi,
        reference_wavelength_angstrom=1450.0, native_to_monochromatic_ab_offset=0.0,
    )
    u = np.arange(15.0, 25.0, 0.05)
    tab = E.lf_log_density_grid(lf, np.array([1.0, 2.0]), u, mock_cosmology=FlatLambdaCDM(H0=70.0, Om0=0.3))
    np.testing.assert_allclose(np.diff(tab, axis=1) / 0.05, -0.7 * np.log(10.0), rtol=1e-6)


def test_fast_distance_terms_match_reference_functions():
    from astropy.cosmology import Flatw0waCDM
    from qvc.hubble.hubble_likelihood import sigma_lens_from_dc, sigma_mu_from_z_err

    rng = np.random.default_rng(6)
    z = rng.uniform(0.44, 3.16, 500)
    z_err = np.where(rng.random(500) < 0.2, 0.0, rng.uniform(1e-4, 5e-3, 500))
    for cosmo in (FlatLambdaCDM(H0=73.6, Om0=0.334), Flatw0waCDM(H0=70.0, Om0=0.3, w0=-0.8, wa=-0.5)):
        mu, sl, sz = E.eiv_distance_terms(z, z_err, cosmo)
        np.testing.assert_allclose(mu, cosmo.distmod(z).value, atol=2e-6)
        np.testing.assert_allclose(sl, sigma_lens_from_dc(z, cosmo), rtol=1e-5)
        np.testing.assert_allclose(sz, sigma_mu_from_z_err(z, z_err, cosmo, 0.0), atol=2e-5)


def _kw(data, cosmo=None):
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3) if cosmo is None else cosmo
    mu, sl, sz = E.eiv_distance_terms(data["z"], data["z_err"], cosmo)
    return dict(mu_cosmo=mu, sigma_lens=sl, sigma_mu_z=sz, pivots=PIVOTS)


def test_eiv_requires_selection_magnitude():
    data = _mock(n=50)
    data.pop(COMPLETENESS_MAG_COL)
    with pytest.raises(KeyError):
        E.eiv_lf_agn_loglike(TRUTH, data, **_kw(data))


def test_eiv_posterior_products_and_binned_errors(tmp_path):
    from qvc.hubble.hubble_eiv_plots import (
        binned_residual_table,
        eiv_posterior_hubble_products,
        write_eiv_hubble_products,
    )

    data = _mock(n=1500)
    rng = np.random.default_rng(9)
    labels = _standard_labels()
    hyper_labels = E.eiv_hyper_labels()
    n = 40
    std = np.array([[TRUTH["M0_agn"] + rng.normal(0, 0.05), TRUTH["alpha_agn"] + rng.normal(0, 0.1),
                     TRUTH["beta_agn"], 70.0, 0.3 + rng.normal(0, 0.02)] for _ in range(n)])
    hyp = np.array([[TRUTH[k] for k in hyper_labels] for _ in range(n)])
    prod = eiv_posterior_hubble_products(std, labels, hyp, hyper_labels, data, cosmo_model="FlatLambdaCDM", pivots=PIVOTS)
    assert prod["n_draws"] == n
    assert np.all(prod["mu_obj_err"] > 0) and np.all(np.isfinite(prod["mu_obj"]))
    np.testing.assert_allclose(prod["resid"], prod["mu_obj"] - prod["mu_model_median"])
    meta = {"object_id": data["object_id"], "apparent_mag_2500": data["apparent_mag_2500"]}
    csv, summary, tables = write_eiv_hubble_products(prod, meta, np.ones(1500, bool), str(tmp_path), n_params=10)
    assert (tmp_path / "hubble_diagram_eiv.png").exists() and (tmp_path / "eiv_hubble_binned_residuals.csv").exists()
    import pandas as pd
    written = pd.read_csv(csv)
    assert "M_pred_median" not in written
    assert {"mu_obj", "mu_obj_err", "resid", "L_from_variability", "M_relation", "M_relation_err_lc"} <= set(written)
    np.testing.assert_allclose(
        prod["M_relation"],
        prod["median_params"]["M0_agn"] + prod["median_params"]["alpha_agn"] * (data["log_sigma_uv"] - PIVOTS[0])
        + prod["median_params"]["beta_agn"] * (data["log_tau_uv_rf"] - PIVOTS[1]))
    assert np.all(prod["M_relation_err_lc"] > 0) and np.all(prod["sd_L_from_variability"] > 0)
    for name in ("l2500_eiv_inversion.pdf", "l2500_eiv_predictor.pdf", "m2500_binned_eiv_inversion.pdf",
                 "m2500_binned_eiv_predictor.pdf", "m2500_binned_eiv_inversion.csv", "l2500_eiv_predictor_binned.csv"):
        assert (tmp_path / name).exists(), name
    assert not (tmp_path / "l2500_eiv.pdf").exists()
    for key in ("l2500_inversion_binned_slope", "l2500_predictor_binned_slope", "m2500_inversion_median_panel_slope",
                "m2500_predictor_median_panel_slope"):
        assert key in summary
    t = binned_residual_table(prod["z"], prod["resid"], prod["mu_obj_err"], edges=(0.5, 1.0, 1.5, 2.0, 3.0))
    np.testing.assert_allclose(t["median_err_boot"], t["median_err"], rtol=0.35)
    np.testing.assert_allclose(t["wmean_err_boot"], t["wmean_err"] * np.sqrt(t["chi2_red_in_bin"]), rtol=0.35)
    # the residual-driver diagnostics take these products directly (as in _run_single_eiv_plots)
    from qvc.hubble.hubble_eiv_drivers import write_eiv_residual_driver_figures

    table = pd.DataFrame({"a_2500_total": rng.gamma(2.0, 0.15, 1500), "f_bc_3000": 10 ** rng.normal(-0.8, 0.3, 1500)})
    drivers = write_eiv_residual_driver_figures(prod, table, np.ones(1500, bool), str(tmp_path / "diagnostics"))
    assert (tmp_path / "diagnostics" / "relation_M_fixed_zL_vs_params.pdf").exists()
    assert set(drivers["panels"].param) == {"a_2500", "bc_3000"}


def test_joint_sn_plus_eiv_likelihood_is_the_sum_of_its_parts():
    from qvc.hubble.hubble_likelihood import log_likelihood_pantheon_cephdist

    rng = np.random.default_rng(11)
    data = _mock(n=600)
    nsn = 60
    zsn = rng.uniform(0.02, 1.5, nsn)
    cos_true = FlatLambdaCDM(H0=72.0, Om0=0.33)
    pantheon = {
        "zHD": zsn, "zHEL": zsn, "IS_CALIBRATOR": np.zeros(nsn, bool), "CEPH_DIST": np.zeros(nsn),
        "MU_SH0ES_ERR_DIAG": np.full(nsn, 0.15),
        "m_b_corr": cos_true.distmod(zsn).value - 19.25 + rng.normal(0, 0.15, nsn),
    }
    _, labels, _ = get_model_params(
        "FlatLambdaCDM", only_agn=False, eiv_mode="latent-lf", prior_profile="centered_lcdm_om01"
    )
    assert labels[0] == "M0_sn" and labels[-len(E.eiv_hyper_labels()):] == E.eiv_hyper_labels()
    params = dict(TRUTH, M0_sn=-19.25, H0=72.0, Om0=0.33)
    theta = np.array([params[k] for k in labels])
    ll, blob = log_likelihood(
        theta, agn_data=data, pantheon_data=pantheon, _sna_L=None, _sna_Lower=None, _sna_LogdetCov=None,
        cosmo_model="FlatLambdaCDM", completeness_params=None, z_pivot_agn=None, agn_pivot_context=_pivot_context(),
        only_agn=False, use_full_cov=False, eiv_mode="latent-lf", prior_profile="centered_lcdm_om01",
    )
    cosmo = FlatLambdaCDM(H0=72.0, Om0=0.33)
    ll_sn = log_likelihood_pantheon_cephdist(params, pantheon, None, None, None, cosmo, False)
    ll_agn, blob_agn = E.eiv_lf_agn_loglike(params, data, **_kw(data, cosmo))
    assert np.isfinite(ll) and np.isfinite(ll_sn) and np.isfinite(ll_agn)
    assert ll == pytest.approx(ll_sn + ll_agn, abs=1e-9)
    np.testing.assert_allclose(blob, blob_agn)
    # H0 is not absorbed by the AGN term: changing H0 at fixed M0_agn changes the AGN likelihood
    params2 = dict(params, H0=65.0)
    ll_agn2, _ = E.eiv_lf_agn_loglike(params2, data, **_kw(data, FlatLambdaCDM(H0=65.0, Om0=0.33)))
    assert abs(ll_agn2 - ll_agn) > 1.0


def _variability_sample(n=6000, seed=11):
    """L depending on z, x = (s, t) from the latent-lf model with per-object light-curve errors."""
    rng = np.random.default_rng(seed)
    p = TRUTH
    z = rng.uniform(0.5, 3.0, n)
    L = -24.0 - 1.2 * (z - 1.5) + rng.normal(0.0, 0.9, n)
    t = p[E.EIV_TAU0_PARAM] + p[E.EIV_TAU_LUM_PARAM] * (L - E.EIV_TAU_LUM_PIVOT) + rng.normal(0, np.exp(p[E.EIV_LOG_TAU_STD_PARAM]), n)
    s = (L - p["M0_agn"] - p["beta_agn"] * t) / p["alpha_agn"] + rng.normal(0, np.exp(p[E.EIV_LOG_ETA_PARAM]), n)
    es = rng.uniform(0.03, 0.2, n)
    et = rng.uniform(0.05, 0.4, n)
    cv = 0.6 * es * et
    g1, g2 = rng.normal(size=(2, n))
    s_obs = s + es * g1
    t_obs = t + cv / es * g1 + np.sqrt(et**2 - (cv / es) ** 2) * g2
    return dict(z=z, L=L, s_obs=s_obs, t_obs=t_obs, var_s=es**2, var_t=et**2, cov_st=cv)


def test_luminosity_from_variability_is_calibrated_and_the_inversion_is_diluted():
    from qvc.hubble.hubble_eiv_plots import binned_luminosity_line

    d = _variability_sample()
    n = d["z"].size
    pred = E.eiv_luminosity_from_variability(
        TRUTH, s_obs=d["s_obs"], t_obs=d["t_obs"], var_s=d["var_s"], var_t=d["var_t"], cov_st=d["cov_st"], z=d["z"],
        pop_z=d["z"], pop_L_mean=d["L"], pop_L_sd=np.full(n, 0.02), self_index=np.arange(n), z_kernel=0.1)
    _, fit = binned_luminosity_line(pred["mean"], d["L"])
    assert abs(fit["slope"] - 1.0) < max(0.05, 3 * fit["slope_err"])
    assert abs(fit["offset"]) < 0.05
    pull = (d["L"] - pred["mean"]) / pred["sd"]
    assert abs(pull.mean()) < 0.05 and abs(pull.std() - 1.0) < 0.05
    m_pred = TRUTH["M0_agn"] + TRUTH["alpha_agn"] * d["s_obs"] + TRUTH["beta_agn"] * d["t_obs"]
    _, fit_old = binned_luminosity_line(m_pred, d["L"])
    assert fit_old["slope"] < 0.8


def test_luminosity_from_variability_leaves_own_object_out_and_accepts_per_object_tau0():
    d = _variability_sample(n=300, seed=4)
    kw = dict(s_obs=d["s_obs"], t_obs=d["t_obs"], var_s=d["var_s"], var_t=d["var_t"], cov_st=d["cov_st"], z=d["z"],
              pop_z=d["z"], pop_L_sd=np.full(300, 0.05), z_kernel=0.2, chunk=64)
    a = E.eiv_luminosity_from_variability(TRUTH, pop_L_mean=d["L"], self_index=np.arange(300), **kw)
    shifted = d["L"].copy()
    shifted[7] += 3.0  # the object's own luminosity must not matter
    b = E.eiv_luminosity_from_variability(TRUTH, pop_L_mean=shifted, self_index=np.arange(300), **kw)
    assert a["mean"][7] == pytest.approx(b["mean"][7], abs=1e-9)
    c = E.eiv_luminosity_from_variability(TRUTH, pop_L_mean=shifted, **kw)
    assert abs(c["mean"][7] - a["mean"][7]) > 1e-4
    per_object = dict(TRUTH)
    per_object[E.EIV_TAU0_PARAM] = np.full(300, TRUTH[E.EIV_TAU0_PARAM])
    e = E.eiv_luminosity_from_variability(per_object, pop_L_mean=d["L"], self_index=np.arange(300), **kw)
    np.testing.assert_allclose(e["mean"], a["mean"], atol=1e-12)


def _figure_products(d, actual_err=0.05, seed=0):
    """Products of the figure writers for a sample drawn from the model (true L known)."""
    rng = np.random.default_rng(seed)
    n = d["z"].size
    actual = d["L"] + rng.normal(0.0, actual_err, n)
    pred = E.eiv_luminosity_from_variability(
        TRUTH, s_obs=d["s_obs"], t_obs=d["t_obs"], var_s=d["var_s"], var_t=d["var_t"], cov_st=d["cov_st"], z=d["z"],
        pop_z=d["z"], pop_L_mean=actual, pop_L_sd=np.full(n, actual_err), self_index=np.arange(n), z_kernel=0.1)
    a, b = TRUTH["alpha_agn"], TRUTH["beta_agn"]
    return dict(z=d["z"], L_hat_median=actual, sd_L_given_m=np.full(n, actual_err), L_from_variability=pred["mean"],
                sd_L_from_variability=pred["sd"], M_relation=TRUTH["M0_agn"] + a * d["s_obs"] + b * d["t_obs"],
                M_relation_err_lc=np.sqrt(a * a * d["var_s"] + b * b * d["var_t"] + 2 * a * b * d["cov_st"]),
                median_params=dict(TRUTH), pivots=PIVOTS)


def test_l2500_and_m2500_figures_run_on_a_small_table(tmp_path):
    from qvc.hubble.hubble_eiv_plots import (
        EIV_L2500_FILENAMES,
        EIV_M2500_FILENAMES,
        write_eiv_l2500_figures,
        write_eiv_m2500_binned_figures,
    )

    prod = _figure_products(_variability_sample(n=300, seed=2))
    mask = np.ones(300, bool)
    mask[0] = False
    prod["M_relation"][1] = np.nan  # left out of every figure
    fits = write_eiv_l2500_figures(prod, mask, str(tmp_path), title="test")
    panels = write_eiv_m2500_binned_figures(prod, mask, str(tmp_path), title="test")
    for kind in ("inversion", "predictor"):
        assert (tmp_path / EIV_L2500_FILENAMES[kind]).exists() and (tmp_path / f"l2500_eiv_{kind}_binned.csv").exists()
        assert (tmp_path / EIV_M2500_FILENAMES[kind]).exists() and (tmp_path / f"m2500_binned_eiv_{kind}.csv").exists()
        assert np.isfinite(fits[kind]["slope"])
        assert panels[kind]["n"].sum() == 298
        assert panels[kind]["z_lo"].iloc[0] == pytest.approx(0.5) and panels[kind]["z_hi"].iloc[-1] == pytest.approx(3.0)


def test_binned_slopes_are_one_in_both_orientations_on_a_mock(tmp_path):
    """INVERSION: means of the fitted relation in bins of the luminosity; PREDICTOR: means of the luminosity
    in bins of the posterior predictor.  Both lie on 1:1 under the model."""
    from qvc.hubble.hubble_eiv_plots import write_eiv_l2500_figures, write_eiv_m2500_binned_figures

    prod = _figure_products(_variability_sample(n=6000, seed=11))
    mask = np.ones(6000, bool)
    fits = write_eiv_l2500_figures(prod, mask, str(tmp_path), title="mock")
    panels = write_eiv_m2500_binned_figures(prod, mask, str(tmp_path), title="mock")
    for kind in ("inversion", "predictor"):
        assert abs(fits[kind]["slope"] - 1.0) < 0.05, (kind, fits[kind])
        assert abs(fits[kind]["offset"]) < 0.03, (kind, fits[kind])
        assert abs(panels[kind]["slope_y_on_x"].median() - 1.0) < 0.1, kind
    # the opposite regression (actual in bins of the relation) is diluted
    from qvc.hubble.hubble_eiv_plots import binned_luminosity_line

    _, diluted = binned_luminosity_line(prod["M_relation"], prod["L_hat_median"])
    assert diluted["slope"] < 0.8


def _gaussian_limit_inputs(n=200, seed=5, scale_errors=1.0):
    d = _variability_sample(n=n, seed=seed)
    p = dict(TRUTH)
    p[E.EIV_TAU_LUM_PARAM] = 0.0
    m = d["L"] + 40.0
    return p, d, m, dict(s_obs=d["s_obs"], t_obs=d["t_obs"], var_s=scale_errors * d["var_s"], var_t=scale_errors * d["var_t"],
                         cov_st=scale_errors * d["cov_st"])


def _point_nodes(m, mu_ref):
    # v -> 0: all nodes at m - mu_ref
    return np.tile((m - mu_ref)[:, None], (1, 3)), np.full((m.size, 3), -np.log(3.0))


def test_object_distance_gaussian_limit_is_the_optimal_linear_estimator():
    p, d, m, x = _gaussian_limit_inputs()
    mu_ref = np.full(m.size, 40.3)
    L_nodes, ln_w = _point_nodes(m, mu_ref)
    r = E.eiv_distance_from_variability(p, L_nodes=L_nodes, ln_w=ln_w, mu_ref=mu_ref, **x)
    a, b = p["alpha_agn"], p["beta_agn"]
    st2 = np.exp(2 * p[E.EIV_LOG_TAU_STD_PARAM])
    a_t = (b * st2 - a * x["cov_st"]) / (st2 + x["var_t"])
    tau0 = p[E.EIV_TAU0_PARAM]
    expected = m - (p["M0_agn"] + b * tau0 + a * x["s_obs"] + a_t * (x["t_obs"] - tau0))
    np.testing.assert_allclose(r["mu"], expected, atol=2e-3)
    assert np.all(r["edge_mass"] < 1e-6)
    # the estimate does not depend on the reference (grid center)
    r2 = E.eiv_distance_from_variability(p, L_nodes=_point_nodes(m, mu_ref + 0.37)[0], ln_w=ln_w, mu_ref=mu_ref + 0.37, **x)
    np.testing.assert_allclose(r2["mu"], r["mu"], atol=2e-3)


def test_object_distance_without_measurement_errors_is_the_direct_inversion():
    p, d, m, x = _gaussian_limit_inputs(scale_errors=1e-8)
    mu_ref = np.full(m.size, 40.0)
    L_nodes, ln_w = _point_nodes(m, mu_ref)
    r = E.eiv_distance_from_variability(p, L_nodes=L_nodes, ln_w=ln_w, mu_ref=mu_ref, **x)
    m_pred = p["M0_agn"] + p["alpha_agn"] * x["s_obs"] + p["beta_agn"] * x["t_obs"]
    np.testing.assert_allclose(r["mu"], m - m_pred, atol=2e-3)


def test_object_distance_is_unbiased_and_calibrated_on_the_latent_lf_mock():
    data = _mock(n=3000, seed=21)
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    mu_true = cosmo.distmod(data["z"]).value
    kw = _kw(data)
    params = dict(TRUTH)
    r = E.eiv_object_distance(params, data, **kw)
    res = r["mu"] - mu_true
    pull = res / r["sd"]
    assert abs(res.mean()) < 4 * res.std() / np.sqrt(res.size)
    assert abs(pull.mean()) < 0.06 and abs(pull.std() - 1.0) < 0.06
    m_pred = params["M0_agn"] + params["alpha_agn"] * (data["log_sigma_uv"] - PIVOTS[0]) + params["beta_agn"] * (data["log_tau_uv_rf"] - PIVOTS[1])
    old = data["apparent_mag_2500"] - m_pred - mu_true
    assert res.std() < old.std()


def test_luminosity_from_variability_returns_nan_instead_of_raising():
    d = _variability_sample(n=400, seed=8)
    n = 400
    s_obs = d["s_obs"].copy()
    s_obs[3] = np.nan  # non-finite regressor
    z = d["z"].copy()
    z[5] = 9.0  # far from every population member (kernel underflow)
    pop_L = d["L"].copy()
    pop_L[7] = np.nan  # non-finite population luminosity: dropped from the prior
    r = E.eiv_luminosity_from_variability(
        TRUTH, s_obs=s_obs, t_obs=d["t_obs"], var_s=d["var_s"], var_t=d["var_t"], cov_st=d["cov_st"], z=z,
        pop_z=d["z"], pop_L_mean=pop_L, pop_L_sd=np.full(n, 0.05), self_index=np.arange(n), z_kernel=0.1)
    assert np.isnan(r["mean"][3]) and np.isnan(r["sd"][3])
    assert np.isnan(r["mean"][5])
    others = np.setdiff1d(np.arange(n), [3, 5])
    assert np.all(np.isfinite(r["mean"][others])) and np.all(r["sd"][others] > 0)
    # dropping member 7 from the prior equals giving it no population entry at all
    keep = np.setdiff1d(np.arange(n), [7])
    idx = np.full(n, -1)
    idx[keep] = np.arange(keep.size)
    r2 = E.eiv_luminosity_from_variability(
        TRUTH, s_obs=s_obs, t_obs=d["t_obs"], var_s=d["var_s"], var_t=d["var_t"], cov_st=d["cov_st"], z=z,
        pop_z=d["z"][keep], pop_L_mean=d["L"][keep], pop_L_sd=np.full(keep.size, 0.05), self_index=idx, z_kernel=0.1)
    np.testing.assert_allclose(r2["mean"], r["mean"], atol=1e-12, equal_nan=True)


def test_object_distance_is_nan_without_information_or_inputs():
    p, d, m, x = _gaussian_limit_inputs(n=50)
    x = {k: v.copy() for k, v in x.items()}
    x["var_s"][0] *= 1e6  # almost no information in x: likelihood wider than the search window
    x["var_t"][0] *= 1e6
    x["cov_st"][0] *= 1e6
    x["t_obs"][1] = np.nan
    mu_ref = np.full(m.size, 40.0)
    L_nodes, ln_w = _point_nodes(m, mu_ref)
    r = E.eiv_distance_from_variability(p, L_nodes=L_nodes, ln_w=ln_w, mu_ref=mu_ref, **x)
    assert r["edge_mass"][0] > E.EIV_DISTANCE_EDGE_MASS_MAX and np.isnan(r["mu"][0]) and np.isnan(r["err"][0])
    assert np.isnan(r["mu"][1]) and np.isnan(r["edge_mass"][1])
    assert np.all(np.isfinite(r["mu"][2:])) and np.all(r["edge_mass"][2:] < 1e-6)


def test_products_and_summary_skip_objects_without_inputs(tmp_path):
    from qvc.hubble.hubble_eiv_plots import eiv_posterior_hubble_products, write_eiv_hubble_products

    data = _mock(n=600)
    data["log_sigma_uv"] = data["log_sigma_uv"].copy()
    data["log_sigma_uv"][4] = np.nan
    labels = _standard_labels()
    hyper_labels = E.eiv_hyper_labels()
    std = np.array([[TRUTH["M0_agn"], TRUTH["alpha_agn"], TRUTH["beta_agn"], 70.0, 0.3]] * 5)
    hyp = np.array([[TRUTH[k] for k in hyper_labels]] * 5)
    prod = eiv_posterior_hubble_products(std, labels, hyp, hyper_labels, data, cosmo_model="FlatLambdaCDM", pivots=PIVOTS)
    assert np.isnan(prod["mu_obj"][4]) and np.isnan(prod["L_from_variability"][4]) and prod["n_without_inputs"] == 1
    assert np.isfinite(prod["mu_obj"][5]) and np.isfinite(prod["L_from_variability"][5])
    meta = {"object_id": data["object_id"], "apparent_mag_2500": data["apparent_mag_2500"]}
    _, summary, _ = write_eiv_hubble_products(prod, meta, np.ones(600, bool), str(tmp_path), n_params=10)
    assert summary["n_fit_without_distance"] == 1
    for key in ("agn_wmean_offset_vs_model", "agn_wmean_offset_vs_sn_reference", "sd_resid", "chi2_red_resid"):
        assert np.isfinite(summary[key])
    assert np.all(np.isfinite(summary["step_vs_model"]))


def test_cosmo_corner_takes_the_latent_lf_columns(tmp_path):
    """The EIV run's corner plot gets its column names (no log_f) instead of inferring them from the shape."""
    from qvc.hubble.hubble_plotting import plot_cosmo_corner

    labels = _standard_labels()
    rng = np.random.default_rng(2)
    n = 400
    samples = np.column_stack([rng.normal(-22, 0.05, n), rng.normal(7.5, 0.1, n), rng.normal(-2.7, 0.1, n),
                               rng.normal(70, 0.5, n), rng.normal(0.3, 0.02, n)])
    plot_cosmo_corner(None, samples, "FlatLambdaCDM", None, None, show=False, plot_path=str(tmp_path),
                      include_alpha_beta=True, only_agn=True, model_labels=labels)
    assert any(tmp_path.iterdir())
