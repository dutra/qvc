"""The faster light-curve paths give the same numbers as the paths they replace.

- shared-latent likelihood: block-structured scan vs tinygp's quasiseparable GP (value and gradient)
- Laplace Hessian: column-wise exact Hessian vs jax.hessian, and it refuses non-finite curvature
- PSD: kernel-only jitted psd vs the GP-based psd
- loader: row-filtered reads vs a full read, and the narrow DR16Q cache vs the full file
"""

import numpy as np
import pandas as pd
import pytest
import jax
import jax.numpy as jnp
from astropy.table import Table

from qvc.light_curve import multiband_generate_lc as gen
from qvc.light_curve.fit_light_curves import laplace_hessian
from qvc.light_curve.multiband_dho_core import ContiBLRRelativeFlux_SHO_Model
from qvc.light_curve.multiband_model_shared_latent_blr import make_multiband_shared_latent_blr_model

jax.config.update("jax_enable_x64", True)

N_BAND, N_SURVEY = 4, 3


def _synthetic_model(seed, disk_order):
    rng = np.random.default_rng(seed)
    n_epoch = 60
    # survey epochs: some with all bands at the same time (exact ties), some single-band
    times, bands, surveys = [], [], []
    for epoch, t0 in enumerate(np.sort(rng.uniform(0.0, 4000.0, n_epoch))):
        survey = epoch % N_SURVEY
        if survey == 0:
            for b in range(N_BAND):
                times.append(round(t0, 2)); bands.append(b); surveys.append(survey)
        else:
            times.append(t0); bands.append(int(rng.integers(N_BAND))); surveys.append(survey)
    order = rng.permutation(len(times))  # unsorted input, as in the fitter
    t = np.asarray(times)[order]
    b = np.asarray(bands, dtype=np.int32)[order]
    s = np.asarray(surveys, dtype=np.int32)[order]
    y = 0.1 * rng.normal(size=t.size)
    yerr = rng.uniform(0.01, 0.03, size=t.size)
    seeing = rng.normal(size=t.size)
    model = make_multiband_shared_latent_blr_model(
        (jnp.asarray(t), jnp.asarray(b)), jnp.asarray(y), jnp.asarray(yerr), n_band=N_BAND,
        survey_idx=s, seeing_covariate=seeing, zero_mean=False, has_jitter=True,
        disk_order=disk_order, blr_order=3,
    )
    return model


def _params(seed, echoes=True):
    rng = np.random.default_rng(100 + seed)
    u = lambda lo, hi, n=None: jnp.asarray(rng.uniform(lo, hi, n))  # noqa: E731
    p = dict(
        tau_fast_driver=u(1.0, 30.0), tau_slow_driver=u(50.0, 800.0),
        lag_disk=u(0.5, 8.0, N_BAND), lag_blr=u(10.0, 200.0, N_BAND),
        amp_cont_relflux=u(0.05, 0.3, N_BAND), amp_blr_relflux=u(0.0, 0.05, N_BAND),
        mean=u(-0.05, 0.05, N_BAND), linear_trend_band=u(-0.02, 0.02, N_BAND),
        log_jitter=u(-5.0, -3.0, (N_BAND, N_SURVEY)),
        seeing_scatter_slope=u(-0.1, 0.1, (N_BAND, N_SURVEY)),
        seeing_mean_slope=u(-0.01, 0.01, (N_BAND, N_SURVEY)),
        survey_delta_mag=u(-0.02, 0.02, (N_BAND, N_SURVEY)),
    )
    if echoes:
        p.update(lag_feii=u(20.0, 300.0, 1), amp_feii_relflux=u(0.0, 0.05, N_BAND),
                 lag_bc_shared=u(5.0, 100.0, 1), amp_bc_shared_relflux=u(0.0, 0.05, N_BAND))
    return p


def _dense_path_log_prob(model, params):
    """The replaced path: tinygp's quasiseparable GaussianProcess.log_probability."""
    gp, inds = model._build_gp(params)
    return gp.log_probability(y=model._observed_y_sorted(params, inds))


@pytest.mark.parametrize("disk_order", [3, 2])
@pytest.mark.parametrize("echoes", [True, False])
def test_block_scan_likelihood_matches_quasiseparable_gp(disk_order, echoes):
    model = _synthetic_model(0, disk_order)
    new = jax.jit(jax.value_and_grad(lambda p: model.log_prob(p)))
    old = jax.jit(jax.value_and_grad(lambda p: _dense_path_log_prob(model, p)))
    for point in range(5):
        params = _params(point, echoes)
        v_new, g_new = new(params)
        v_old, g_old = old(params)
        assert np.isfinite(float(v_old))
        np.testing.assert_allclose(float(v_new), float(v_old), rtol=1e-10, atol=0.0)
        flat_new = jnp.concatenate([jnp.ravel(g_new[k]) for k in sorted(g_old)])
        flat_old = jnp.concatenate([jnp.ravel(g_old[k]) for k in sorted(g_old)])
        rel = float(jnp.linalg.norm(flat_new - flat_old) / jnp.linalg.norm(flat_old))
        assert rel < 1e-9, rel


def test_compact_transitions_match_transition_matrix():
    model = _synthetic_model(1, 2)
    kernel = model._build_kernel(_params(1))
    dt = jnp.asarray([0.0, 1e-3, 0.7, 3.0, 45.0, 900.0])
    dense = jax.vmap(lambda d: kernel.transition_matrix((0.0, 0), (d, 0)))(dt)
    dg, C, blocks = kernel.compact_transitions(dt)
    rebuilt = np.zeros_like(np.asarray(dense))
    rebuilt[:, 0, 0], rebuilt[:, 1, 1] = dg[:, 0], dg[:, 1]
    rebuilt[:, 2:, :2] = C
    offset = 2
    for T in blocks:
        R, k = T.shape[1], T.shape[2]
        for r in range(R):
            rebuilt[:, offset:offset + k, offset:offset + k] = T[:, r]
            offset += k
    np.testing.assert_allclose(rebuilt, dense, rtol=1e-13, atol=1e-15)


def test_column_wise_hessian_matches_full_hessian():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(7, 7))

    def potential(u):
        return 0.5 * u @ (A @ A.T) @ u + jnp.sum(jnp.sin(u) * u**3) + jnp.log1p(jnp.sum(u**2))

    u = jnp.asarray(rng.normal(size=7))
    np.testing.assert_allclose(laplace_hessian(potential, u), jax.hessian(potential)(u), rtol=1e-12, atol=1e-12)


def test_column_wise_hessian_refuses_non_finite():
    def potential(u):
        return jnp.sum(jnp.abs(u) ** 1.5)  # finite gradient at 0, infinite curvature

    with pytest.raises(FloatingPointError, match="non-finite"):
        laplace_hessian(potential, jnp.zeros(3))


def test_kernel_psd_matches_gp_psd():
    model = _synthetic_model(2, 3)
    params = _params(2)
    omega = jnp.logspace(-4, 1, 50)
    for b in range(N_BAND):
        old = ContiBLRRelativeFlux_SHO_Model.psd(model, params, omega, b=b)
        np.testing.assert_allclose(model.psd(params, omega, b=b), old, rtol=1e-13, atol=0.0)


# ---------------------------------------------------------------- loader
def _write_synthetic_s82(root):
    rng = np.random.default_rng(5)
    s82 = root / "data" / "S82"
    s82.mkdir(parents=True)
    ids = ["1000001", "1000002", "1000003", "1000004"]
    ps1 = [7001, 7002, np.nan, 7004]
    cat = pd.DataFrame({"idx": np.arange(4), "objectId": ids, "ps1objID": ps1})
    for b in "griz":
        cat[f"sdss_{b}_qg"] = rng.normal(20, 0.5, 4)
        cat[f"ps1_{b}_qg"] = cat[f"sdss_{b}_qg"] + rng.normal(0, 0.02, 4)
    cat.to_parquet(s82 / "Catalog.parquet")
    rows = []
    for oid in ids:
        for _ in range(30):
            rows.append((oid, float(rng.uniform(51000, 54500)), int(rng.integers(5)), rng.normal(20, 0.3), 0.02))
    sdss = pd.DataFrame(rows, columns=["objectId", "mjd", "filterID", "psMag", "psMagErr_p3"])
    sdss.to_parquet(s82 / "dr16s82_sdssLCRaw.parquet", row_group_size=17)
    sdss.assign(psf_fwhm_arcsec=rng.uniform(1, 2, len(sdss)))[["objectId", "mjd", "filterID", "psf_fwhm_arcsec"]] \
        .to_parquet(s82 / "dr16s82_sdssSeeing.parquet", row_group_size=11)
    rows = []
    for pid in [7001, 7002, 7004, 9999]:
        for _ in range(12):
            rows.append((np.int64(pid), np.int64(rng.integers(1, 1 << 40)), int(rng.integers(1, 5)),
                         float(rng.uniform(55000, 57000)), rng.normal(20, 0.3), 0.03))
    ps1f = pd.DataFrame(rows, columns=["ps1objID", "detectID", "filterID", "obsTime", "psfMag", "psfMagErr_p3"])
    ps1f.to_parquet(s82 / "dr16s82_ps1LCRaw.parquet", row_group_size=7)
    ps1f.assign(psf_fwhm_arcsec=rng.uniform(1, 2, len(ps1f)))[["detectID", "psf_fwhm_arcsec"]] \
        .to_parquet(s82 / "dr16s82_ps1Seeing.parquet", row_group_size=9)
    rows = []
    for pid in [7001, 7002, 7004, 9999]:
        for _ in range(40):
            rows.append((np.int64(pid), float(rng.uniform(58200, 60000)), rng.normal(20, 0.3), 0.04,
                         int(rng.integers(400, 500)), int(rng.integers(0, 64)), int(rng.integers(1, 3))))
    ztf = pd.DataFrame(rows, columns=["ps1objID", "mjd", "mag", "magerr_p3", "fieldid", "rcidin", "filterID"])
    ztf.to_parquet(s82 / "dr16s82_ZuberLCRaw.parquet", row_group_size=13)
    ztf.assign(psf_fwhm_arcsec=rng.uniform(1, 3, len(ztf)))[["ps1objID", "mjd", "fieldid", "rcidin", "filterID", "psf_fwhm_arcsec"]] \
        .to_parquet(s82 / "dr16s82_ztfSeeing.parquet", row_group_size=19)
    return ids


def _same(a, b):
    assert type(a) is type(b) or (isinstance(a, np.ndarray) and isinstance(b, np.ndarray))
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b or (a != a and b != b)


def test_row_filtered_loader_matches_full_read(tmp_path, monkeypatch):
    ids = _write_synthetic_s82(tmp_path)
    monkeypatch.setattr(gen, "resolve_qvc_data_path", lambda p: str(tmp_path / p))
    full = {o["object_id"]: o for o in gen.concat_light_curves(filter_object_ids=None)}
    for wanted in (["1000002"], ["1000003"], ["1000004", "1000001"]):
        filtered = gen.concat_light_curves(filter_object_ids=wanted)
        assert [o["object_id"] for o in filtered] == [o for o in full if o in wanted]
        for obj in filtered:
            _same(obj, full[obj["object_id"]])


def test_narrow_dr16q_cache_matches_full_file(tmp_path):
    rng = np.random.default_rng(9)
    n = 25
    cols = {name: rng.normal(size=n) for name in gen.DR16Q_REQUIRED_COLUMNS}
    cols["SDSS_NAME"] = np.asarray([f"J{i:06d}" for i in range(n)])
    cols["PLATE"] = rng.integers(1, 9999, n)
    cols["UNUSED_WIDE"] = rng.normal(size=(n, 8))
    path = tmp_path / "dr16q.fits"
    Table(cols).write(path)
    from_full = gen.read_dr16q_columns(path)
    gen.build_dr16q_narrow_cache(path)
    from_cache = gen.read_dr16q_columns(path)
    assert from_cache.colnames == list(gen.DR16Q_REQUIRED_COLUMNS) == from_full.colnames
    for name in gen.DR16Q_REQUIRED_COLUMNS:
        np.testing.assert_array_equal(np.asarray(from_cache[name]), np.asarray(from_full[name]))
        assert np.asarray(from_cache[name]).dtype == np.asarray(from_full[name]).dtype
