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
from qvc.light_curve import fit_light_curves as fit_lc
from qvc.light_curve.fit_light_curves import finite_difference_hessian, laplace_hessian, laplace_hessian_method
from qvc.light_curve.multiband_dho_core import ContiBLRRelativeFlux_SHO_Model
from qvc.light_curve.multiband_model_shared_latent_blr import make_multiband_shared_latent_blr_model

jax.config.update("jax_enable_x64", True)

N_BAND, N_SURVEY = 4, 3


def _synthetic_model(seed, disk_order, *, n_band=N_BAND, blr_order=3, has_jitter=True, empty_band=None, repeats=False):
    rng = np.random.default_rng(seed)
    n_epoch = 60
    # survey epochs: some with all bands at the same time (exact ties), some single-band
    times, bands, surveys = [], [], []
    for epoch, t0 in enumerate(np.sort(rng.uniform(0.0, 4000.0, n_epoch))):
        survey = epoch % N_SURVEY
        if survey == 0:
            for b in range(n_band):
                times.append(round(t0, 2)); bands.append(b); surveys.append(survey)
                if repeats and b == 0:  # same band, same time, twice
                    times.append(round(t0, 2)); bands.append(b); surveys.append(survey)
        else:
            times.append(t0); bands.append(int(rng.integers(n_band))); surveys.append(survey)
    if empty_band is not None:
        keep = [b != empty_band for b in bands]
        times = [x for x, k in zip(times, keep) if k]
        surveys = [x for x, k in zip(surveys, keep) if k]
        bands = [x for x, k in zip(bands, keep) if k]
    order = rng.permutation(len(times))  # unsorted input, as in the fitter
    t = np.asarray(times)[order]
    b = np.asarray(bands, dtype=np.int32)[order]
    s = np.asarray(surveys, dtype=np.int32)[order]
    y = 0.1 * rng.normal(size=t.size)
    yerr = rng.uniform(0.01, 0.03, size=t.size)
    seeing = rng.normal(size=t.size)
    model = make_multiband_shared_latent_blr_model(
        (jnp.asarray(t), jnp.asarray(b)), jnp.asarray(y), jnp.asarray(yerr), n_band=n_band,
        survey_idx=s, seeing_covariate=seeing, zero_mean=False, has_jitter=has_jitter,
        disk_order=disk_order, blr_order=blr_order,
    )
    return model


def _params(seed, echoes=True, *, n_band=N_BAND, negative_echo=False):
    N_BAND = n_band  # noqa: N806  (shadows the module default for this call)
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
        p.update(lag_feii=u(20.0, 300.0, 1), amp_feii_relflux=u(0.0, 0.05, N_BAND))
        if echoes != "feii":
            p.update(lag_bc_shared=u(5.0, 100.0, 1), amp_bc_shared_relflux=u(0.0, 0.05, N_BAND))
        if negative_echo:
            p["amp_feii_relflux"] = p["amp_feii_relflux"].at[0].set(-0.02)  # clipped to zero in both paths
    return p


def _dense_path_log_prob(model, params):
    """The replaced path: tinygp's quasiseparable GaussianProcess.log_probability."""
    gp, inds = model._build_gp(params)
    return gp.log_probability(y=model._observed_y_sorted(params, inds))


def _check_matches(model, make_params, n_points=5):
    new = jax.jit(jax.value_and_grad(lambda p: model.log_prob(p)))
    old = jax.jit(jax.value_and_grad(lambda p: _dense_path_log_prob(model, p)))
    for point in range(n_points):
        params = make_params(point)
        v_new, g_new = new(params)
        v_old, g_old = old(params)
        assert np.isfinite(float(v_old))
        np.testing.assert_allclose(float(v_new), float(v_old), rtol=1e-10, atol=0.0)
        flat_new = jnp.concatenate([jnp.ravel(g_new[k]) for k in sorted(g_old)])
        flat_old = jnp.concatenate([jnp.ravel(g_old[k]) for k in sorted(g_old)])
        rel = float(jnp.linalg.norm(flat_new - flat_old) / jnp.linalg.norm(flat_old))
        assert rel < 1e-9, rel


@pytest.mark.parametrize("disk_order", [3, 2])
@pytest.mark.parametrize("echoes", [True, False])
def test_block_scan_likelihood_matches_quasiseparable_gp(disk_order, echoes):
    _check_matches(_synthetic_model(0, disk_order), lambda i: _params(i, echoes))


@pytest.mark.parametrize(
    "shape",
    [
        dict(disk_order=1), dict(disk_order=4), dict(blr_order=2), dict(blr_order=4),
        dict(n_band=1), dict(echoes="feii"), dict(negative_echo=True), dict(empty_band=2),
        dict(has_jitter=False), dict(repeats=True),
    ],
)
def test_block_scan_likelihood_matches_for_other_model_shapes(shape):
    shape = dict(shape)
    echoes = shape.pop("echoes", True)
    negative = shape.pop("negative_echo", False)
    disk_order = shape.pop("disk_order", 3)
    n_band = shape.get("n_band", N_BAND)
    model = _synthetic_model(4, disk_order, **shape)
    _check_matches(model, lambda i: _params(i, echoes, n_band=n_band, negative_echo=negative), n_points=3)


def test_block_scan_likelihood_under_vmap_matches_loop():
    # the empirical PSF-fraction mode evaluates log_prob under vmap over fraction draws
    model = _synthetic_model(5, 3)
    params = _params(5)
    scales = jnp.asarray([0.8, 1.0, 1.15])
    scaled = lambda a: {**params, "amp_cont_relflux": params["amp_cont_relflux"] * a}  # noqa: E731
    batched = jax.jit(jax.vmap(lambda a: model.log_prob(scaled(a))))(scales)
    looped = [float(_dense_path_log_prob(model, scaled(a))) for a in scales]
    np.testing.assert_allclose(np.asarray(batched), looped, rtol=1e-10, atol=0.0)


def test_exact_hessian_of_block_scan_matches_finite_differences_of_old_path():
    from jax.flatten_util import ravel_pytree

    model = _synthetic_model(6, 3)
    params = _params(6)
    logp = {k: jnp.log(v) for k, v in params.items() if k.startswith(("tau_", "lag_", "amp_cont"))}
    rest = {k: v for k, v in params.items() if k not in logp}
    flat, unravel = ravel_pytree(logp)

    def make(fn):
        return lambda u: -fn({**rest, **{k: jnp.exp(v) for k, v in unravel(u).items()}})

    exact = np.asarray(laplace_hessian(make(model.log_prob), flat))
    reference = np.asarray(finite_difference_hessian(make(lambda p: _dense_path_log_prob(model, p)), flat))
    assert np.max(np.abs(exact - reference)) <= 1e-5 * np.max(np.abs(reference))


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


# ---------------------------------------------------------------- Laplace per model variant
def _laplace_model(log_prob, names_center):
    def model():
        params = {}
        for name, (center, size, fixed) in names_center.items():
            if fixed:
                params[name] = jnp.asarray(center)
            else:
                params[name] = fit_lc.numpyro.sample(
                    name, fit_lc.dist.LogNormal(jnp.log(jnp.full(size, center)), 0.3).to_event(1)
                )
        fit_lc.numpyro.factor("loglike", log_prob(params))
    return model


def _run_variant_laplace(model, centers, variant):
    init = {k: jnp.full(size, c) for k, (c, size, fixed) in centers.items() if not fixed}
    _, _, diag, _ = fit_lc._run_laplace_inference(
        _laplace_model(model.log_prob, centers), jax.random.PRNGKey(0), init_values=init,
        num_samples=8, num_steps=20, learning_rate=1e-3, extra_floors=(),
        hessian=laplace_hessian_method(variant),
    )
    return diag


@pytest.mark.parametrize("fast_solver", [False, True])
def test_laplace_runs_for_erlang_flux_linearized_variant(fast_solver):
    from test_fast_quasisep import _data
    from qvc.light_curve.multiband_model_dho_blr_erlang import make_multiband_dho_blr_flux_linearized_erlang_model

    B = 4
    X, y, yerr = _data(30, np.random.default_rng(0), True)
    model = make_multiband_dho_blr_flux_linearized_erlang_model(
        X, y, yerr, n_band=B, has_jitter=True, use_fast_solver=fast_solver)
    centers = {"tau_fast_band": (15.0, B, False), "tau_slow_band": (150.0, B, False), "lag_blr": (80.0, B, False),
               "amp_cont": (0.1, B, False), "amp_blr": (0.03, B, False), "mean_offset": (np.zeros(B), B, True),
               "mean_slope": (np.zeros(B), B, True), "log_jitter": (np.full(B, -5.0), B, True)}
    assert laplace_hessian_method("mag_flux_linearized_erlang") == "finite_difference"
    diag = _run_variant_laplace(model, centers, "mag_flux_linearized_erlang")
    assert diag["laplace_hessian_finite_difference"] == 1
    assert np.isfinite(diag["laplace_neg_log_joint"]) and np.isfinite(diag["laplace_min_eigenvalue"])


def test_laplace_runs_for_drw_flux_linearized_variant():
    from qvc.light_curve.multiband_model_dho_blr_erlang_drw import make_multiband_dho_blr_flux_linearized_erlang_drw_model

    times = jnp.asarray(np.sort(np.random.default_rng(1).uniform(0, 2000, 40)))
    band = jnp.zeros(40, dtype=jnp.int32)
    y = 0.05 * jnp.sin(times / 90.0)
    model = make_multiband_dho_blr_flux_linearized_erlang_drw_model(
        (times, band), y, jnp.full(40, 0.02), n_band=1, survey_idx=jnp.zeros(40, dtype=jnp.int32), erlang_order=2)
    centers = {"tau_drw_band": (100.0, 1, False), "tau_perturb_band": (2.0, 1, False), "lag_blr": (80.0, 1, False),
               "amp_cont_relflux": (0.1, 1, False), "amp_blr_relflux": (0.02, 1, False),
               "quality_factor": (3.0, (), True), "log_jitter": (np.full((1, 3), -6.0), 1, True),
               "survey_delta_mag": (np.zeros((1, 3)), 1, True), "mean": (np.zeros(1), 1, True),
               "linear_trend": (0.0, (), True), "linear_trend_band_offset": (np.zeros(1), 1, True)}
    diag = _run_variant_laplace(model, centers, "mag_flux_linearized_erlang_drw")
    assert diag["laplace_hessian_finite_difference"] == 1
    assert np.isfinite(diag["laplace_neg_log_joint"]) and np.isfinite(diag["laplace_min_eigenvalue"])


def test_laplace_uses_exact_hessian_for_shared_latent_model():
    model = _synthetic_model(7, 3, has_jitter=False)
    base = _params(7, echoes=False)
    fixed = {k: (v, np.shape(v)[0] if np.ndim(v) else (), True) for k, v in base.items()
             if k not in ("lag_disk", "amp_cont_relflux")}
    centers = {"lag_disk": (3.0, N_BAND, False), "amp_cont_relflux": (0.15, N_BAND, False), **fixed}
    assert laplace_hessian_method("shared_latent_blr") == "exact"
    diag = _run_variant_laplace(model, centers, "shared_latent_blr")
    assert diag["laplace_hessian_finite_difference"] == 0
    assert np.isfinite(diag["laplace_min_eigenvalue"])


# ---------------------------------------------------------------- more loader cases
def test_loader_accepts_numpy_and_generator_ids_and_edge_cases(tmp_path, monkeypatch):
    ids = _write_synthetic_s82(tmp_path)
    monkeypatch.setattr(gen, "resolve_qvc_data_path", lambda p: str(tmp_path / p))
    full = {o["object_id"]: o for o in gen.concat_light_curves(filter_object_ids=None)}

    def check(wanted, expected):
        got = gen.concat_light_curves(filter_object_ids=wanted)
        assert [o["object_id"] for o in got] == expected
        for obj in got:
            _same(obj, full[obj["object_id"]])

    check(np.asarray(["1000002", "1000004"]), [o for o in full if o in ("1000002", "1000004")])
    check((i for i in ["1000001"]), ["1000001"])                    # generator
    check(["1000003"], ["1000003"])                                  # no PS1 match
    check(["1000002", "1000002"], ["1000002"])                       # duplicate id
    check(["9999999"], [])                                           # nonexistent id
    check(["1000001", 1000002], ["1000001"])                         # mixed: full read, int ids never match


def test_psf_fraction_rows_for_requested_ids_match_full_pass(monkeypatch):
    from types import SimpleNamespace
    from qvc.light_curve import psf_constant_flux_correction as psf

    prefix = psf.psf_fraction_prefix(psf.DEFAULT_PSF_FRACTION)
    frame = pd.DataFrame({"object_id": ["11", "12", "13", "12"],
                          **{f"{prefix}{b}": np.arange(4) * 0.1 + i for i, b in enumerate("ugriz")}})
    catalog = SimpleNamespace(frame=frame, valid_count=np.array([2, 3, 1, 2]),
                              fraction_draws=np.arange(40.0).reshape(4, 10), bands=list("ugriz"))
    monkeypatch.setattr(psf, "resolve_qvc_data_path", lambda p: p)
    monkeypatch.setattr(psf, "read_spectra_catalog_hdf5", lambda path, include_fraction_draws: catalog)
    for draws in (False, True):
        full = psf.load_spectra_psf_fractions(["x.h5"], include_fraction_draws=draws)
        part = psf.load_spectra_psf_fractions(["x.h5"], include_fraction_draws=draws, object_ids={"12", "99"})
        assert set(part) == {"12"}
        _same(part["12"], full["12"])   # the later duplicate row wins in both


def test_stale_narrow_dr16q_cache_is_ignored(tmp_path):
    import os
    n = 10
    cols = {name: np.arange(n, dtype=float) for name in gen.DR16Q_REQUIRED_COLUMNS}
    cols["SDSS_NAME"] = np.asarray([f"J{i:06d}" for i in range(n)])
    path = tmp_path / "dr16q.fits"
    Table(cols).write(path)
    gen.build_dr16q_narrow_cache(path)
    cols["RA"] = cols["RA"] + 100.0                  # the source changes after the cache was built
    Table(cols).write(path, overwrite=True)
    st = os.stat(path)
    os.utime(path, (st.st_atime, st.st_mtime + 5))
    np.testing.assert_array_equal(np.asarray(gen.read_dr16q_columns(path)["RA"]), cols["RA"])
