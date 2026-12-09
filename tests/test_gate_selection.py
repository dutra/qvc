"""Pass probability of the binned gate for a DRW and the selection-table builder (format of QVC_EIV_SELECTION_TABLE)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from qvc.hubble.hubble_eiv_lf import load_selection_table
from qvc.light_curve import gate_selection as GS
from qvc.light_curve.variability_metrics import compute_binned_chi_squared, gap_aligned_bins


def _epochs(rng, n_seasons=5, per=6):
    t = np.concatenate([51000.0 + 365.25 * k + np.sort(rng.uniform(0, 120, per)) for k in range(n_seasons)])
    e = rng.uniform(0.015, 0.05, t.size)
    return t, e


def test_logsf_equal_weights_is_chi2():
    for k in (1, 3, 7):
        lam = np.ones(k)
        for x in (0.5, 3.0, 20.0, 200.0):
            want = chi2.logsf(x, k)
            got = GS.logsf_quadform(lam[None], np.array([x]))[0]
            assert abs(got - want) < 0.06 + 6e-4 * abs(want), (k, x, got, want)  # saddlepoint: worst at k = 1


def test_logsf_matches_imhof():
    rng = np.random.default_rng(0)
    for _ in range(5):
        lam = np.append(rng.uniform(0.2, 5.0, 6), 0.0)
        for q in (0.5, 1.0, 2.0, 4.0):
            x = q * lam.sum()
            want = GS.sf_exact_imhof(lam, x)
            got = np.exp(GS.logsf_quadform(lam[None], np.array([x]))[0])
            assert abs(got - want) < 0.02 * want + 1e-4, (lam, x, got, want)


def test_pass_probability_matches_monte_carlo():
    rng = np.random.default_rng(1)
    t, e = _epochs(rng)
    sigma, tau = 0.08, 150.0
    bs = GS.bin_structure(t, e)
    lam = GS.eigs_grid(bs, [sigma], [tau])[0, 0]
    dof = bs["nb"] - 1
    n = 6000
    x = GS.simulate_drw(t, sigma, tau, n, rng) + e[None, :] * rng.standard_normal((n, t.size))
    edges = gap_aligned_bins(t)
    G = np.array([compute_binned_chi_squared(t, 20.0 + xi, e, edges).chi_sq_red for xi in x])
    for c in (5.0, 20.0):
        p_mc = np.mean(G >= c)
        p = np.exp(GS.logsf_quadform(lam[None], np.array([c * dof]))[0])
        assert abs(p - p_mc) < 4 * np.sqrt(p_mc * (1 - p_mc) / n) + 2e-3, (c, p, p_mc)


def test_grid_rules_and_two_sided():
    rng = np.random.default_rng(2)
    t, e = _epochs(rng)
    s, tg = np.linspace(-1.5, 1.0, 11), np.linspace(-1.0, 2.0, 9)
    kw = dict(z=1.2, ds=0.1, dt=-0.05, s_grid=s, t_grid=tg)
    one, dof = GS.gate_log_pass_grid(t, e, cuts=(20.0, 50.0), **kw)
    two, dof2 = GS.gate_log_pass_grid(t, e, two_sided=(20.0, 50.0), **kw)
    assert one.shape == (2, 11, 9) and two.shape == (1, 11, 9) and dof == dof2 == 4
    assert np.all(one[1] <= one[0] + 1e-12)  # P(G >= 50) <= P(G >= 20)
    assert np.all(np.diff(one[0], axis=0) >= -1e-9)  # more variable -> more likely to pass
    d = np.exp(one[0]) - np.exp(one[1])
    ok = d > 1e-6
    np.testing.assert_allclose(two[0][ok], np.log(d[ok]), atol=1e-9)
    assert np.all(two[0] >= np.log(GS.TWO_SIDED_FLOOR_P) - 1e-12)
    # band mapping: sigma_g = 0.2 * 10**(s + ds), tau_obs = 200 * 10**(t + dt) * (1 + z)
    bs = GS.bin_structure(t, e)
    lam = GS.eigs_grid(bs, [0.2 * 10 ** (s[3] + 0.1)], [200.0 * 10 ** (tg[5] - 0.05) * 2.2])[0, 0]
    assert abs(GS.logsf_quadform(lam[None], np.array([20.0 * dof]))[0] - one[0, 3, 5]) < 1e-7
    with pytest.raises(ValueError):
        GS.gate_log_pass_grid(t, e, two_sided=(50.0, 20.0), **kw)


def test_undefined_objects_get_minus_inf():
    lp, dof = GS.gate_log_pass_grid(np.array([0.0, 5.0]), np.array([0.02, 0.02]), z=1.0, ds=0.0, dt=0.0,
                                    s_grid=np.linspace(-1, 1, 3), t_grid=np.linspace(-1, 1, 4))
    assert dof == 0 and lp.shape == (2, 3, 4) and np.all(np.isneginf(lp))


def test_cli_writes_the_eiv_table_format(tmp_path):
    rng = np.random.default_rng(3)
    rows, meta = [], []
    for k, oid in enumerate(("101", "102", "103")):
        t, e = _epochs(rng, per=5)
        m = 20.0 + 0.1 * rng.standard_normal(t.size)
        rows.append(pd.DataFrame(dict(object_id=oid, band="g", survey="sdss", time=t, mag=m, magerr=e)))
        rows.append(pd.DataFrame(dict(object_id=oid, band="g", survey="ztf", time=t + 5000, mag=m, magerr=e)))
        meta.append(dict(object_id=oid, z=0.5 + k, log_sigma_uv=-0.9, log_tau_uv_rf=2.2,
                         log_sigma_total_rms_band_g=-0.8, log_tau_band_g_RF=2.25))
    meta.append(dict(object_id="104", z=1.0, log_sigma_uv=-0.9, log_tau_uv_rf=2.2, log_sigma_total_rms_band_g=-0.8,
                     log_tau_band_g_RF=2.25))  # no epochs at all
    pd.concat(rows).to_csv(tmp_path / "ep.csv", index=False)
    pd.DataFrame(meta).to_csv(tmp_path / "meta.csv", index=False)
    out = str(tmp_path / "sel_{rule}.npz")
    paths = GS.main(["--epochs", str(tmp_path / "ep.csv"), "--meta", str(tmp_path / "meta.csv"), "--out", out])
    assert [p.split("/")[-1] for p in paths] == ["sel_ge20.npz", "sel_ge50.npz"]
    f = np.load(paths[0])
    assert f["log_p_pass"].shape == (4, GS.S_GRID_DEFAULT.size, GS.T_GRID_DEFAULT.size)
    assert f["log_p_pass"].dtype == np.float32 and np.all(np.isneginf(f["log_p_pass"][3]))
    assert list(f["dof"]) == [4, 4, 4, 0] and float(f["cut"]) == 20.0
    sel = load_selection_table(paths[0], ["103", "101"])
    assert sel["log_p"].shape == (2, 101, 101) and sel["ns"] == 101 and abs(sel["ds"] - 0.06) < 1e-12
    # SDSS only: the ztf rows do not enter
    two = GS.main(["--epochs", str(tmp_path / "ep.csv"), "--meta", str(tmp_path / "meta.csv"), "--out", out,
                   "--two-sided", "20", "50"])
    assert two[0].endswith("sel_20to50.npz") and list(np.load(two[0])["cut"]) == [20.0, 50.0]
    all_surveys = GS.main(["--epochs", str(tmp_path / "ep.csv"), "--meta", str(tmp_path / "meta.csv"),
                           "--out", str(tmp_path / "all_{rule}.npz"), "--surveys", "--cuts", "20"])
    assert list(np.load(all_surveys[0])["dof"])[:3] != [4, 4, 4]
