"""Checks with generated inputs for the spectral variability plots."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

from scripts import plot_continuum_rms_luminosity as c


@pytest.mark.parametrize("tau", [215.0, 68.0 * 5.4 * 1.04, 68.0 * 5.4 / 9])
def test_finite_window_against_dense_state_covariance(tau):
    rng = np.random.default_rng(27)
    times = np.sort(rng.uniform(0, 310, 10))
    r = 0.04
    color = 1.23
    scales = (tau / 5.4) * np.array([1 / (1 + r), r / (1 + r), 9.0])
    weights = np.array([0.45 / (1 - r), -0.45 * r / (1 - r), 0.55])
    # State transition of the three exponential terms and a filtered echo.
    # Work with their signed autocovariance expansion throughout.
    decay = np.diag(np.r_[-1 / scales, -1 / 68.0])
    decay[-1, :3] = 1 / 68.0
    stationary = np.diag(np.r_[weights, 0.0])
    stationary[-1, :3] = stationary[:3, -1] = weights * scales / (scales + 68)
    stationary[-1, -1] = stationary[-1, :3].sum()
    project = np.array([
        [color**-0.4125, color**-0.4125, color**0.3375, 0.0],
        [0.0, 0.0, 0.0, 1 / np.sqrt(stationary[-1, -1])],
    ])
    covariance = np.zeros((2, 2))
    i, j = np.triu_indices(len(times), 1)
    for dt in times[j] - times[i]:
        step = expm(decay * dt) @ stationary
        moment = stationary - (step + step.T) / 2
        covariance += project @ moment @ project.T / len(i)
    u, v, w = c.cadence_terms(times, tau, r, color)
    np.testing.assert_allclose([[u, v], [v, w]], covariance, atol=1e-12)


def synthetic(flattening=0.0, echo=0.0):
    rng = np.random.default_rng(532)
    rows = []
    for i in range(54):
        z = 1.005 + 0.04 * (i // 27)
        group = i % 3
        amplitude = rng.lognormal(mean=-2)
        eta = -0.55 + group * flattening / 2
        for band, pivot in c.rms.BANDS.items():
            x = pivot / (2500 * (1 + z))
            u, v, w = c.cadence_terms([0.0, 3.0, 12.0, 23.0, 140.0], 150, 0.07, x)
            cont = 0.65 / x**0.23
            zp = 1.08 * x**0.07
            ref = 1.2
            variance = (cont * x**eta)**2 * u + 2 * cont * x**eta * echo * v + echo**2 * w
            seen = amplitude * zp * ref * np.sqrt(variance)
            mag = 18 + group + 0.0001 * i
            rows.append([i, i // 3, band, z, mag, 0.11, seen * x**0.15, seen,
                         cont, echo, zp, ref, u, v, w])
    return pd.DataFrame(rows, columns=c.FIELDS)


def test_echo_and_pivot_recovery_do_not_use_fitted_eta():
    data = synthetic(echo=0.18)
    q, pooled = c.correct(data)
    assert pooled == pytest.approx(-0.55, abs=1e-10)
    np.testing.assert_allclose(c.slopes(q)["mix"], -0.55, atol=1e-11)
    other, changed = c.correct(data.assign(eta=-1.36, obs=data.obs * data.z))
    assert changed == pytest.approx(pooled)
    np.testing.assert_allclose(other.mix, q.mix)


def test_identical_filter_sets_balance_and_recover_sign():
    data = synthetic(flattening=0.2)
    drop = (data.oid % 9 < 3) & (data.band == "u")
    q, pooled = c.correct(data[~drop].sample(frac=1, random_state=1))
    assert pooled == pytest.approx(-0.45)
    groups = c.thirds(c.slopes(q))
    counts = groups.groupby(["cell", "label"]).size().unstack()
    assert len(counts) == 4 and (counts.nunique(axis=1) == 1).all()
    assert (groups.groupby("cell").filters.nunique() == 1).all()
    assert (groups.groupby("cell").z.agg(np.ptp) < 0.02).all()
    summary = c.compare(groups, draws=50)
    diff = summary[summary.group == "faint-bright"]
    np.testing.assert_allclose(diff[diff.series == "mix"].value, 0.2, atol=1e-12)
    np.testing.assert_allclose(diff[diff.series == "lc"].value, 0.0, atol=1e-12)


def test_paired_plate_error_cancels_common_shifts():
    data = synthetic()
    data["eta"] = (data.plate % 4 - 2) * 0.1
    p = c.thirds(c.slopes(c.correct(data)[0]))
    table = c.compare(p, draws=150)
    lc = table[table.series == "lc"]
    assert (lc[lc.group == "bright"].se > 0).all()
    np.testing.assert_allclose(lc[lc.group == "faint-bright"].se, 0.0, atol=1e-12)


def test_iterative_archive_mask_and_input_checks():
    amplitudes = np.ones((16, 4))
    amplitudes[:2, 1:] = np.nan
    waves = np.broadcast_to(np.log([0.5, 1, 2, 3]), amplitudes.shape)
    assert not c.archive_mask(amplitudes, np.ones(16, dtype=bool), waves).any()
    with pytest.raises(ValueError, match="epochs"):
        c.cadence_terms([3.0, 3.0], 225.0, 0.05, 1.0)
    with pytest.raises(ValueError, match="covariance"):
        c.correct(synthetic().assign(V=5.0))
    data = synthetic()
    data.loc[0, "m2500"] += 1
    with pytest.raises(ValueError, match="single intrinsic"):
        c.correct(data)
    with pytest.raises(ValueError, match="Duplicate"):
        c.correct(pd.concat([data, data.iloc[:1]]))


def test_cli_and_figure_style(tmp_path):
    data = synthetic(echo=0.14)
    path = tmp_path / "input.csv"
    data.to_csv(path, index=False)
    c.main(["--input", str(path), "--output", str(tmp_path / "r"),
            "--draws", "50", "--wave-draws", "25"])
    for name in ["luminosity", "mix", "stationary"]:
        assert (tmp_path / f"r_{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (tmp_path / f"r_{name}.png").is_file()
    f = c.plot_luminosity(pd.read_csv(tmp_path / "r_luminosity.csv"), 0.02)
    try:
        f.canvas.draw()
        for ax in f.axes:
            if ax.axison:
                assert all(spine.get_visible() for spine in ax.spines.values())
                assert not any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())
                for axis in (ax.xaxis, ax.yaxis):
                    for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                        assert tick.tick1line.get_visible() and tick.tick2line.get_visible()
                        assert tick.get_tickdir() == "in"
    finally:
        c.plt.close(f)
