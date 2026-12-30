"""Matched continuum diagnostics on generated light-curve designs."""

import numpy as np
import pandas as pd
import pytest

from scripts import plot_continuum_timescales as plots
from scripts.plot_continuum_rms_luminosity import cadence_terms


def inputs():
    rows = []
    for group, z in enumerate([0.43, 1.15]):
        for i in range(36):
            for band, wavelength in plots.rms.BANDS.items():
                rf = wavelength / (1 + z)
                ratio = rf / 2500.0
                u, v, w = cadence_terms([0.0, 120.0, 321.0, 570.0], 155.0, 0.022, ratio)
                c, g = 0.65 * ratio ** (-0.1), 0.1 * ratio**0.3
                y = c * ratio ** (-0.61)
                amount = (0.15 + 0.002 * i) * 0.95 * 1.2 * np.sqrt(u * y * y + 2 * v * y * g + w * g * g)
                rows.append(
                    (group * 36 + i, i // 2, z, band, rf, -0.38, u, v, w, c, g, 1.2, 0.95, amount)
                )
    t = pd.DataFrame(
        rows,
        columns=["oid", "plate", "z", "band", "rf", "eta", "U", "V", "W", "c", "g", "fac", "Z", "obs"],
    )
    return t[plots.KEYS + plots.DESIGN + plots.MODELS].assign(eta=-0.54), t


def test_two_poles_with_no_independent_slow_process():
    tau, ratio = 167.0, 0.18
    t1, t2 = tau / (1 + ratio), ratio * tau / (1 + ratio)
    expected = 1 - (t1 * np.exp(-41.0 / t1) - t2 * np.exp(-41.0 / t2)) / (t1 - t2)
    for wave in (0.65, 1.6):
        u, v, w = cadence_terms([10.0, 51.0], tau, ratio, wave, lag=t1, one_driver=True)
        assert u == pytest.approx(expected)
        assert w > 0 and v * v <= u * w


def test_known_slope_and_matched_intercepts():
    a, b = inputs()
    q = plots.prepare(a.sample(frac=1.0, random_state=6), b)
    d = plots.redshifts(q, draws=16)
    np.testing.assert_allclose(q.echo_eta2, -0.61)
    np.testing.assert_allclose(d.rms1, -0.61)
    np.testing.assert_allclose(d.fit1, -0.54)
    np.testing.assert_allclose(d.fit2, -0.38)
    np.testing.assert_allclose(d.gap2, -0.23)
    np.testing.assert_allclose(d["shift"], -0.16)
    assert d.shift_se.max() < 1.0e-10
    _, fixed = plots.wavelengths(q, draws=19)
    _, full = plots.wavelengths(q, draws=19, stationary=True)
    np.testing.assert_allclose(fixed.gap, full.gap, atol=1.0e-10)
    np.testing.assert_allclose(fixed.measured, -0.61)
    assert np.allclose(fixed.measured.iloc[:2], full.measured.iloc[:2])
    assert not np.allclose(fixed.measured.iloc[2:], full.measured.iloc[2:])


def test_exclude_the_target_plate_from_line_color():
    a, b = inputs()
    before = plots.prepare(a, b)
    after = plots.prepare(a.assign(eta=-0.23), b.assign(eta=-1.1))
    np.testing.assert_array_equal(before.rms2, after.rms2)
    np.testing.assert_array_equal(before.rms1, after.rms1)
    choose = (b.plate == 0) & (b.band == "u")
    b.loc[choose, "obs"] *= 1.06
    other = plots.prepare(a, b)
    same = before.plate % 5 == 0
    np.testing.assert_allclose(before.echo_eta2[same], other.echo_eta2[same], rtol=1.0e-12)
    assert not np.allclose(before.echo_eta2[~same], other.echo_eta2[~same])


def test_invalid_comparisons():
    a, b = inputs()
    for bad in [
        a.iloc[1:],
        a.assign(V=10.0),
        a.assign(plate=1),
        a.assign(rf=-1),
        a.assign(B=2.0),
        a.assign(obs=b.obs * 2),
    ]:
        with pytest.raises(ValueError):
            plots.prepare(bad, b)
    with pytest.raises(ValueError, match="strict"):
        plots.prepare(a.assign(z=0.44), b.assign(z=0.44))
    with pytest.raises(ValueError, match="Duplicate"):
        plots.prepare(pd.concat([a, a]), b)


def test_figure_style_and_outputs(tmp_path):
    a, b = inputs()
    q = plots.prepare(a, b)
    cells, stats = plots.wavelengths(q, draws=12)
    f = plots.plot_wavelength(cells, stats)
    g = plots.plot_redshift(plots.redshifts(q, draws=12))
    assert len(f.axes) == 4 and len(g.axes) == 3
    for fig in (f, g):
        fig.canvas.draw()
        for ax in fig.axes:
            assert all(s.get_visible() for s in ax.spines.values())
            assert not any(t.get_visible() for t in ax.get_xgridlines() + ax.get_ygridlines())
            for axis in (ax.xaxis, ax.yaxis):
                for t in axis.get_major_ticks() + axis.get_minor_ticks():
                    assert (
                        t.get_tickdir() == "in"
                        and t.tick1line.get_visible()
                        and t.tick2line.get_visible()
                    )
        plots.plt.close(fig)
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    plots.main(
        [
            "--one",
            str(tmp_path / "a.csv"),
            "--two",
            str(tmp_path / "b.csv"),
            "--output",
            str(tmp_path / "figure"),
            "--draws",
            "8",
        ]
    )
    for key in ("eta", "mix", "full"):
        for kind in ("png", "pdf"):
            assert (tmp_path / f"figure_{key}.{kind}").stat().st_size > 0


def test_illumination_row_uses_postfilter_variance_and_same_data():
    a, b = inputs()
    disk = b.assign(frac=0.55, B=(b.rf / 2500.0) ** 0.09, eta=-0.42)
    rows = plots.prepare(a, b, disk.sample(frac=1.0, random_state=105))
    np.testing.assert_allclose(rows.rms2, rows.rms3)
    np.testing.assert_allclose(rows.mix3, disk.B)
    fixed, f = plots.wavelengths(rows, draws=36)
    _, raw = plots.wavelengths(rows, draws=36, stationary=True)
    np.testing.assert_allclose(f.gap, raw.gap, atol=1.0e-10)
    np.testing.assert_allclose(raw[raw.model == 3].measured, -0.52)
    np.testing.assert_allclose(f[f.model == 3].fitted, -0.42)
    z = plots.redshifts(rows, draws=48)
    np.testing.assert_allclose(z.physical_shift, 0.04)
    wfig = plots.plot_wavelength(fixed, f, paper=True)
    efig = plots.plot_redshift(z)
    assert (len(wfig.axes), len(efig.axes)) == (6, 4)
    for fig in (wfig, efig):
        fig.canvas.draw()
        plots.plt.close(fig)
    for bad in [
        disk.iloc[:-1],
        disk.assign(frac=0.4),
        disk.assign(g=0.0),
        disk.assign(B=-1.0),
        disk.drop(columns="B"),
    ]:
        with pytest.raises(ValueError):
            plots.prepare(a, b, bad)


def test_two_statistics_use_the_same_moving_reference():
    rng = np.random.default_rng(9)
    line = rng.uniform(0.8, 1.3, size=(301, 6))
    values = np.stack(
        [
            line + rng.normal(0.03, 0.01, size=line.shape),
            line + rng.normal(-0.011, 0.023, size=line.shape),
        ],
        axis=2,
    )
    values[2, 3, 0] = np.nan
    result = plots.line_scores(values, line)
    assert (result["rms_resamples"], result["lc_resamples"]) == (299, 300)
    for k, key in enumerate(("rms", "lc")):
        diff = values[:, :, k] - line
        reps = diff[1:][np.isfinite(diff[1:]).all(axis=1)]
        expected = diff[0] @ np.linalg.solve(np.cov(reps.T), diff[0])
        assert result[key + "_dof"] == 6
        assert result[key + "_reduced"] == pytest.approx(expected / 6)
    values[0, :, 1] = line[0, :]
    repeat = plots.line_scores(values, line)
    assert repeat["lc_reduced"] == 0.0
    assert repeat["rms_reduced"] == pytest.approx(result["rms_reduced"])
    empty = plots.line_scores(values[:3], line[:3])
    assert np.isnan(empty["rms_reduced"]) and empty["rms_dof"] == 0


def test_reference_at_plotted_wavelengths_and_one_slope_per_object():
    _, b = inputs()
    b = b[b.z < 0.44].copy()
    b = b[~((b.band == "i") & (b.oid % 3 == 0))]
    b["eta"] = -0.75 + 0.01 * b.oid
    b["pred"] = (b.rf / 2500.0) ** b.eta
    cells, stats, pairs, line = plots.rms.analyze_bin(
        b, 46, 27, comparison="pred", return_reference=True
    )
    assert pairs.shape == (47, len(cells), 2)
    assert line.shape == pairs.shape[:2]
    np.testing.assert_allclose(pairs[0], pd.DataFrame(cells)[["obs_y", "y"]])
    np.testing.assert_allclose(line[0], (pd.DataFrame(cells).rf / 2500.0) ** stats["lc"])
    plate_ids, pl = np.unique(b.plate, return_inverse=True)
    _, ix = np.unique(b.oid, return_index=True)
    weights = np.random.default_rng(27).multinomial(
        len(plate_ids), np.full(len(plate_ids), 1 / len(plate_ids))
    )
    eta = np.median(np.repeat(b.eta.values[ix], weights[pl[ix]]))
    x = np.log(b.rf.to_numpy() / 2500.0)
    expected = [
        np.exp(eta * np.median(np.repeat(x[g], weights[pl[g]]))) for g in plots.rms.cell_indices(x)
    ]
    np.testing.assert_allclose(line[1], expected)


def test_degenerate_reference_cannot_report_spurious_zero_chi():
    values = np.ones((101, 4, 2))
    values[0, :, 0] = 1.2
    score = plots.line_scores(values, np.ones((101, 4)))
    assert np.isnan(score["rms_reduced"]) and score["rms_dof"] == 0
