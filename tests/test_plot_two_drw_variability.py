"""Generated two-DRW band measurements for the paper diagnostic."""

import numpy as np
import pandas as pd
import pytest

from scripts import plot_two_drw_variability as diag


def bands():
    rows = []
    for j, z in enumerate(np.r_[0.43, (diag.edges[:-1] + diag.edges[1:]) / 2, 3.3]):
        for p in range(20):
            for b, w in diag.rms.BANDS.items():
                ratio = w / (1 + z) / 2500
                c = 0.6 * ratio**0.1
                obs = (0.12 + 0.002 * p) * c * ratio ** (-0.6)
                rows.append(
                    {
                        "oid": 20 * j + p,
                        "plate": p,
                        "z": z,
                        "band": b,
                        "c": c,
                        "g": 0.0,
                        "obs": obs,
                        "eta": -0.4,
                        "U": 1.0,
                        "V": 0.0,
                        "W": 1.0,
                        "B": 1.0,
                        "Z": 1.0,
                        "fac": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_slopes_and_figure():
    grid, pooled = diag.analyze(bands(), draws=24)
    stats = grid.slopes
    assert pooled.slopes.n.item() == 180
    assert stats.extrapolated.iloc[-1]
    np.testing.assert_allclose(pooled.slopes.observed, -0.6)
    assert stats.n.eq(20).all() and len(stats) == 9
    np.testing.assert_allclose(stats.total, -0.5)
    np.testing.assert_allclose(stats.observed, -0.6)
    np.testing.assert_allclose(stats.eta, -0.4)
    fig = diag.plot(grid, diag.colors.filter_curves())
    try:
        assert len(fig.axes) == 9
        for i, ax in enumerate(fig.axes):
            assert len(ax.texts) == 4
            assert ax.texts[-2].get_text() == diag.label(i)
            assert ax.texts[-1].get_text().startswith("$N=20")
            (strip,) = ax.child_axes
            assert [t.get_text() for t in strip.texts] == list("ugri")
            medians = [line for line in ax.lines if line.get_marker() in ("D", "s", "o")]
            assert len(medians) == 3
            assert all(
                line.get_markerfacecolor() == "white" and line.get_alpha() == 1 for line in medians
            )
            assert all(
                line.get_zorder() > max(c.get_zorder() for c in ax.collections) for line in medians
            )
        assert [t.get_text() for t in fig.legends[0].texts] == [
            "Observed variability",
            "Spectrally corrected variability",
            "Light-curve model",
        ]
        fig.canvas.draw()
    finally:
        diag.plt.close(fig)


def test_exact_boundaries():
    boundaries = np.array([0.44, 3.16])
    np.testing.assert_array_equal(diag.redshift_bins(np.nextafter(boundaries, -np.inf)), [0, 7])
    np.testing.assert_array_equal(diag.redshift_bins(np.nextafter(boundaries, np.inf)), [1, 8])
    np.testing.assert_array_equal(diag.redshift_bins(diag.edges), [1, 2, 3, 4, 5, 6, 7, 7])
    np.testing.assert_allclose(np.diff(diag.edges), (3.16 - 0.44) / 7)


def test_color_pairing_and_model_covariance():
    t = bands()
    t["stable"] = t.oid != 1
    t.loc[(t.oid == 2) & (t.band == "r"), "obs"] = np.nan
    t["sig"] = 0.2
    t["g"] = 0.13
    t["V"] = 0.4
    q = diag.prepare(t)
    assert 1 not in q.oid.values and 2 in q.oid.values
    c = 0.6 * (q.rf / 2500) ** (0.1 + q.eta)
    expected = np.sqrt(c**2 + 2 * c * 0.13 * 0.4 + 0.13**2)
    np.testing.assert_allclose(q.predicted_rms, 0.2 * expected)
    pairs = diag.colors.color_pairs(q)
    assert len(pairs) == 178 * 3 and 2 not in pairs.oid.values
    np.testing.assert_allclose(
        pairs.data, (pairs.band.map(diag.rms.BANDS) / diag.rms.BANDS["r"]) ** (-0.5)
    )
    np.testing.assert_allclose(pairs.residual, 100 * (pairs.data / pairs.predicted - 1))
    np.testing.assert_allclose(diag.colors.within_slopes(q).total, -0.5)
    no_scale = diag.colors.color_pairs(diag.prepare(t.drop(columns="sig")))
    np.testing.assert_allclose(pairs.predicted, no_scale.predicted)


def test_shared_band_mask_and_invalid_inputs():
    t = bands()
    t.loc[(t.oid == 0) & (t.band != "g"), "obs"] = np.nan
    assert 0 not in diag.prepare(t).oid.values
    with pytest.raises(ValueError, match="Duplicate"):
        diag.prepare(pd.concat([t, t]))
    with pytest.raises(ValueError, match="covariance"):
        diag.prepare(t.assign(V=2.0))


def test_hubble_wavelength_diagnostic_uses_fitted_ids(tmp_path, monkeypatch):
    from qvc.hubble.paper_diagnostics import _write_wavelength_diagnostic

    table = bands()
    table.to_csv(tmp_path / "two_drw_bands.csv", index=False)
    monkeypatch.delenv("QVC_TWO_DRW_BAND_TABLE", raising=False)
    sample = table.loc[(table.z > 0.44) & (table.oid % 20 != 0), ["oid", "z"]]
    sample = sample.drop_duplicates().rename(columns={"oid": "object_id"})
    out = tmp_path / "diagnostics"
    _write_wavelength_diagnostic(sample, tmp_path, out)
    stats = pd.read_csv(out / "variability_vs_wavelength_slopes.csv")
    assert list(stats.bin) == list(range(1, 9))
    assert stats.n.eq(19).all()
    for suffix in ("", "_all", "_slopes", "_rms", "_color", "_color_redshift", "_color_wavelength"):
        for ext in ("pdf", "png"):
            assert (out / f"variability_vs_wavelength{suffix}.{ext}").stat().st_size > 0
    for suffix in ("all_individual", "individual", "per_quasar", "color_points"):
        rows = pd.read_csv(out / f"variability_vs_wavelength_{suffix}.csv")
        assert set(rows.oid) == set(sample.object_id)

    with pytest.raises(ValueError, match="Redshifts disagree"):
        _write_wavelength_diagnostic(sample.assign(z=1.23), tmp_path, out)
