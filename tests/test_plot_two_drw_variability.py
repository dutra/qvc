"""Generated two-DRW band measurements for the paper diagnostic."""

import numpy as np
import pandas as pd
import pytest

from scripts import plot_two_drw_variability as diag


def bands():
    rows = []
    for j, z in enumerate([0.43, 0.6, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.01]):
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
    cells, stats = diag.analyze(bands(), draws=24)
    assert stats.n.eq(20).all() and len(stats) == 9
    np.testing.assert_allclose(stats.total, -0.5)
    np.testing.assert_allclose(stats.observed, -0.6)
    np.testing.assert_allclose(stats.eta, -0.4)
    fig = diag.plot(cells, stats)
    try:
        assert len(fig.axes) == 9
        for i, ax in enumerate(fig.axes):
            assert len(ax.texts) == 4
            assert [t.get_text() for t in ax.texts[-2:]] == [diag.label(i), "$N=20$"]
            gold = [line for line in ax.lines if line.get_color() == diag.amber]
            assert any(line.get_marker() == "D" for line in gold)
            assert all(line.get_linestyle() == "None" for line in gold)
        assert [t.get_text() for t in fig.legends[0].texts] == [
            "Observed variability",
            "Spectrally corrected variability",
            "Light-curve model",
        ]
        fig.canvas.draw()
    finally:
        diag.plt.close(fig)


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
    _write_wavelength_diagnostic(sample, tmp_path)
    out = tmp_path / "diagnostics"
    stats = pd.read_csv(out / "variability_vs_wavelength_slopes.csv")
    assert list(stats.bin) == list(range(1, 9))
    assert stats.n.eq(19).all()
    assert (out / "variability_vs_wavelength.pdf").is_file()
    assert (out / "variability_vs_wavelength.png").is_file()

    with pytest.raises(ValueError, match="Redshifts disagree"):
        _write_wavelength_diagnostic(sample.assign(z=1.23), tmp_path)
