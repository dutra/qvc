"""Synthetic checks for the continuum RMS diagnostic."""

import numpy as np
import pandas as pd
import pytest

from scripts import plot_continuum_rms_vs_wavelength as rms


def synthetic():
    """Give each object a different amplitude and an independent LC exponent."""
    rng = np.random.default_rng(42)
    rows = []
    for i, amp in enumerate(rng.lognormal(size=60)):
        z = 1.0
        for band, wavelength in rms.BANDS.items():
            x = wavelength / ((1 + z) * rms.PIVOT)
            dilution = 0.67 * x ** (-0.25)
            rows.append((i, i // 3, z, band, amp * x ** (-0.4) * dilution, dilution, -0.31))
    return pd.DataFrame(rows, columns=rms.FIELDS)


def test_independent_slopes_and_pivot():
    data = synthetic()
    cells, summary = rms.analyze(data, draws=20)
    h = summary.iloc[0]
    assert h.n == h.bracket == data.oid.nunique()
    assert h.plates == data.plate.nunique()
    assert h.eta == pytest.approx(-0.4)
    assert h.lc == pytest.approx(-0.31)
    assert h.observed == pytest.approx(-0.65)
    assert h.delta == pytest.approx(0.25)
    assert h.delta_se < 1e-12
    for column in ["lo", "y", "hi"]:
        np.testing.assert_allclose(cells[column], (cells.rf / rms.PIVOT) ** -0.4)
        np.testing.assert_allclose(cells["obs_" + column], (cells.rf / rms.PIVOT) ** -0.65)
    assert rms.light_curve_ratio(1.0, h.lc) == pytest.approx(1.0)
    step = 1.0e-5
    rates = rms.light_curve_ratio(np.exp([-step, step]), h.lc)
    assert np.diff(np.log(rates))[0] / (2 * step) == pytest.approx(h.lc)


def test_no_lc_feedback_or_individual_bracketing_required():
    table = synthetic()
    table = table[(table.oid % 2 == 0) | (table.band != "i")].copy()
    table = table[(table.oid % 2 == 0) | (table.band != "r")].copy()
    cells, first = rms.analyze(table, draws=30)
    other, second = rms.analyze(table.assign(eta=1.2), draws=30)
    assert first.bracket.iloc[0] == first.n.iloc[0] // 2
    assert second.lc.iloc[0] != first.lc.iloc[0]
    pd.testing.assert_frame_equal(cells, other)
    np.testing.assert_allclose(cells.y, (cells.rf / rms.PIVOT) ** -0.4)


def test_bootstrap_median_equals_explicit_plate_repetition():
    rng = np.random.default_rng(721)
    groups = np.repeat(np.arange(10), np.arange(1, 11))
    w = rng.multinomial(10, np.full(10, 0.1), size=25)[:, groups]
    vals = rng.lognormal(size=w.shape)
    expected = [np.median(np.repeat(v, counts)) for v, counts in zip(vals, w, strict=True)]
    np.testing.assert_allclose(rms.repeated_median(vals, w), expected)


def test_tables_join_and_plot(tmp_path):
    table = synthetic()
    q = table.drop_duplicates("oid")[["oid", "plate", "z", "eta"]].copy()
    for band in rms.BANDS:
        q[band] = True
    q.loc[0, "g"] = False
    q.to_csv(tmp_path / "zeta623_obj.csv", index=False)
    bands = table.drop(columns="eta").sample(frac=1, random_state=24)
    path = tmp_path / "power606_source.csv"
    bands.to_csv(path, index=False)
    restored = rms.load_tables(tmp_path)
    assert len(restored) == len(table) - 1
    assert not ((restored.oid == 0) & (restored.band == "g")).any()
    fig = rms.plot(*rms.analyze(restored, draws=12))
    try:
        fig.canvas.draw()
        ax = fig.axes[2]
        assert ax.axison and all(spine.get_visible() for spine in ax.spines.values())
        assert not any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())
        for axis in [ax.xaxis, ax.yaxis]:
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                assert tick.tick1line.get_visible() and tick.tick2line.get_visible()
                assert tick.get_tickdir() == "in"
    finally:
        rms.plt.close(fig)
    bands.assign(plate=bands.plate + 1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="mismatched"):
        rms.load_tables(tmp_path)


def test_invalid_inputs():
    q = synthetic()
    with pytest.raises(ValueError, match="Duplicate"):
        rms.prepare(pd.concat([q, q.iloc[:1]]))
    with pytest.raises(ValueError, match="positive"):
        rms.prepare(q.assign(k_current=0))
    with pytest.raises(ValueError, match="straddle"):
        rms.analyze(q.assign(z=0.1), draws=10)
