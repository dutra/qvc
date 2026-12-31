"""Card labels must come from rendered measurements, not catalog statistics."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from qvc.spectra.card_diagnostics import (
    component_legend,
    panel_chi2,
    plotted_chi2,
    spectrum_limits,
)

STYLE = Path(__file__).resolve().parents[1] / "src/style.mplstyle"


def test_masked_residuals_and_upper_limits_do_not_count():
    with plt.style.context(STYLE):
        fig, (rx, tx) = plt.subplots(2)
        rx.plot([0, 1, 2], np.ma.array([1.0, 2.0, 50.0], mask=[False, False, True]))
        rx.axhline(0)
        tx.errorbar([1, 2, 3], [np.nan, 3.0, 1.0], yerr=1.0, capsize=2)
        tx.axhline(0)
        assert panel_chi2(rx, tx) == ((2.5, 2), (5.0, 2))
        value, count = plotted_chi2([np.nan])
        assert count == 0 and np.isnan(value)
        plt.close(fig)


def test_spectrum_limits_and_legend_leave_predictions_unchanged():
    with plt.style.context(STYLE):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3], label="data")
        ax.plot([1, 2, 3], [2, 2, 2], label="total model")
        ax.plot([1, 2, 3], [0.2, 0.3, 0.4], label="jaxsedfit torus")
        (model,) = ax.plot([1, 2, 8], [100, 1, 2], "o", label="PSF model")
        spectrum_limits(ax)
        component_legend(fig, ax, 0.05, 0.6)
        assert ax.get_xlim()[1] < 4 and ax.get_ylim()[1] < 4
        np.testing.assert_array_equal(model.get_ydata(), [100, 1, 2])
        assert ax.lines[-1].get_marker() == "^"
        assert "Torus" in {t.get_text() for t in fig.legends[0].texts}
        plt.close(fig)


def test_lc_limits_are_independent_of_unobserved_bright_reference_level():
    from qvc.light_curve.plot_limits import mag_limits

    observed = np.linspace(17.0, 19.0, 100)
    predicted = np.linspace(16.9, 18.9, 200)
    low, high = mag_limits(observed, [predicted], 15.5, snr=np.full(100, 10.0))
    assert 16.7 < low < 16.9
    assert 19.0 < high < 19.2


def test_residual_zoom_preserves_chi_square_and_marks_both_edges():
    from qvc.spectra.card_diagnostics import residual_limits

    with plt.style.context(STYLE):
        fig, ax = plt.subplots()
        (line,) = ax.plot(np.arange(5), [0.2, -20.0, 0.1, 30.0, 0.0])
        original = plotted_chi2(line.get_ydata())
        residual_limits(ax, line)
        assert ax.get_ylim() == (-3.0, 3.0)
        assert sorted(c.get_offsets()[0, 0] for c in ax.collections) == [1, 3]
        assert plotted_chi2(line.get_ydata()) == original
        plt.close(fig)


def test_offscale_markers_are_unique_even_when_library_already_added_them():
    from qvc.spectra.card_diagnostics import residual_limits

    with plt.style.context(STYLE):
        fig, (ax, rx) = plt.subplots(2)
        wave = np.arange(501)
        data = np.ones(wave.size)
        data[[0, -1]] = [-100, 100]
        ax.plot(wave, data, label="data")
        ax.plot(wave, np.ones_like(data), label="total model")
        ax.plot([2], [50], "o", label="PSF model")
        (line,) = rx.plot(wave, data)
        for _ in range(2):
            spectrum_limits(ax)
            residual_limits(rx, line)
        np.testing.assert_allclose(ax.get_ylim(), [-0.1, 1.15])
        assert len(ax.collections) == len(rx.collections) == 2
        assert sum(l.get_label() == "Off-scale PSF" for l in ax.lines) == 1
        plt.close(fig)
