import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.markers import MarkerStyle

from qvc.light_curve import multiband_fit_plotting as plotting
from qvc.light_curve.multiband_fit_plotting import (
    _light_curve_prediction_times,
    _predict_regular_band_grid,
)


def test_light_curve_grid_resolves_short_features_on_long_baselines():
    observations = np.array([60000., 52000., 54000.1, 54000.2, 54000.1])
    grid = _light_curve_prediction_times(observations)
    assert np.all(np.diff(grid) > 0)
    assert np.isin(observations, grid).all()
    assert np.isin(np.linspace(51600., 60400., 600), grid).all()


class _RecordingPredictionModel:
    def __init__(self):
        self.calls = []

    def pred(self, params, X_test):
        times, bands = (np.asarray(value) for value in X_test)
        self.calls.append((params, times, bands))
        return times + 10.0 * bands, np.ones_like(times)


def test_predict_regular_band_grid_uses_one_band_per_call():
    model = _RecordingPredictionModel()
    times = np.array([100.0, 102.0, 105.0])
    bands = np.array([0, 2, 4])

    mean, std = _predict_regular_band_grid(
        model,
        {"parameter": 1.0},
        times,
        bands,
        time0=100.0,
    )

    assert len(model.calls) == bands.size
    for call, band in zip(model.calls, bands):
        _, query_times, query_bands = call
        assert np.array_equal(query_times, times - 100.0)
        assert np.array_equal(query_bands, np.full(times.size, band))
    assert mean.shape == (times.size, bands.size)
    assert std.shape == mean.shape
    assert np.array_equal(mean[:, 0], times - 100.0)
    assert np.array_equal(mean[:, 1], times - 100.0 + 20.0)
    assert np.array_equal(mean[:, 2], times - 100.0 + 40.0)


def test_predict_regular_band_grid_splits_large_queries_without_changing_output():
    model = _RecordingPredictionModel()
    times = np.array([100.0, 102.0, 105.0])
    bands = np.array([0, 2, 4])

    mean, std = _predict_regular_band_grid(
        model,
        {"parameter": 1.0},
        times,
        bands,
        time0=100.0,
        max_query_points=2,
    )

    assert len(model.calls) == 6
    assert all(call[1].size <= 2 for call in model.calls)
    assert mean.shape == (times.size, bands.size)
    assert std.shape == mean.shape
    assert np.array_equal(mean[:, 0], times - 100.0)
    assert np.array_equal(mean[:, 1], times - 100.0 + 20.0)
    assert np.array_equal(mean[:, 2], times - 100.0 + 40.0)


def _combined_light_curve(tmp_path, monkeypatch, y, yerr):
    class FlatModel:
        def pred(self, params, X):
            return np.zeros(len(X[0])), np.full(len(X[0]), 0.03)

    # Keep the actual rendered axes for inspection after the plotter closes them.
    axes = []
    savefig = plotting.plt.savefig

    def capture(*args, **kwargs):
        savefig(*args, **kwargs)
        axes.append(plotting.plt.gcf().axes[0])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plotting, "prefix", "synthetic")
    monkeypatch.setattr(plotting.plt, "savefig", capture)
    times = np.arange(y.size, dtype=float)
    bands = np.arange(y.size) % 2
    time0 = 54000.0
    plotting.save_combined_plot(
        {}, FlatModel(), (times, bands), y, yerr, bands, np.full(2, 20.0), {},
        {"object_id": tmp_path.name, "z": 1.0}, bands=["g", "r"],
        plot_psd=False, time0=time0,
    )
    return axes[0], times + time0


def test_combined_plot_marks_isolated_extremes_at_their_observed_times(tmp_path, monkeypatch):
    y = 0.05 * np.sin(np.arange(120))
    y[12], y[93] = -6.0, 6.0
    yerr = np.full_like(y, 0.03)
    yerr[48] = 7.0
    original_y, original_err = y.copy(), yerr.copy()
    ax, times = _combined_light_curve(tmp_path, monkeypatch, y, yerr)

    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(yerr, original_err)
    assert len(ax.containers) == 2
    for band, errors in enumerate(ax.containers):
        points = errors.lines[0]
        np.testing.assert_array_equal(points.get_xdata(), times[band::2])
        np.testing.assert_allclose(points.get_ydata(), y[band::2] + 20.0 + 0.25 * band)
        bars = np.asarray(errors.lines[2][0].get_segments())
        ordinary = np.abs(y[band::2]) < 1.0
        lengths = bars[:, 1, 1] - bars[:, 0, 1]
        np.testing.assert_allclose(lengths[ordinary], 2 * yerr[band::2][ordinary])

    bottom, top = ax.get_ylim()
    assert 19.0 < top < 19.95
    assert 20.30 < bottom < 21.5
    triangles = sorted(
        (c for c in ax.collections if isinstance(c, PathCollection)),
        key=lambda c: c.get_offsets()[0, 0],
    )
    assert len(triangles) == 2
    for collection, symbol, i, edge in zip(triangles, "^v", (12, 93), (top, bottom)):
        marker = MarkerStyle(symbol)
        expected = marker.get_path().transformed(marker.get_transform())
        np.testing.assert_allclose(collection.get_paths()[0].vertices, expected.vertices)
        ((x, mag),) = collection.get_offsets()
        assert x == times[i]
        assert top < mag < bottom and abs(mag - edge) < 0.1 * (bottom - top)


def test_combined_plot_keeps_a_sustained_bright_state_visible(tmp_path, monkeypatch):
    y = np.zeros(120)
    y[:30] = -2.0
    ax, _ = _combined_light_curve(tmp_path, monkeypatch, y, np.full_like(y, 0.03))
    bottom, top = ax.get_ylim()
    assert top < 18.0 < 20.25 < bottom
    assert not any(isinstance(c, PathCollection) for c in ax.collections)
