"""Synthetic conditional-calibration checks for the two-DRW display."""

from types import SimpleNamespace

import numpy as np
import pytest

from qvc.light_curve.two_drw.plotting import (
    calibration_adjusted_flux,
    calibration_offset,
)


def test_display_residual_matches_instrument_conditional_residual():
    rng = np.random.default_rng(41)
    n = 12
    survey = np.arange(n) % 3
    z = np.column_stack([survey == 1, survey == 2, rng.normal(size=n)]) * 0.3
    error = rng.uniform(0.02, 0.1, n)
    mean = rng.uniform(0.5, 1.5, n)
    flux = mean + rng.normal(size=n)
    design = SimpleNamespace(flux=flux.copy(), calibration=z.copy(), error=error.copy())
    signal = 0.4 * np.exp(-np.abs(np.subtract.outer(np.arange(n), np.arange(n))))
    cal = z @ z.T
    intrinsic = mean.copy()
    instrument = mean.copy()
    factors = []
    weights = np.array([0.23, 0.77])
    for w, extra in zip(weights, [0.0, 1.5]):
        covariance = signal + cal + np.diag(error**2 + extra * (survey == 0))
        lower = np.linalg.cholesky(covariance)
        factors.append((lower, np.linalg.solve(lower, flux - mean)))
        alpha = np.linalg.solve(covariance, flux - mean)
        intrinsic += w * (signal @ alpha)
        instrument += w * ((signal + cal) @ alpha)

    assert not np.allclose(instrument, intrinsic)
    for _ in range(2):
        points = calibration_adjusted_flux(design, np.log(weights) - 1200, factors)
        np.testing.assert_allclose(points - intrinsic, flux - instrument, atol=1e-12)
        assert not np.shares_memory(points, design.flux)
    np.testing.assert_array_equal(design.flux, flux)
    np.testing.assert_array_equal(design.error, error)
    np.testing.assert_array_equal(design.calibration, z)


def test_empty_design_columns_and_inconsistent_mixture():
    design = SimpleNamespace(flux=np.arange(3.0), calibration=np.empty((3, 0)))
    factors = [(np.eye(3), np.ones(3))]
    np.testing.assert_array_equal(
        calibration_adjusted_flux(design, [0], factors), design.flux
    )
    for logs in [[], [0, 0], [-np.inf], [np.nan]]:
        with pytest.raises(ValueError, match="weight"):
            calibration_adjusted_flux(design, logs, factors)
    with pytest.raises(ValueError, match="factor"):
        calibration_adjusted_flux(design, [0], [(np.eye(1), np.ones(1))])


def test_card_points_and_errors_use_conditional_flux_once():
    from pathlib import Path

    from matplotlib import style
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.figure import Figure

    from qvc.light_curve.two_drw.plotting import (
        CALIBRATED_HEADING,
        curves,
        mag,
    )

    n = 8
    mu = np.ones(4)
    band = np.arange(n) % 4
    raw = np.linspace(1.2, 1.4, n)
    design = SimpleNamespace(flux=raw, calibration=np.eye(n))
    error = np.full(n, 0.03)
    lower = np.sqrt(1 + error[0] ** 2) * np.eye(n)
    residual = raw - mu[band]
    offset = calibration_offset(
        design, [0.0], [(lower, np.linalg.solve(lower, residual))]
    )
    expected = raw - residual / (1 + error[0] ** 2)
    grid = np.linspace(0.0, n, 50)
    card = dict(
        y=raw,
        calibration_offset=offset,
        e=error,
        t=np.arange(n),
        b=band,
        keep=np.ones(n, dtype=bool),
        mu=mu,
        grid=grid,
        pred=np.ones((4, grid.size)),
        sd=np.full((4, grid.size), 0.01),
    )
    original = {k: v.copy() for k, v in card.items()}
    with style.context(str(Path(__file__).resolve().parents[1] / "src/style.mplstyle")):
        fig = Figure()
        canvas = FigureCanvasAgg(fig)
        for ax in fig.subplots(2):
            ax.set_title(CALIBRATED_HEADING)
            assert curves(ax, card, small=True) == 0
            points = [p for p in ax.collections if isinstance(p, PathCollection)]
            errors = [p for p in ax.collections if isinstance(p, LineCollection)]
            assert len(points) == len(errors) == len(ax.lines) == 4
            for j in range(4):
                off = 0.25 * (j - 2)
                sel = band == j
                np.testing.assert_allclose(
                    points[j].get_offsets()[:, 1], mag(expected[sel]) + off, atol=1e-13
                )
                bounds = expected[sel, None] + error[sel, None] * np.array([1.0, -1.0])
                np.testing.assert_allclose(
                    np.array(errors[j].get_segments())[:, :, 1],
                    mag(bounds) + off,
                    atol=1e-13,
                )
                np.testing.assert_allclose(ax.lines[j].get_ydata(), mag(mu[j]) + off)
        canvas.draw()
        for k, v in original.items():
            np.testing.assert_array_equal(card[k], v)
        with pytest.raises(ValueError, match="calibration offset"):
            curves(ax, dict(card, calibration_offset=0.2))
        with pytest.raises(KeyError, match="Regenerate card inputs"):
            curves(ax, {k: v for k, v in card.items() if k != "calibration_offset"})
