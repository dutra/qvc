"""Completeness and variability diagnostics for AGN Hubble diagrams."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patheffects import withStroke
from matplotlib.ticker import AutoMinorLocator

STYLE = Path(__file__).resolve().parents[2] / "style.mplstyle"
CONTOUR_LEVELS = (1, 10, 30, 60, 90)
COMPLETENESS_STEM = "completeness_vs_magnitude_redshift"
AMPLITUDE_STEM = "variability_amplitude_ratios"


def _save(fig, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for extension in (".pdf", ".png"):
            fig.savefig(output.with_suffix(extension), dpi=300 if extension == ".pdf" else 220)
    finally:
        plt.close(fig)


def plot_completeness_grid(mag_edges, z_edges, observed, expected, output):
    """Render an unclipped count ratio from counts on the same (mag, z) grid.

    Callers supply the counts with the desired smoothing and LF normalization.
    Cells with less than one expected object are masked.
    """
    observed, expected = np.asarray(observed), np.asarray(expected)
    shape = (len(mag_edges) - 1, len(z_edges) - 1)
    if observed.shape != shape or expected.shape != shape:
        raise ValueError("Count arrays must have shape (magnitude bins, redshift bins)")
    ratio = np.ma.masked_where(expected < 1, 100 * observed / np.maximum(expected, 1))
    if not ratio.count():
        raise ValueError("No LF-supported cells in the completeness grid")
    with plt.style.context([str(STYLE), {"pdf.fonttype": 42}]):
        fig, ax = plt.subplots(figsize=(7.2, 5.15))
        fig.subplots_adjust(left=0.145, right=0.843, top=0.967, bottom=0.14)
        cmap = plt.get_cmap("viridis").with_extremes(bad="#ebedf0")
        upper = max(100, 10 * np.ceil(ratio.max() / 10))
        mesh = ax.pcolormesh(
            z_edges,
            mag_edges,
            np.maximum(ratio, 0.1),
            norm=LogNorm(0.1, upper),
            cmap=cmap,
            rasterized=True,
        )
        levels = [level for level in CONTOUR_LEVELS if ratio.min() < level < ratio.max()]
        if levels and min(shape) >= 2:
            contours = ax.contour(
                (z_edges[:-1] + z_edges[1:]) / 2,
                (mag_edges[:-1] + mag_edges[1:]) / 2,
                ratio,
                levels=levels,
                colors="#20242d",
                linewidths=0.9,
                alpha=0.85,
            )
            for label in ax.clabel(contours, fmt="%g%%", fontsize=9):
                label.set_path_effects([withStroke(linewidth=2.2, foreground="white")])
        ax.invert_yaxis()
        ax.set(xlabel=r"$z$", ylabel=r"$m_{2500\,\mathrm{\AA}}$ (mag)")
        ax.tick_params(labelsize=11)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        bar = fig.colorbar(
            mesh,
            cax=fig.add_axes([0.866, 0.14, 0.024, 0.827]),
            extend="min",
            ticks=[0.1, 1, 10, 100],
        )
        bar.ax.set_yticklabels(["0.1", "1", "10", "100"])
        bar.ax.tick_params(labelsize=10)
        bar.set_label("Observed / LF expected (%)", size=12)
        _save(fig, output)


def plot_amplitude_ratios(sample, amplitudes, output):
    """Bootstrap median paired log-amplitude ratios in redshift bins."""
    from .subtraction_test import RELNOISE_MAX

    usable = amplitudes[
        np.isfinite(amplitudes.amp) & amplitudes.relnoise.between(0, RELNOISE_MAX, inclusive="left")
    ]
    measured = usable.pivot(index="object_id", columns="band", values="amp").reindex(
        columns=list("ugri")
    )
    frame = (
        sample.copy()
        .drop_duplicates("object_id")
        .set_index("object_id")
        .join(measured, how="inner")
    )
    frame = frame[np.isfinite(frame.z) & (frame.z >= 0)]
    model_prefix = "log_sigma_total_rms_band_"
    rng = np.random.default_rng(1476)
    with plt.style.context([str(STYLE), {"pdf.fonttype": 42}]):
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.1), sharex=True)
        fig.subplots_adjust(hspace=0.11)
        count = 0
        for ax, band in zip(axes, "ugi", strict=True):
            keys = [model_prefix + band, model_prefix + "r"]
            has_model = set(keys).issubset(frame.columns)
            for _, group in frame.groupby(np.floor(frame.z / 0.1)):
                pair = group.dropna(subset=[band, "r"])
                if len(pair) < 15:
                    continue
                values = (pair[band] - pair.r).to_numpy()
                z = pair.z.median()
                draws = np.median(rng.choice(values, (300, len(values))), axis=1)
                ax.errorbar(
                    z,
                    np.median(values),
                    yerr=draws.std(ddof=1),
                    color="#c22040",
                    fmt="o",
                    label="Observed" if count == 0 else None,
                )
                if has_model:
                    model = (pair[keys[0]] - pair[keys[1]]).dropna()
                    if len(model) >= 15:
                        ax.plot(
                            z,
                            model.median(),
                            color="#17579a",
                            marker="s",
                            linestyle="none",
                            label="Light-curve model"
                            if ax.get_legend_handles_labels()[1].count("Light-curve model") == 0
                            else None,
                        )
                count += 1
            ax.set_ylabel(rf"$\log_{{10}}(\sigma_{{{band}}}/\sigma_r)$")
        if not count:
            plt.close(fig)
            raise ValueError("No redshift bins with at least 15 usable amplitude pairs")
        axes[-1].set_xlabel(r"$z$")
        handles = {}
        for ax in axes:
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                handles[label] = handle
        axes[0].legend(handles.values(), handles.keys(), frameon=False)
        _save(fig, output)


def _fit_table(sample, plot_path, *, groups=False):
    """Resolve the matched experiment once per table, without mixing runs."""
    import os

    import pandas as pd

    from .hubble_utils import resolve_qvc_data_path
    from .subtraction_test import _norm_id

    stem = "two_drw_groups.csv" if groups else "two_drw_bands.csv"
    configured = os.environ.get("QVC_TWO_DRW_BAND_TABLE")
    folder = Path(plot_path)
    if configured:
        band_path = Path(resolve_qvc_data_path(configured))
        path = band_path.with_name(stem) if groups else band_path
    elif (folder / "two_drw_bands.csv").is_file() or (folder / "two_drw_groups.csv").is_file():
        path = folder / stem
    else:
        try:
            path = Path(resolve_qvc_data_path(stem))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Provide the matched {stem} in the run directory or beside QVC_TWO_DRW_BAND_TABLE"
            ) from exc

    frame = pd.read_csv(path, dtype={"oid": str})
    if not {"oid", "z"}.issubset(frame.columns):
        raise ValueError(f"{path.name} needs oid and z columns")
    selected = sample.assign(object_id=sample.object_id.map(_norm_id)).set_index("object_id").z
    if not selected.index.is_unique:
        raise ValueError("Duplicate fitted quasar IDs")
    frame["oid"] = frame.oid.map(_norm_id)
    frame = frame[frame.oid.isin(selected.index)]
    if frame.empty:
        raise ValueError(f"No fitted quasars match {path.name}")
    if not np.allclose(frame.z, frame.oid.map(selected), rtol=0, atol=1e-5):
        raise ValueError(f"Redshifts disagree between {path.name} and Hubble sample")
    print(f"{path.name} matched {frame.oid.nunique():,} of {len(selected):,} fitted quasars")
    return frame


def _write_blr_diagnostics(sample, plot_path):
    """Keep line measurements independent of the matched-night band mask."""
    groups = _fit_table(sample, plot_path, groups=True)
    from .blr_diagnostics import write_blr_diagnostics
    from .hubble_plotting import _SHEN_2024_LAG_LUMINOSITY_RELATIONS

    write_blr_diagnostics(
        groups, Path(plot_path) / "diagnostics", _SHEN_2024_LAG_LUMINOSITY_RELATIONS
    )


def _write_wavelength_diagnostic(sample, plot_path):
    """Render all continuum, RMS and color figures together for the fitted AGNs."""
    import subprocess
    import sys

    from .hubble_utils import QVC_ROOT

    bands = _fit_table(sample, plot_path)
    output = Path(plot_path).resolve() / "diagnostics" / "variability_vs_wavelength"
    script = QVC_ROOT / "scripts" / "plot_two_drw_variability.py"
    if not script.is_file():
        raise FileNotFoundError(f"Cannot find the wavelength plotter at {script}")
    result = subprocess.run(
        [sys.executable, str(script), "--input", "-", "--output", str(output)],
        input=bands.to_csv(index=False),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"Plotter exited with status {result.returncode}")
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())


def write_hubble_diagnostics(sample, plot_path, completeness_params):
    """Write the paper diagnostics from the run's existing inputs."""
    import os

    from .subtraction_test import (
        DEFAULT_AMPLITUDES,
        MissingInput,
        _norm_id,
        read_amplitudes,
    )

    output = Path(plot_path) / "diagnostics"
    model = completeness_params[0] if completeness_params is not None else None
    union = getattr(model, "union_params", None)
    model = union[0] if union is not None else model
    grid = getattr(model, "paper_count_grid", None)
    if grid is not None:
        try:
            plot_completeness_grid(*grid, output / COMPLETENESS_STEM)
        except ValueError as exc:
            warnings.warn(f"Completeness diagnostic unavailable: {exc}", stacklevel=2)
    else:
        warnings.warn(
            "Completeness diagnostic unavailable: no LF count grid for this run", stacklevel=2
        )

    if sample.empty or not {"object_id", "z"}.issubset(sample.columns):
        return
    try:
        _write_wavelength_diagnostic(sample, plot_path)
    except (FileNotFoundError, ValueError) as exc:
        warnings.warn(f"Wavelength diagnostic unavailable: {exc}", stacklevel=2)
    try:
        _write_blr_diagnostics(sample, plot_path)
    except (FileNotFoundError, ValueError) as exc:
        warnings.warn(f"Individual BLR diagnostics unavailable: {exc}", stacklevel=2)
    archive = os.environ.get("QVC_BAND_AMPLITUDES")
    try:
        try:
            amplitudes, _ = read_amplitudes(archive or DEFAULT_AMPLITUDES)
        except MissingInput:
            if archive:
                raise
            amplitudes, _ = read_amplitudes(
                "plots/band_ratio_campaign/star_recalibration/tables/"
                "master_calibrated_catalog_v2_band_amplitudes.parquet"
            )
        plot_amplitude_ratios(
            sample.assign(object_id=sample.object_id.map(_norm_id)),
            amplitudes,
            output / AMPLITUDE_STEM,
        )
    except (MissingInput, ValueError) as exc:
        warnings.warn(f"Amplitude-ratio diagnostic unavailable: {exc}", stacklevel=2)
