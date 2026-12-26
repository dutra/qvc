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


def _fit_table_path(sample, plot_path, groups):
    """Choose a single run, even when just one of its two tables is available."""
    import os

    from .hubble_utils import resolve_qvc_data_path

    bands, lines = "two_drw_bands.csv", "two_drw_groups.csv"
    stem = lines if groups else bands
    configured = os.environ.get("QVC_TWO_DRW_BAND_TABLE")
    if configured:
        band_path = Path(resolve_qvc_data_path(configured))
        return band_path.with_name(lines) if groups else band_path

    source = sample.attrs.get("agn_data_filepath")
    folders = [Path(source).parent] if source else []
    folders.append(Path(plot_path))
    for folder in folders:
        if (folder / bands).is_file() or (folder / lines).is_file():
            return folder / stem
    for name in (bands, lines):
        try:
            return Path(resolve_qvc_data_path(name)).with_name(stem)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"Provide {stem} beside the AGN catalog or in the Hubble run directory")


def _fit_table(sample, plot_path, *, groups=False):
    """Select each fitted quasar once and verify its redshift."""
    import pandas as pd

    from .subtraction_test import _norm_id

    path = _fit_table_path(sample, plot_path, groups)
    frame = pd.read_csv(path, dtype={"oid": str})
    if not {"oid", "z"}.issubset(frame.columns):
        raise ValueError(f"{path.name} needs oid and z columns")
    # A resampled fit can include the same object more than once.
    selected = sample[["object_id", "z"]].copy()
    selected["object_id"] = selected.object_id.map(_norm_id)
    selected = selected.drop_duplicates().set_index("object_id").z
    if not selected.index.is_unique:
        raise ValueError("Conflicting redshifts for a repeated fitted quasar ID")
    frame["oid"] = frame.oid.map(_norm_id)
    frame = frame[frame.oid.isin(selected.index)]
    if frame.empty:
        raise ValueError(f"No fitted quasars match {path.name}")
    if not np.allclose(frame.z, frame.oid.map(selected), rtol=0, atol=1e-5):
        raise ValueError(f"Redshifts disagree between {path.name} and Hubble sample")
    print(f"{path} matched {frame.oid.nunique():,} of {len(selected):,} fitted quasars")
    return frame


def _write_blr_diagnostics(sample, plot_path, output):
    """Keep line measurements independent of the matched-night band mask."""
    groups = _fit_table(sample, plot_path, groups=True)
    from .blr_diagnostics import write_blr_diagnostics
    from .hubble_plotting import _SHEN_2024_LAG_LUMINOSITY_RELATIONS

    write_blr_diagnostics(groups, output, _SHEN_2024_LAG_LUMINOSITY_RELATIONS)


def _write_wavelength_diagnostic(sample, plot_path, output):
    """Render all continuum, RMS and color figures together for the fitted AGNs."""
    import subprocess
    import sys

    from .hubble_utils import QVC_ROOT

    bands = _fit_table(sample, plot_path)
    stem = output.resolve() / "variability_vs_wavelength"
    script = QVC_ROOT / "scripts" / "plot_two_drw_variability.py"
    if not script.is_file():
        raise FileNotFoundError(f"Cannot find the wavelength plotter at {script}")
    result = subprocess.run(
        [sys.executable, str(script), "--input", "-", "--output", str(stem)],
        input=bands.to_csv(index=False),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"Plotter exited with status {result.returncode}")
    if result.stdout:
        print(result.stdout.strip().replace(str(stem.parent), str(Path(plot_path) / "diagnostics")))
    if result.stderr:
        print(result.stderr.strip())


def _write_fitted_diagnostics(sample, plot_path):
    """Collect only pages rendered for this fit, even when reusing a plot directory."""
    from tempfile import TemporaryDirectory

    from pypdf import PdfWriter

    output = Path(plot_path) / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        current = Path(directory)
        for title, render in [
            ("Wavelength diagnostic", _write_wavelength_diagnostic),
            ("Individual BLR diagnostics", _write_blr_diagnostics),
        ]:
            try:
                render(sample, plot_path, current)
            except (FileNotFoundError, ValueError) as exc:
                warnings.warn(f"{title} unavailable: {exc}", stacklevel=3)

        # Missing band coverage can leave a subset of pages. Never use
        # last run's PDFs to fill those gaps.
        pages = {
            "variability_vs_wavelength": "Wavelength dependence by redshift",
            "variability_vs_wavelength_all": "All redshifts",
            "variability_vs_wavelength_slopes": "Wavelength slopes",
            "variability_vs_wavelength_rms": "Absolute RMS",
            "variability_vs_wavelength_color": "Variability by color",
            "variability_vs_wavelength_color_wavelength": "Filters and rest wavelength",
            "variability_vs_wavelength_color_redshift": "Filters and redshift",
        }
        for key in ("lag", "responsivity"):
            for axis in ("luminosity", "redshift"):
                pages[f"blr_{key}_vs_{axis}"] = f"{key.capitalize()} versus {axis}"
        name = "variability_and_blr.pdf"
        with PdfWriter() as book:
            for stem, label in pages.items():
                page = current / f"{stem}.pdf"
                if page.is_file():
                    book.append(str(page), outline_item=label, import_outline=False)
            count = len(book.pages)
            if count:
                book.add_metadata({"/Title": "QVC | Variability and BLR diagnostics"})
                book.write(str(current / name))
        for artifact in current.iterdir():
            artifact.replace(output / artifact.name)
        if count:
            print(f"Wrote {count} of {len(pages)} variability and BLR figures to {output / name}")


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
    _write_fitted_diagnostics(sample, plot_path)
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
