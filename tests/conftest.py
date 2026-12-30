"""Explicit synthetic gas-template fixture for the existing two-DRW tests."""

import hashlib
from importlib.util import find_spec
from pathlib import Path
import shutil

import numpy as np
import pytest


@pytest.fixture
def synthetic_two_drw_template(tmp_path, monkeypatch):
    from qvc.light_curve.two_drw import gas

    # Use the existing native instrument curves when the spectral package
    # supplies them; otherwise generate analytic, entirely synthetic bands.
    spectral = find_spec("jaxsedfit")
    filter_names = [f"SLOAN_SDSS.{band}.dat" for band in "ugri"]
    filter_sources = []
    if spectral is not None and spectral.origin is not None:
        folder = Path(spectral.origin).parent / "resources/filters/sloan/sdss"
        filter_sources = [folder / name for name in filter_names]
    if not filter_sources or not all(path.is_file() for path in filter_sources):
        offset = np.linspace(-1.0, 1.0, 19)
        synthetic = [np.column_stack([center + width * offset,
                                      (1.0 - np.abs(offset)) * (1.0 + .05 * offset)])
                     for center, width in zip(np.linspace(3600., 8100., 4),
                                              400. + 100. * np.arange(4))]
        # Match the production semantic algorithm, with a test-only pin
        # for these generated floats. Production pinning is never edited.
        pins = tuple(hashlib.sha256(curve.astype("<f8").tobytes()).hexdigest()
                     for curve in synthetic)
        monkeypatch.setattr(gas, "_FILTER_SHA256", pins)
        filter_sources = []

    def install(directory, exponent=0.3):
        directory.mkdir(parents=True, exist_ok=True)
        wave = np.array([500., 800., 1200., 1700., 2200., 2600., 3000.,
                         3500., 4500., 6000., 8000., 12000.])
        template = np.column_stack([wave, (3000. / wave) ** exponent])
        path = directory / "two_drw_diffuse_gas_template.dat"
        np.savetxt(path, template, fmt="%.17g")
        filters = directory / gas.FILTER_DIRECTORY
        filters.mkdir(exist_ok=True)
        if filter_sources:
            for source in filter_sources:
                shutil.copyfile(source, filters / source.name)
        else:
            for name, curve in zip(filter_names, synthetic):
                np.savetxt(filters / name, curve, fmt="%.17g")
        monkeypatch.setenv("QVC_DATA_DIR", str(directory))
        monkeypatch.setattr(gas, "GAS_MODEL_SHA256", gas._semantic_model_digest(template))
        return path

    install(tmp_path / "gas_template")
    return install
