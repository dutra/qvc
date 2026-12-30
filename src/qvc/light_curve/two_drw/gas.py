"""External diffuse-continuum template and the adopted SDSS band response."""

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import hashlib
import io
import os

import numpy as np


GAS_SCALE = 0.18
GAS_LAG_DAYS = 100.0
_GRID_LOW, _GRID_HIGH, _GRID_STEP = 700., 9500., .0008
_CONTINUUM_PIVOT, _CONTINUUM_SLOPE = 2500., -1.5
_NORMALIZATION_WAVE, _DENOMINATOR_FLOOR = 3000., 1e-30
GAS_MODEL_SHA256 = "4a38786d14cb604ca5a48486368b8b56b0a4d646ad1a4b92120c560d84a18bf2"
TEMPLATE_FILE = "two_drw_diffuse_gas_template.dat"
FILTER_DIRECTORY = "two_drw_sdss_filters"
_BANDS = "ugri"
# Identify the original SDSS passbands by sorted, clipped FP64 arrays.
_FILTER_SHA256 = (
    "2999a0ec8e57386102c3080b0fbb5e75afa98b08618eed218d559749eb05fe6b",
    "9d9552c6dacaee183f1ed700a3a455b9fd53ca346b4cbfdc8681192077be7f35",
    "165c31f8ef7d4511a89fc8cd55dc8e7523c3277a8ca6c5c2631e48922031ffda",
    "803cd8dd4513eba7b475b6ef923a8b626ac1ec4fcdf2ec3143f7c51045406f68",
)


def _filter_files(root):
    names = tuple(f"SLOAN_SDSS.{b}.dat" for b in _BANDS)
    # Discover the installed data package without importing its JAX machinery.
    spec = find_spec("jaxsedfit")
    if spec is not None and spec.origin is not None:
        folder = Path(spec.origin).parent / "resources/filters/sloan/sdss"
        packaged = tuple(folder / name for name in names)
        if all(p.is_file() for p in packaged):
            return packaged
    # LC-only deployments can supply the identical files with the QVC data.
    return tuple(root / FILTER_DIRECTORY / name for name in names)


def _stamp(path):
    p = path.resolve(strict=True)
    s = p.stat()
    return str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _key():
    root = Path(os.environ.get("QVC_DATA_DIR") or "data").expanduser()
    return GAS_MODEL_SHA256, tuple(
        _stamp(path) for path in (root / TEMPLATE_FILE, *_filter_files(root))
    )


def _semantic_model_digest(template):
    """Identity of float64 knots, filters, grid and photon-weighting law."""
    digest = hashlib.sha256(
        b"qvc.two-drw-diffuse-gas.v1;unmasked;linear-in-log-wavelength;"
        b"photon-response-times-rest-wavelength-squared"
    )
    constants = [
        GAS_SCALE, GAS_LAG_DAYS, _GRID_LOW, _GRID_HIGH, _GRID_STEP,
        _CONTINUUM_PIVOT, _CONTINUUM_SLOPE, _NORMALIZATION_WAVE, _DENOMINATOR_FLOOR,
    ]
    digest.update(np.asarray(constants, dtype="<f8").tobytes())
    digest.update(hashlib.sha256(np.asarray(template, dtype="<f8").tobytes()).digest())
    for h in _FILTER_SHA256:
        digest.update(bytes.fromhex(h))
    return digest.hexdigest()


@lru_cache(maxsize=8)
def _calibration(key):
    expected_model_digest, stamps = key
    paths = tuple(Path(k[0]) for k in stamps)
    blobs = tuple(p.read_bytes() for p in paths)
    if tuple(_stamp(p) for p in paths) != stamps:
        raise ValueError("Diffuse gas calibration changed while loading")
    template = np.loadtxt(io.BytesIO(blobs[0]))
    if (
        template.shape != (12, 2)
        or not np.isfinite(template).all()
        or (template <= 0).any()
        or (np.diff(template[:, 0]) <= 0).any()
    ):
        raise ValueError(
            "Expected 12 ordered positive wavelength and gas-template ratio knots "
            f"in {TEMPLATE_FILE}"
        )
    wave, ratio = template.T
    at_3000 = ratio[wave == _NORMALIZATION_WAVE]
    if at_3000.size != 1 or not np.isclose(at_3000[0], 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("Diffuse gas template must be normalized to one at 3000 Angstrom")

    filters = []
    for band, blob, expected in zip(_BANDS, blobs[1:], _FILTER_SHA256, strict=True):
        w, t = np.loadtxt(io.BytesIO(blob)).T
        order = np.argsort(w)
        w, t = w[order], np.clip(t[order], 0, None)
        t[t == 0] = 0.0
        semantic = np.c_[w, t].astype("<f8").tobytes()
        h = hashlib.sha256(semantic).hexdigest()
        if h != expected:
            raise ValueError(f"SDSS {band} filter differs from the adopted diffuse-gas calibration")
        filters.append((w, t))

    # Use the exact historical integration grid and continuum normalization.
    if _semantic_model_digest(template) != expected_model_digest:
        raise ValueError("Diffuse gas template differs from the adopted model")
    x = np.exp(np.arange(np.log(_GRID_LOW), np.log(_GRID_HIGH), _GRID_STEP))
    continuum = (x / _CONTINUUM_PIVOT) ** _CONTINUUM_SLOPE
    shape = np.interp(np.log(x), np.log(wave), ratio)
    return x, continuum, shape, tuple(filters)


@lru_cache(maxsize=4096)
def _template_band(key, redshift):
    x, continuum, shape, filters = _calibration(key)
    observed = x * (1 + redshift)
    result = np.empty(4)
    for i, (wave, transmission) in enumerate(filters):
        weight = np.interp(observed, wave, transmission, left=0.0, right=0.0) * x * x
        result[i] = (weight @ (shape * continuum)) / max(weight @ continuum, _DENOMINATOR_FLOOR)
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("Invalid diffuse-gas passband projection")
    result.setflags(write=False)
    return result


def template_band(redshift):
    """Unmasked dimensionless ugri template factors, normalized at 3000 Å."""
    if not np.isfinite(redshift) or redshift < 0:
        raise ValueError("Expected a nonnegative finite redshift")
    return _template_band(_key(), float(redshift)).copy()


def gas_model_digest():
    """Portable content identity of the adopted external model and passbands."""
    return GAS_MODEL_SHA256
