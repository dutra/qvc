"""Compile the two CPU state-space kernels on first use. No network or JAX dependency."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
from functools import lru_cache
import subprocess
import tempfile

import numpy as np

_PTR = ct.c_void_p
_INT = ct.c_int


@lru_cache(maxsize=2)
def library(fixed=False):
    """Use a private, content-addressed cache and publish only complete builds."""
    source = Path(__file__).with_name("fixed.cpp" if fixed else "independent.cpp")
    opts = ["-O3", "-std=c++17", "-fPIC", "-shared", "-fno-math-errno"]
    # Keep caches portable between CPU generations on a shared home directory.
    if platform.machine() == "x86_64" and "AVX2" in _features():
        opts.append("-mavx2")
    compiler = os.environ.get("CXX", "c++")
    key = hashlib.sha256(
        source.read_bytes()
        + repr((compiler, opts, platform.system(), platform.machine())).encode()
    ).hexdigest()
    folder = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "qvc-two-drw"
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        folder.is_symlink()
        or folder.stat().st_uid != os.getuid()
        or folder.stat().st_mode & 0o077
    ):
        raise PermissionError(f"Expected private kernel cache at {folder}")
    path = folder / f"{key}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            out = Path(temp) / "kernel.so"
            subprocess.run([compiler, *opts, str(source), "-o", str(out)], check=True)
            os.replace(out, path)
    lib = ct.CDLL(str(path))
    spec = [_INT, _INT, _PTR, _PTR, _INT, _PTR, _PTR]
    if fixed:
        args = [_INT, _INT, _PTR, ct.c_double] + [_PTR] * 9
        lib.echo_ad.argtypes = args
        lib.echo_ad.restype = ct.c_double
        lib.loglike.argtypes = [_INT] + args
        lib.loglike.restype = None
        lib.project_lc.argtypes = spec
        lib.project_lc.restype = _INT
    else:
        lib.eval_full.argtypes = [*spec, _INT]
        lib.eval_full.restype = None
        lib.visit_likelihood.argtypes = [
            *spec[:-1],
            _PTR,
            _PTR,
            _INT,
            _INT,
            ct.c_double,
            ct.c_double,
            _PTR,
            _PTR,
        ]
        lib.visit_likelihood.restype = _INT
        for f in (lib.project_lc, lib.infoqt):
            f.argtypes = spec
            f.restype = _INT
    return lib


def _features():
    path = Path("/proc/cpuinfo")
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("flags"):
                return line.upper().split()
    return []


def doubles(x):
    return np.require(x, dtype=np.float64, requirements=["C", "A"])


def _buffer(a, dtype=np.float64):
    return (
        isinstance(a, np.ndarray)
        and a.dtype == dtype
        and a.flags.c_contiguous
        and a.flags.aligned
        and np.isfinite(a).all()
    )


def _parameters(x, width, single=False):
    return (
        _buffer(x)
        and x.ndim == 2
        and x.shape[1] == width
        and x.shape[0] > 0
        and (not single or len(x) == 1)
    )


def _indices(x, maximum):
    return np.all((x >= 0) & (x < maximum) & (x == np.floor(x)))


def _independent_bands(band):
    # The C++ readout uses row stride 10 and one shared gas lag (a[9]).
    return (
        _buffer(band)
        and band.shape == (4, 10)
        and (band[:, 8] >= 0).all()
        and np.all(band[:, 9] == band[0, 9])
        and -700. < band[0, 9] < 700.
    )


def _independent_arrays(obs, band, x, max_aux=24, single=False):
    return (
        _buffer(obs)
        and obs.ndim == 2
        and obs.shape[0] > 0
        and 6 <= obs.shape[1] <= 6 + max_aux
        and _indices(obs[:, 1], 4)
        and _indices(obs[:, 5], 3)
        and (obs[:, 0] >= 0).all()
        and _independent_bands(band)
        and _parameters(x, 26, single)
    )


def evaluate(obs, band, x, gradient=False):
    if not _independent_arrays(obs, band, x, single=gradient):
        raise ValueError("invalid independent likelihood arrays")
    out = np.empty(27 if gradient else len(x))
    library().eval_full(
        len(obs),
        obs.shape[1] - 6,
        obs.ctypes.data,
        band.ctypes.data,
        len(x),
        x.ctypes.data,
        out.ctypes.data,
        int(gradient),
    )
    if gradient:
        return out[0], out[1:]
    return out


def project(row, band, x, fixed):
    band_ok = (_buffer(band) and band.shape == (4, 3)
               if fixed else _independent_bands(band))
    if not (
        _buffer(row)
        and row.ndim == 2
        and row.shape[1] == 6
        and _indices(row[:, 1], 4)
        and (row[:, 0] >= 0).all()
        and band_ok
        and _parameters(x, 6 if fixed else 26)
    ):
        raise ValueError("invalid targeting projection arrays")
    out = np.empty((len(x), 4, 4))
    if library(fixed).project_lc(
        len(row),
        4,
        row.ctypes.data,
        band.ctypes.data,
        len(x),
        x.ctypes.data,
        out.ctypes.data,
    ):
        raise ValueError("invalid targeting projection")
    return out


def information(obs, band, x):
    if not _independent_arrays(obs, band, x, max_aux=28):
        raise ValueError("invalid reference design arrays")
    out = np.empty((len(x), 3))
    if library().infoqt(
        len(obs),
        obs.shape[1] - 6,
        obs.ctypes.data,
        band.ctypes.data,
        len(x),
        x.ctypes.data,
        out.ctypes.data,
    ):
        raise ValueError("invalid reference design")
    return out


def fixed_likelihood(design, x, gradient=False):
    if not (
        isinstance(design, (tuple, list))
        and len(design) == 8
        and all(_buffer(a) and a.ndim == 1 for a in design[:6])
        and _buffer(design[-1])
        and design[-1].ndim == 2
        and _parameters(x, 6, gradient)
    ):
        raise ValueError("invalid fixed likelihood arrays")
    n = len(design[0])
    if not (
        n > 0
        and all(a.shape == (n,) for a in design[:6])
        and (design[0] >= 0).all()
        and design[-1].shape[0] == n
        and 1 <= design[-1].shape[1] < 40
        and _buffer(design[-2], np.int32)
        and design[-2].shape == (n,)
        and _indices(design[-2], 3)
    ):
        raise ValueError("invalid fixed design or survey index")
    args = [
        n,
        design[-1].shape[1],
        x.ctypes.data,
        68.0,
        *(v.ctypes.data for v in design),
    ]
    if gradient:
        out = np.zeros(6)
        value = library(True).echo_ad(*args, out.ctypes.data)
        return value, out
    out = np.empty(len(x))
    library(True).loglike(len(x), *args, out.ctypes.data)
    return out


def visit_likelihood(obs, band, x, ix, group, scale, odds, details):
    """Evaluate the visit mixture and optionally return conditional offset moments."""
    if not (
        _independent_arrays(obs, band, x, single=details)
        and _buffer(ix, np.int32)
        and _buffer(group, np.int32)
        and ix.ndim == 1
        and 1 <= len(ix) <= 64
        and group.shape == ix.shape
        and _indices(ix, len(obs))
        and group[0] == 0
        and 0 <= group[-1] < 20
        and np.all((np.diff(group) >= 0) & (np.diff(group) <= 1))
        and np.isfinite(scale)
        and np.isfinite(odds)
        and scale > 0
        and odds > 0
    ):
        raise ValueError("invalid visit likelihood arrays")
    m = len(ix)
    loss = np.empty(len(x))
    info = np.zeros(m * (m + 2)) if details else None
    if library().visit_likelihood(
        len(obs),
        obs.shape[1] - 6,
        obs.ctypes.data,
        band.ctypes.data,
        len(x),
        x.ctypes.data,
        ix.ctypes.data,
        group.ctypes.data,
        m,
        int(group[-1]) + 1,
        scale,
        odds,
        loss.ctypes.data,
        info.ctypes.data if details else None,
    ):
        raise ValueError("invalid visit configuration or Gaussian factorization")
    return loss, info
