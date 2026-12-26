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


def evaluate(obs, band, x, gradient=False):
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
    n = len(design[0])
    if (
        design[-2].dtype != np.int32
        or design[-2].shape != (n,)
        or not np.isin(design[-2], [0, 1, 2]).all()
    ):
        raise ValueError("invalid survey index")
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
