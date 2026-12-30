"""The handoff is calibrated, signed *total* PSF flux in chronological order."""

from dataclasses import dataclass, fields
import hashlib
from pathlib import Path
import numpy as np

from ._native import doubles

GROUPS = ("mgii", "civ", "ciii", "other_broad", "feii", "balmer")
BANDS = ("u", "g", "r", "i")


def spectral_response(continuum, line, narrow, feii, balmer, shares):
    """Combine matched PSF draws of shape (draw, 4), keeping narrow lines steady.

    The inputs are fractions of the same total in each draw. Shares are
    the broad fractions within each passband, in GROUPS[:4] order.
    """
    draws = np.asarray([continuum, line, narrow, feii, balmer], float)
    shares = np.asarray(shares, float)
    if (
        draws.ndim != 3
        or draws.shape[1] == 0
        or draws.shape[2] != 4
        or shares.shape != (4, 4)
    ):
        raise ValueError("need matched ugri draws and four line shares per band")
    if (
        not np.isfinite(draws).all()
        or not np.isfinite(shares).all()
        or (shares < 0).any()
    ):
        raise ValueError("invalid spectral fractions")
    if np.min(draws) < -1e-8 or np.min(draws[1] - draws[2]) < -1e-8:
        raise ValueError("narrow flux must be a nonnegative part of the total lines")
    cont, lines, _, iron, bc = np.median(draws, axis=1)
    broad = np.maximum(np.median(draws[1] - draws[2], axis=0), 0.0)
    if not np.allclose(shares.sum(axis=1)[broad > 0], 1.0, rtol=1e-6):
        raise ValueError("line shares must sum to one for nonzero broad flux")
    scale = np.maximum(1.0, cont + lines + iron + bc)
    return (
        np.maximum(np.c_[cont, broad[:, None] * shares, iron, bc], 0.0) / scale[:, None]
    )


def spectral_response_from_catalog(record):
    """Build the ugri response from one joint spectral catalog row.

    Use the matched-draw broad median. Independent medians of all lines
    and of narrow lines need not differ by that value. Host and steady
    narrow light stay in the reference flux. Apply band calibration once
    to this output, exactly as for the draw-level response.
    """
    def by_band(component):
        try:
            return np.array(
                [record[f"f_{component}_psf_{band}"] for band in BANDS], dtype=float
            )
        except KeyError as exc:
            raise ValueError(
                f"Missing {exc.args[0]}. Regenerate the band fractions from the "
                "saved joint spectral posterior."
            ) from exc

    cont, line, broad, iron, bc = (
        by_band(name) for name in ("cont", "line", "broad", "feii", "bc")
    )
    groups = np.column_stack([by_band(f"broad_{name}") for name in GROUPS[:4]])
    total = groups.sum(axis=1)
    if (
        not np.isfinite(groups).all()
        or (groups < 0).any()
        or (broad < 0).any()
        or not np.allclose(total, broad, rtol=1e-6, atol=0)
    ):
        raise ValueError("Invalid broad-line fractions or inconsistent broad total")
    shares = np.divide(
        groups, total[:, None], out=np.zeros_like(groups), where=total[:, None] > 0
    )
    return spectral_response(
        cont[None], line[None], (line - broad)[None], iron[None], bc[None], shares
    )


def isolated_excursion(days, band, survey, flux, error, protected):
    """Flag just one uncorroborated excursion. Never require positive measured flux."""
    center = np.zeros(len(days))
    scale = np.full(len(days), np.inf)
    key = 10 * survey + band
    for k in np.unique(key):
        use = key == k
        if use.sum() < 6:
            continue
        y = flux[use]
        center[use] = med = np.median(y)
        scatter = max(1.4826 * np.median(abs(y - med)), np.median(error[use]))
        scale[use] = np.hypot(error[use], scatter)
    delta = flux - center
    suspect = (abs(delta) > 10 * scale) & (abs(delta) > 4 * abs(center))
    if suspect.sum() != 1:
        return np.zeros_like(suspect)
    j = np.flatnonzero(suspect)[0]
    nearby = (abs(days - days[j]) <= 10) & ~suspect
    if protected[j] or np.any(nearby & (delta * np.sign(delta[j]) > 5 * scale)):
        return np.zeros_like(suspect)
    return suspect


@dataclass(frozen=True)
class Design:
    """Design for one AGN. All fluxes are divided by the external PSF scale.

    time is rest-frame days. response has columns [continuum, *GROUPS].
    calibration contains Gaussian nuisance columns, excluding band means.
    contrasts maps visits into measured targeting-minus-mean contrasts.
    extra_variance is the additional variance for the 1% imaging component.
    """

    time: np.ndarray
    band: np.ndarray
    survey: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    jitter: np.ndarray
    calibration: np.ndarray
    wavelength: np.ndarray
    response: np.ndarray
    contrasts: np.ndarray
    extra_variance: np.ndarray
    redshift: float
    object_id: int
    reference_means: np.ndarray | None = None
    removed: int = 0

    def __post_init__(self):
        n = len(self.time)
        if not n or not np.isfinite(self.redshift) or self.redshift < 0:
            raise ValueError("invalid redshift or empty light curve")
        for name in (
            "time",
            "band",
            "survey",
            "flux",
            "error",
            "jitter",
            "extra_variance",
            "calibration",
            "wavelength",
            "response",
            "contrasts",
        ):
            val = doubles(getattr(self, name))
            expected = {
                "calibration": (n, val.shape[-1]),
                "wavelength": (4,),
                "response": (4, 7),
                "contrasts": (n, 4),
            }.get(name, (n,))
            if val.shape != expected or not np.isfinite(val).all():
                raise ValueError(f"invalid {name}, expected {expected}")
            if name in ("band", "survey"):
                if not np.isin(val, range(4 if name == "band" else 3)).all():
                    raise ValueError(f"invalid {name} index")
                val = val.astype(np.int32)
            object.__setattr__(self, name, val)
        if (
            np.any(np.diff(self.time) < 0)
            or np.any(self.error <= 0)
            or np.any(self.jitter < 0)
            or np.any(self.extra_variance < 0)
            or np.any(self.wavelength <= 0)
            or np.any(self.response < 0)
            or self.calibration.shape[1] > 24
        ):
            raise ValueError("invalid time order, response, noise or nuisance columns")
        row, col = np.nonzero(self.contrasts)
        if (
            np.any(self.survey[row] != 0)
            or np.any(self.band[row] != col)
            or not np.allclose(self.contrasts.sum(axis=0), 0.0, rtol=0.0, atol=1.0e-8)
        ):
            raise ValueError("targeting must be within-band zero-sum SDSS contrasts")
        ref = self.reference_means
        if ref is None:
            ref = [
                np.median(self.flux[self.band == j]) if np.any(self.band == j) else 1.0
                for j in range(4)
            ]
        if np.shape(ref) != (4,) or not np.isfinite(ref).all():
            raise ValueError("four finite starting levels required")
        object.__setattr__(self, "reference_means", doubles(ref))

    @property
    def rows(self):
        return doubles(
            np.c_[
                np.r_[np.diff(self.time), 0.0],
                self.band,
                self.error**2,
                self.flux - 1.0,
                self.jitter**2,
                self.survey,
                self.calibration,
            ]
        )

    @property
    def fixed_bands(self):
        return doubles(np.c_[np.log(self.wavelength / 2500.0), self.response])

    @property
    def bands(self):
        """Independent response with a coherent delayed diffuse-gas loading."""
        from .gas import GAS_LAG_DAYS, GAS_SCALE, template_band

        gas_share = GAS_SCALE * template_band(self.redshift) * self.response[:, 0]
        return doubles(np.c_[self.fixed_bands, gas_share, np.full(4, np.log(GAS_LAG_DAYS))])

    def fingerprint(self):
        """Identify the exact inputs, including PSF fractions and targeting contrasts."""
        digest = hashlib.sha256()
        for item in fields(self):
            val = getattr(self, item.name)
            kind = (
                "<i8"
                if item.name in ("object_id", "band", "survey", "removed")
                else "<f8"
            )
            arr = np.asarray(val, dtype=kind)
            digest.update(f"{item.name}:{arr.shape}:".encode())
            digest.update(arr.tobytes())
        return digest.hexdigest()

    def clean(self):
        """Apply once after the field and colour tests. Never alter the target statistic."""
        if self.removed:
            return self
        drop = isolated_excursion(
            self.time * (1 + self.redshift),
            self.band,
            self.survey,
            self.flux,
            self.error,
            np.any(self.contrasts > 0, axis=1),
        )
        if not drop.any():
            return self
        fields = vars(self).copy()
        for key in (
            "time",
            "band",
            "survey",
            "flux",
            "error",
            "jitter",
            "calibration",
            "contrasts",
            "extra_variance",
        ):
            fields[key] = fields[key][~drop]
        # Renormalize the original comparison mean, including direct overlap.
        for j in np.flatnonzero(np.any(self.contrasts[drop] != 0, axis=0)):
            w = fields["contrasts"][:, j]
            target = (w > 0).astype(float)
            weights = target - w
            if target.sum() != 1 or (weights < 0).any() or weights.sum() <= 0:
                raise ValueError(
                    "invalid reference measurements for targeting contrast"
                )
            w[:] = target - weights / weights.sum()
        fields["removed"] = int(drop.sum())
        return Design(**fields)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if str(data["schema"]) != "qvc.total-psf.ugri.v1":
                raise ValueError(
                    "expected signed total PSF light curve, including steady light"
                )
            kw = {k: data[k] for k in cls.__annotations__ if k in data}
        for k in ("redshift", "object_id", "removed"):
            if k in kw:
                kw[k] = kw[k].item()
        return cls(**kw)

    def save(self, path):
        np.savez_compressed(path, schema="qvc.total-psf.ugri.v1", **vars(self))
