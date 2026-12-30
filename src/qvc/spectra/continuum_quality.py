"""Screen the fitted AGN continuum at rest-frame 2500 Å for the Hubble sample."""
from dataclasses import dataclass

import numpy as np


M2500_MIN = 15.0
M2500_MAX = 27.0


@dataclass(frozen=True)
class MagnitudeQuality:
    """Per-AGN failure flags. Missing or nonfinite estimates fail."""

    bad_attenuated: np.ndarray

    @property
    def passed(self):
        return ~self.bad_attenuated


def magnitude_quality(table):
    """Select on the fitted attenuated apparent AB magnitude, endpoints included.

    Read the stored summary directly. Its median need not equal the sum of
    the median intrinsic magnitude and the median attenuation.
    """
    column = "m_2500_attenuated_model"
    values = np.ma.asarray(table[column], dtype=float).filled(np.nan)
    if values.ndim != 1:
        raise ValueError(f"{column} must contain one value per AGN")
    bad = ~np.isfinite(values) | (values < M2500_MIN) | (values > M2500_MAX)
    return MagnitudeQuality(bad_attenuated=bad)
