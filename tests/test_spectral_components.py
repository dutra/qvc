"""Synthetic checks for optical Fe II luminosities from catalog medians."""

import numpy as np
import pandas as pd
import pytest

from qvc.hubble import spectral_components as components


@pytest.mark.parametrize("split_templates", [False, True], ids=["single", "optical-and-uv"])
def test_optical_feii_normalization(monkeypatch, split_templates):
    distance_m = 1.0e25
    monkeypatch.setattr(components, "_luminosity_distance_m", lambda z: np.full_like(z, distance_m))
    frame = pd.DataFrame(1.0, index=range(3), columns=components.LUMINOSITY_INPUTS)
    frame["z"] = 0.5
    frame["spectral_feature_amplitude_scale"] = 10.0
    frame["spectral_feii_norm"] = 2.0
    optical_mjy = np.full(len(frame), 0.2)
    if split_templates:
        frame["spectral_feii_log_op_over_uv"] = np.log([0.5, 1.0, 3.0])
        optical_mjy = np.array([0.1, 0.2, 0.6])

    components.add_component_luminosities(frame)

    observed_hz = 2.99792458e18 / (4575.0 * 1.5)
    expected_w = 4 * np.pi * distance_m**2 * observed_hz * optical_mjy * 0.2759e-29
    np.testing.assert_allclose(frame["log_L_feii_4575"], np.log10(expected_w), rtol=0, atol=1e-12)
