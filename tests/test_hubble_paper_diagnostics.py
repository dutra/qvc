"""Exercise the companion figures using generated counts and amplitudes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from qvc.hubble import paper_diagnostics, subtraction_test


def test_write_hubble_diagnostics(tmp_path, monkeypatch):
    ids = [str(i) for i in range(20)]
    sample = pd.DataFrame({"object_id": ids, "z": 0.66})
    amplitudes = pd.DataFrame(
        [(oid, band, -0.8 + 0.05 * i, 0.02) for oid in ids for i, band in enumerate("ugri")],
        columns=["object_id", "band", "amp", "relnoise"],
    )
    for i, band in enumerate("ugri"):
        sample[f"log_sigma_total_rms_band_{band}"] = -0.85 + 0.045 * i
    monkeypatch.setattr(subtraction_test, "read_amplitudes", lambda _: (amplitudes, {}))
    edges = np.arange(6.0)
    parent = np.full((5, 5), 20.0)
    observed = np.outer(np.arange(1.0, 6.0), np.arange(1.0, 6.0))
    model = SimpleNamespace(paper_count_grid=(18 + edges, edges, observed, parent))
    paper_diagnostics.write_hubble_diagnostics(sample, tmp_path, (model,))
    products = sorted(p.name for p in (tmp_path / "diagnostics").iterdir())
    assert products == [
        "completeness_vs_magnitude_redshift.pdf",
        "completeness_vs_magnitude_redshift.png",
        "variability_amplitude_ratios.pdf",
        "variability_amplitude_ratios.png",
    ]
