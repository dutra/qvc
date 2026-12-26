"""Exercise the companion figures using generated counts and amplitudes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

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
    monkeypatch.setenv("QVC_TWO_DRW_BAND_TABLE", str(tmp_path / "absent.csv"))
    with pytest.warns(UserWarning) as logged:
        paper_diagnostics.write_hubble_diagnostics(sample, tmp_path, (model,))
    assert any("Wavelength diagnostic unavailable" in str(w.message) for w in logged)
    assert any("BLR diagnostics unavailable" in str(w.message) for w in logged)
    products = sorted(p.name for p in (tmp_path / "diagnostics").iterdir())
    assert products == [
        "completeness_vs_magnitude_redshift.pdf",
        "completeness_vs_magnitude_redshift.png",
        "variability_amplitude_ratios.pdf",
        "variability_amplitude_ratios.png",
    ]


def _groups():
    """Generate different constraints for lags and responsivities in each group."""
    from qvc.hubble.blr_diagnostics import GROUPS

    pieces = []
    for j, group in enumerate(GROUPS):
        i = np.arange(31)
        x = 44.0 + 0.05 * i
        t = pd.DataFrame(
            {
                "oid": i,
                "z": 0.5 + 0.04 * i,
                "group": group,
                "plate": i // 2,
                "log_l2500": x,
                "numerical_pass": i != 0,
            }
        )
        for name, middle, good in [("lag_d", 60.0, i % 2 == j % 2), ("eta", 0.6, i % 2 != j % 2)]:
            t[name + "_eligible"] = i != 3
            t[name + "_q50"] = middle * 10 ** (0.2 * (x - 44))
            t[name + "_prior_sd_dex"] = 0.25
            t[name + "_posterior_sd_dex"] = np.where(good, 0.20, 0.24)
            for label, offset in zip(("16", "50", "84"), (-0.25, 0.0, 0.25), strict=True):
                t[name + "_prior_q" + label] = middle * 10**offset
        pieces.append(t)
    return pd.concat(pieces, ignore_index=True)


def test_blr_selection_is_parameter_and_group_specific():
    from qvc.hubble.blr_diagnostics import prepare

    frame = _groups()
    t = prepare(frame)
    assert not (t.lag_d_highlight & t.eta_highlight).any()
    assert not t.loc[t.oid.isin([0, 3]), ["lag_d_highlight", "eta_highlight"]].any().any()
    assert t.loc[t.oid == 2, "lag_d_highlight"].tolist() == [True, False] * 3
    with pytest.raises(ValueError, match="one BLR measurement"):
        prepare(pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="Invalid prior"):
        prepare(frame.assign(eta_prior_sd_dex=0))


def test_blr_hubble_outputs_follow_matched_ids(tmp_path, monkeypatch):
    from qvc.hubble import blr_diagnostics

    t = _groups()
    t.to_csv(tmp_path / "two_drw_groups.csv", index=False)
    sample = t.loc[t.oid < 30, ["oid", "z"]].drop_duplicates().rename(columns={"oid": "object_id"})
    monkeypatch.delenv("QVC_TWO_DRW_BAND_TABLE", raising=False)
    monkeypatch.setattr(subtraction_test, "read_amplitudes", lambda _: (None, {}))
    monkeypatch.setattr(paper_diagnostics, "plot_amplitude_ratios", lambda *args: None)
    with pytest.warns(UserWarning):
        paper_diagnostics.write_hubble_diagnostics(sample, tmp_path, None)
    out = tmp_path / "diagnostics"
    for parameter in ["lag", "responsivity"]:
        for coordinate in ["luminosity", "redshift"]:
            for ext in ["png", "pdf"]:
                assert (out / f"blr_{parameter}_vs_{coordinate}.{ext}").stat().st_size > 0
    assert (out / "blr_individual.pdf").is_file()
    fit = pd.read_csv(out / "blr_fitted_lines.csv")
    assert len(fit) == 4 * len(blr_diagnostics.GROUPS)
    assert fit.eligible.eq(28).all()
    assert fit.highlighted.eq(14).all() and fit.both.eq(0).all()
    np.testing.assert_allclose(fit.loc[fit.axis == "L", "beta"], 0.2)
    with pytest.raises(ValueError, match="Redshifts disagree"):
        paper_diagnostics._write_blr_diagnostics(sample.assign(z=1.4), tmp_path)
