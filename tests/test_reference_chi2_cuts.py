"""Only fitted-scale chi-square is selectable. Legacy comparisons remain offline."""

import numpy as np
import pandas as pd
import pytest

from qvc.hubble import chi2_statistic_comparison as comparison
from qvc.hubble import hubble_utils
from qvc.hubble.cuts import AGN_TIER1_FIT_QUALITY_CUTS, resolve_chi2_cut_columns
from qvc.hubble.chi2_statistic_comparison import REFERENCE_CHI2_CUT_COLUMNS
from qvc.spectra.chi2 import CHI2_DEFINITION

from test_hubble_load_plots import _minimal_agn_frame, _patch_load_agn_plotters

STORED = list(REFERENCE_CHI2_CUT_COLUMNS)
SED, SPEC, JOINT = STORED


def _comparison_frame():
    stored = np.array([0.5, 0.9, 1.05, 1.15, 1.3, 2.0, np.nan, 0.8])
    reference = np.array([0.4, 1.2, 0.95, 1.0, 1.05, 1.5, 0.7, np.nan])
    frame = pd.DataFrame({"z": [0.5, 0.8, 1.2, 1.6, 2.1, 2.6, 3.0, 0.7]})
    for cut in STORED:
        frame[cut] = stored
        frame[REFERENCE_CHI2_CUT_COLUMNS[cut]] = reference
    return frame


def test_compare_cut_statistics_counts_and_threshold():
    frame = _comparison_frame()
    rows = comparison.compare_cut_statistics(frame, {cut: 1.1 for cut in STORED})
    assert [row["cut"] for row in rows] == STORED
    row = rows[1]
    stored_pass = np.array([1, 1, 1, 0, 0, 0, 0, 1], dtype=bool)  # NaN fails
    reference_pass = np.array([1, 0, 1, 1, 1, 0, 1, 0], dtype=bool)
    assert row["pass_stored"] == stored_pass.sum() == 4
    assert row["pass_reference"] == reference_pass.sum() == 5
    assert row["pass_both"] == 2
    assert row["only_stored"] == 2
    assert row["only_reference"] == 3
    assert row["n_both_finite"] == 6
    # Among the 6 both-finite rows, 3 pass stored <= 1.1; the 3rd-smallest
    # reference value there is 1.0.
    assert row["matched_reference_threshold"] == pytest.approx(1.0)
    assert -1.0 <= row["spearman"] <= 1.0


def test_matched_threshold_and_spearman_edge_cases():
    assert np.isnan(comparison.matched_reference_threshold([2.0, 3.0], [1.0, 1.0], 1.1))
    assert comparison.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert comparison.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(comparison.spearman([1, 2], [1, 2]))


def test_compare_selection_reports_all_stored_all_reference_and_used():
    frame = _comparison_frame()
    frame["loo_chi2_eff"] = 1.0
    tier1 = [(cut, None, 1.1) for cut in STORED] + [("loo_chi2_eff", None, 1.05)]
    used = [(SED, None, 1.1)] + [(REFERENCE_CHI2_CUT_COLUMNS[c], None, 1.1) for c in (SPEC, JOINT)] + [
        ("loo_chi2_eff", None, 1.05)
    ]
    rows = {row["configuration"]: row for row in comparison.compare_selection(frame, tier1, used)}
    assert rows["all stored"]["kept"] == 4
    assert rows["all reference"]["kept"] == 5
    assert rows["used"]["kept"] == 2
    assert "sed_reduced_chi2_ref" in rows["all reference"]["chi2_columns"]


def test_split_comparison_by_redshift_spectrograph_and_snr():
    frame = _comparison_frame()
    frame["mjd"] = [52000, 56000, 52000, 56000, 52000, 56000, 52000, 56000]
    frame["spectrum_snr_median"] = np.arange(8, dtype=float)
    split = comparison.split_comparison(frame, {c: 1.1 for c in STORED}, snr_column="spectrum_snr_median")
    assert set(split["split"]) == {"all", "redshift", "spectrograph", "spectrum_snr_median tercile"}
    assert set(split.loc[split["split"] == "spectrograph", "group"]) == {"sdss", "boss"}
    assert set(split.loc[split["split"].str.contains("tercile"), "group"]) == {"low", "mid", "high"}
    spec = split[(split["cut"] == SPEC)]
    by_split = spec.groupby("split")["pass_stored"].sum()
    assert by_split["redshift"] == by_split["all"] == by_split["spectrograph"] == 4


def test_comparison_command_writes_tables(tmp_path, capsys):
    import h5py

    frame = _comparison_frame()
    frame["object_id"] = [str(i) for i in range(len(frame))]
    path = tmp_path / "cat.h5"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("catalog")
        for column in frame.columns:
            values = frame[column].to_numpy()
            group.create_dataset(column, data=values.astype("S") if values.dtype == object else values)
    info = tmp_path / "info.csv"
    pd.DataFrame({"object_id": frame["object_id"], "spectrograph": ["sdss", "boss"] * 4}).to_csv(info, index=False)
    out = tmp_path / "out"
    comparison.main([str(path), "--output-dir", str(out), "--info-csv", str(info)])
    printed = capsys.readouterr().out
    assert "stored vs reference" in printed
    assert "No S/N column found" in printed
    table = pd.read_csv(out / "chi2_statistic_comparison.csv")
    assert list(table["cut"]) == STORED
    split = pd.read_csv(out / "chi2_statistic_comparison_by_split.csv")
    assert {"sdss", "boss"} <= set(split["group"])


def test_comparison_command_requires_both_statistics(tmp_path):
    path = tmp_path / "cat.csv"
    pd.DataFrame({"z": [1.0], SPEC: [1.0]}).to_csv(path, index=False)
    with pytest.raises(SystemExit, match="no pair"):
        comparison.main([str(path)])


# --- load_agn_data ------------------------------------------------------------


def _load(tmp_path, monkeypatch, frame, tier="1"):
    source_path = tmp_path / "agn.h5"
    source_path.touch()
    monkeypatch.setattr(
        hubble_utils, "read_quasars_from_hdf5_flat", lambda *_a, **_k: frame.copy()
    )
    monkeypatch.setattr(hubble_utils, "populate_xray", lambda value: value)
    _patch_load_agn_plotters(monkeypatch)
    return hubble_utils.load_agn_data(
        source_path,
        magnitude_convention="dereddened",
        spectra_fit_h5=None,
        cut_tier=tier,
        plot_diagnostics=False,
        plot_path=str(tmp_path / "plots"),
        cut_report_path=tmp_path / "cut_summary.txt",
    )


@pytest.mark.parametrize("tier", ["none", "0"])
def test_archive_without_chi2_cut_remains_readable(tmp_path, monkeypatch, tier):
    frame = _minimal_agn_frame(n=3).drop(columns="chi2_definition")
    selected, _ = _load(tmp_path, monkeypatch, frame, tier=tier)
    assert len(selected) == len(frame)


def test_tier1_uses_only_fitted_statistics(tmp_path, monkeypatch):
    frame = _minimal_agn_frame(n=3)
    frame["object_id"] = ["keep", "high", "missing"]
    frame[SPEC] = [0.7, 2.0, np.nan]
    frame[SPEC + "_ref"] = [2.0, 0.4, 0.2]
    selected, _ = _load(tmp_path, monkeypatch, frame)
    assert list(selected.object_id) == ["keep"]


@pytest.mark.parametrize("marker", [None, "fixed_floor", np.nan])
def test_rejects_uncertified_chi2(marker):
    frame = _comparison_frame()
    if marker is not None:
        frame["chi2_definition"] = marker
    with pytest.raises(ValueError, match="Re-predict"):
        resolve_chi2_cut_columns(frame, AGN_TIER1_FIT_QUALITY_CUTS)
    resolve_chi2_cut_columns(frame, [("loo_chi2_eff", None, 1.0)])


def _spectra_csv(path, ids, *, certified):
    rows = {
        "object_id": ids,
        "fit_ok": [True] * len(ids),
        "fit_backend": ["jaxsedfit_joint"] * len(ids),
        "m_2500_dereddened": [20.0] * len(ids),
        "m_2500_dereddened_err": [0.1] * len(ids),
        "m_2500_attenuated_model": [20.1] * len(ids),
        "m_2500_attenuated_model_err": [0.1] * len(ids),
        "frac_jitter": [0.004] * len(ids),
    }
    for stored in STORED:
        rows[stored] = [1.0] * len(ids)
    if certified:
        rows["chi2_definition"] = [CHI2_DEFINITION] * len(ids)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_mixed_spectra_versions_are_not_dropped_silently(tmp_path):
    new = _spectra_csv(tmp_path / "new.csv", ["a", "b"], certified=True)
    old = _spectra_csv(tmp_path / "old.csv", ["c"], certified=False)
    merged = hubble_utils.populate_spectra_fit(pd.DataFrame({"object_id": ["a", "b", "c"]}), [new, old])
    with pytest.raises(ValueError, match="Re-predict"):
        resolve_chi2_cut_columns(merged, AGN_TIER1_FIT_QUALITY_CUTS)


def test_stale_light_curve_copies_do_not_steer_the_choice(tmp_path, capsys):
    spectra = _spectra_csv(tmp_path / "old_fixed.csv", ["a"], certified=False)
    frame = pd.read_csv(spectra).drop(columns=["frac_jitter"])
    frame.to_csv(spectra, index=False)
    light_curve = pd.DataFrame(
        {
            "object_id": ["a"],
            "chi2_definition": [CHI2_DEFINITION],
            "frac_jitter": [0.01],
        }
    )
    merged = hubble_utils.populate_spectra_fit(light_curve, [spectra])
    assert "chi2_definition" not in merged.columns
    assert "frac_jitter" not in merged.columns
    assert "Dropping spectral fit-quality columns" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Re-predict"):
        resolve_chi2_cut_columns(merged, AGN_TIER1_FIT_QUALITY_CUTS)


def test_joint_definitions_compare_stored_reference_and_mixed():
    frame = pd.DataFrame(
        {
            "joint_reduced_chi2": [1.0, 1.3, 1.1, 2.0],
            "joint_reduced_chi2_ref": [0.9, 1.0, 1.25, 1.5],
            "sed_chi2": [20.0, 30.0, 25.0, 40.0],
            "sed_n_eff": [20.0, 20.0, 20.0, 20.0],
            "spectroscopy_chi2_ref": [80.0, 90.0, 100.0, 160.0],
            "spectroscopy_n_ref": [80.0, 80.0, 80.0, 80.0],
        }
    )
    mixed = comparison.mixed_joint_reduced_chi2(frame)
    np.testing.assert_allclose(mixed, [1.0, 1.2, 1.25, 2.0])
    rows = {r["definition"]: r for r in comparison.compare_joint_definitions(frame, 1.2)}
    assert rows["stored"]["passing"] == 2
    assert rows["reference (fixed-floor SED + reference spectrum)"]["passing"] == 2
    assert rows["stored SED + reference spectrum"]["passing"] == 2
    assert rows["stored"]["spearman_vs_stored"] == pytest.approx(1.0)
    assert comparison.mixed_joint_reduced_chi2(frame.drop(columns=["sed_n_eff"])) is None
