import numpy as np
import pandas as pd
import pytest

from qvc.light_curve import multiband_generate_lc


@pytest.mark.parametrize("half_window_days", [0.0, -1.0, float("nan")])
def test_concat_light_curves_rejects_invalid_outlier_half_window(half_window_days):
    with pytest.raises(ValueError, match="outlier_half_window_days must be positive"):
        multiband_generate_lc.concat_light_curves(
            outlier_half_window_days=half_window_days
        )


def test_concat_light_curves_tolerates_missing_seeing_sidecars(monkeypatch):
    frames = {
        "Catalog.parquet": pd.DataFrame(columns=["idx", "objectId"]),
        "dr16s82_sdssLCRaw.parquet": pd.DataFrame(columns=["objectId", "mjd"]),
        "dr16s82_ps1LCRaw.parquet": pd.DataFrame(),
        "dr16s82_ZuberLCRaw.parquet": pd.DataFrame(),
    }

    def fake_resolve(path):
        if path in multiband_generate_lc.SEEING_SIDECARS.values():
            raise FileNotFoundError(path)
        return path

    def fake_read_parquet(path):
        name = str(path).rsplit("/", 1)[-1]
        return frames[name].copy()

    monkeypatch.setattr(multiband_generate_lc, "resolve_qvc_data_path", fake_resolve)
    monkeypatch.setattr(multiband_generate_lc.pd, "read_parquet", fake_read_parquet)

    assert multiband_generate_lc.concat_light_curves(filter_object_ids=[]) == []


def _synthetic_survey_frames(with_extra_columns):
    rng = np.random.default_rng(7)
    catalog = pd.DataFrame(
        {
            "idx": [0, 1],
            "objectId": ["100", "200"],
            "ps1objID": [5001.0, np.nan],
            **{f"sdss_{b}_qg": [20.1, 20.4] for b in "griz"},
            **{f"ps1_{b}_qg": [20.0, 20.5] for b in "griz"},
        }
    )
    sdss_rows, ps1_rows, ztf_rows = [], [], []
    for object_id in ("100", "200"):
        for filter_id in range(5):
            for k in range(6):
                sdss_rows.append(
                    (object_id, 51000.0 + 40.0 * k + filter_id, 20.0 + 0.1 * rng.standard_normal(), filter_id, 0.05)
                )
    for filter_id in (1, 2, 3, 4):
        for k in range(5):
            ps1_rows.append((5001, 900 + 10 * filter_id + k, filter_id, 55000.0 + 30.0 * k, 20.0 + 0.1 * rng.standard_normal(), 0.04))
    for filter_id in (1, 2, 3):
        for k in range(5):
            ztf_rows.append((5001, 58300.0 + 20.0 * k + filter_id, 20.0 + 0.1 * rng.standard_normal(), 0.06, filter_id, 400, 7))
    sdss = pd.DataFrame(sdss_rows, columns=["objectId", "mjd", "psMag", "filterID", "psMagErr_p3"])
    ps1 = pd.DataFrame(ps1_rows, columns=["ps1objID", "detectID", "filterID", "obsTime", "psfMag", "psfMagErr_p3"])
    ztf = pd.DataFrame(ztf_rows, columns=["ps1objID", "mjd", "mag", "magerr_p3", "filterID", "fieldid", "rcidin"])
    if with_extra_columns:
        # columns added by calibrated releases, including ones that collide with the catalog merge
        for frame, ids in ((sdss, sdss["objectId"]), (ps1, ["100"] * len(ps1)), (ztf, ["100"] * len(ztf))):
            frame["object_id"] = list(ids)
            frame["band"] = "x"
            frame["zp_level"] = 1
            frame["loo_level"] = 2
            frame["qual_flag"] = 0
            frame["zp_chi2_unit"] = 1.5
        ps1["sdss_g_qg"] = -99.0
    return {
        "Catalog.parquet": catalog,
        "dr16s82_sdssLCRaw.parquet": sdss,
        "dr16s82_ps1LCRaw.parquet": ps1,
        "dr16s82_ZuberLCRaw.parquet": ztf,
    }


def _load_synthetic(monkeypatch, frames, **kwargs):
    def fake_resolve(path):
        if path in multiband_generate_lc.SEEING_SIDECARS.values():
            raise FileNotFoundError(path)
        return path

    def fake_read_parquet(path, filters=None):
        frame = frames[str(path).rsplit("/", 1)[-1]].copy()
        if filters:
            (column, _op, values), = filters
            frame = frame[frame[column].isin(values)]
        return frame

    monkeypatch.setattr(multiband_generate_lc, "resolve_qvc_data_path", fake_resolve)
    monkeypatch.setattr(multiband_generate_lc.pd, "read_parquet", fake_read_parquet)
    return multiband_generate_lc.concat_light_curves(**kwargs)


def _assert_same_light_curves(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert list(a) == list(b)
        for key in a:
            if isinstance(a[key], dict):
                assert list(a[key]) == list(b[key])
                for band in a[key]:
                    np.testing.assert_array_equal(np.asarray(a[key][band]), np.asarray(b[key][band]))
            else:
                np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))


@pytest.mark.parametrize("filter_object_ids", [None, ["100", "200"]])
def test_concat_light_curves_ignores_extra_survey_columns(monkeypatch, filter_object_ids):
    plain = _load_synthetic(
        monkeypatch, _synthetic_survey_frames(False), filter_object_ids=filter_object_ids
    )
    extra = _load_synthetic(
        monkeypatch, _synthetic_survey_frames(True), filter_object_ids=filter_object_ids
    )
    assert [obj["object_id"] for obj in plain] == ["100", "200"]
    assert {"sdss", "ps1", "ztf"} <= set(np.concatenate(list(plain[0]["surveys"].values())))
    _assert_same_light_curves(plain, extra)
