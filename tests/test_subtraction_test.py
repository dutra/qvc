"""Flat-or-tilted subtraction test: estimator on a synthetic sample, file readers, never-fail hook, CLI flags,
and a regression test against the reference figure (skipped when its data are absent)."""
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from qvc.hubble import subtraction_test as st

R_TRUE = 0.5
GRAD = dict(u=1.0, g=0.5, r=0.0, i=-0.3)   # how the line fraction and the nuisance change with z, per band


def synthetic(n=2000, seed=0, first_noise=0.6, second_noise=0.3, outlier_frac=0.03, same_model=False,
              line_trend=2.0, nuisance=1.0):
    """Light curves subtracted with the right responsivity (R_TRUE) but with a noisy spectral fit.

    * The amplitude follows the true kept flux f_cont + R_TRUE (f_AGN - f_cont), times a continuum law with a
      strong redshift-dependent colour; the line fraction also changes with redshift, differently per band, so
      without the fixed-redshift comparison (cells of band pair and z) the slope is biased.
    * The run's kept fraction and x come from a noisy first fit (errors of 60% in D), so its errors enter both
      axes: the plain regression is biased, the instrumental variable (independent second fit) is not.
    * A few per cent of bands, more often where lines are strong, have grossly wrong amplitudes; trimming and the
      robust weights keep them from inflating the error.
    """
    rng = np.random.default_rng(seed)
    ids = np.array([str(1000 + i) for i in range(n)])
    z = rng.uniform(0.45, 2.0, n)
    lc = {"object_id": ids, "z": z, "fit_ok": np.ones(n, bool)}
    amps, second = [], {"object_id": ids}
    for b in st.BANDS:
        lam = st.LAM_EFF[b] / (1 + z)
        host = rng.uniform(0.0, 0.1, n)
        line = rng.uniform(0.05, 0.45, n) * np.exp(line_trend * GRAD[b] * (z - 1.2))
        cont = (1 - host) / (1 + line)
        agn = 1 - host
        d_true = np.log10(agn / cont)
        cont1 = agn / 10 ** (d_true * (1 + rng.normal(0, first_noise, n)))
        cont2 = cont1 if same_model else agn / 10 ** (d_true * (1 + rng.normal(0, second_noise, n)))
        keep_true = cont + R_TRUE * (agn - cont)
        keep_run = cont1 + R_TRUE * (agn - cont1)
        log_a = -1.0 + 0.3 * np.log10(lam / 3000.0) + nuisance * GRAD[b] * (z - 1.2)
        amp = log_a + np.log10(keep_true) + rng.normal(0, 0.03, n)
        bad = rng.uniform(size=n) < outlier_frac * line / line.mean()
        amp = amp + bad * rng.uniform(0.4, 1.0, n) * (1 if b in "gi" else -1)
        nv = 1e-4
        amps.append(pd.DataFrame({"object_id": ids, "band": b, "Fbar": 1.0, "var_obs": 10 ** (2 * amp) + nv,
                                  "nv_cal": nv}))
        lc[f"psf_agn_fraction_lc_posterior_{b}"] = keep_run
        lc[f"f_AGN_psf_{b}"] = agn
        lc[f"f_cont_psf_{b}"] = cont1
        second[f"f_AGN_{b}"] = agn
        second[f"f_cont_{b}"] = cont2
    return lc, pd.concat(amps, ignore_index=True), pd.DataFrame(second)


def write_inputs(tmp_path, drop=(), **kw):
    lc, amps, second = synthetic(**kw)
    lc_path = tmp_path / "lc.h5"
    with h5py.File(lc_path, "w") as h:
        for k, v in lc.items():
            if k in drop:
                continue
            h[k] = v.astype("S") if v.dtype.kind == "U" else v
        h["psf_fraction"] = np.array([b"continuum"] * len(lc["z"]))
    amps_path, second_path = tmp_path / "amps.parquet", tmp_path / "second.parquet"
    amps.to_parquet(amps_path)
    second.assign(spec_src="new").to_parquet(second_path)
    return lc_path, amps_path, second_path


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synthetic")
    lc_path, amps_path, second_path = write_inputs(tmp)
    logs = []
    res = st.run_diagnostic(lc_path, tmp / "diag", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            log=logs.append)
    assert res is not None, logs
    return res, tmp, logs


def test_right_subtraction_is_flat(result):
    res, _, _ = result
    P = res["panels"]["run"]
    assert abs(P["slope"]) < 0.08, P          # plain regression, no or coarse z cells give > +0.1
    assert P["flat"] is True and P["verdict"].startswith("flat within")
    assert P["err"] < 0.04, P                 # without trimming and robust weights the error is ~0.065
    assert res["kept_line_share_median"] == pytest.approx(R_TRUE, abs=0.02)
    assert res["same_model"] is False


def test_limits_are_tilted_with_the_right_words(result):
    res, _, _ = result
    c, d = res["lines_constant_limit"], res["panels"]["disc"]
    assert set(res["panels"]) == {"run", "disc"} and "bins" not in c
    assert 0.45 < c["slope"] < 0.65 and c["flat"] is False and c["verdict"] == "tilted: too much removed"
    assert -0.55 < d["slope"] < -0.35 and d["flat"] is False and d["verdict"] == "tilted: too little removed"


def test_outputs_and_log(result):
    res, tmp, logs = result
    pdf = tmp / "diag" / "subtraction_test_flat_or_tilted_postcut.pdf"
    assert pdf.stat().st_size > 1000
    saved = json.loads((tmp / "diag" / "subtraction_test_flat_or_tilted_postcut.json").read_text())
    assert saved["panels"]["run"]["slope"] == pytest.approx(res["panels"]["run"]["slope"])
    assert len(saved["panels"]["run"]["bins"]["x"]) == st.N_BINS
    for key in ("light_curve_file", "amplitudes_file", "second_fit"):
        rec = saved[key]
        assert len(rec["sha256"]) == 64 and rec["size_bytes"] > 0 and rec["mtime"]
    assert saved["second_fit"]["spec_src"] == "new"
    assert any("this run (psf fraction: continuum; fit without component echoes; line light kept: 50%): slope" in line and "flat within" in line for line in logs)
    assert not any("lines constant" in line or "style file" in line for line in logs)   # no extra style requested


def test_object_selection_and_hdf5_second_fit(tmp_path):
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=800)
    sec = pd.read_parquet(second_path)
    h5_path = tmp_path / "second.h5"
    with h5py.File(h5_path, "w") as h:
        g = h.create_group("catalog")
        g["object_id"] = sec.object_id.to_numpy().astype("S")
        for b in st.BANDS:
            g[f"f_AGN_psf_{b}"] = sec[f"f_AGN_{b}"].to_numpy()
            g[f"f_cont_psf_{b}"] = sec[f"f_cont_{b}"].to_numpy()
    ids = [str(1000 + i) for i in range(0, 800, 2)]
    res = st.run_diagnostic(lc_path, tmp_path / "d", ids, amplitudes=amps_path, second_fit=h5_path, log=lambda s: None)
    assert res is not None
    assert res["n_quasars"] <= 400 and res["second_fit"]["spec_src"] is None
    logs = []
    assert st.run_diagnostic(lc_path, tmp_path / "e", amplitudes=amps_path, second_fit=f"{h5_path}#new",
                             log=logs.append) is None
    assert "applies only to parquet" in logs[0]


@pytest.mark.parametrize("how", ["identical_fractions", "light_curve_file"])
def test_same_model_is_not_tested(tmp_path, how):
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=800, same_model=(how == "identical_fractions"))
    second = f"{second_path}#new" if how == "identical_fractions" else lc_path
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "d", amplitudes=amps_path, second_fit=second, log=logs.append)
    assert res is not None and res["same_model"] is True
    for P in list(res["panels"].values()) + [res["lines_constant_limit"]]:
        assert P["flat"] is None and P["verdict"] == st.NOT_TESTED
        assert P["slope_kind"].startswith("uncorrected")
    saved = json.loads((tmp_path / "d" / "subtraction_test_flat_or_tilted_postcut.json").read_text())
    assert saved["panels"]["run"]["flat"] is None and saved["panels"]["run"]["verdict"] == st.NOT_TESTED
    line = [s for s in logs if "this run" in s][0].split(" -> ")[0]
    assert "uncorrected slope" in line and st.NOT_TESTED in line and "tilted" not in line and "flat within" not in line


@pytest.mark.parametrize("case", ["no_amplitudes", "no_second_fit", "no_fractions", "too_few", "bad_source"])
def test_missing_inputs_warn_and_return_none(tmp_path, case):
    drop = tuple(f"f_cont_psf_{b}" for b in st.BANDS) if case == "no_fractions" else ()
    lc_path, amps_path, second_path = write_inputs(tmp_path, drop=drop, n=400)
    kw = dict(amplitudes=amps_path, second_fit=f"{second_path}#new")
    ids = None
    if case == "no_amplitudes":
        kw["amplitudes"] = tmp_path / "missing.parquet"
    elif case == "no_second_fit":
        kw["second_fit"] = tmp_path / "missing.parquet"
    elif case == "too_few":
        ids = ["1000", "1001", "1002"]
    elif case == "bad_source":
        kw["second_fit"] = f"{second_path}#nosuchsource"
    logs = []
    assert st.run_diagnostic(lc_path, tmp_path / "out", ids, log=logs.append, **kw) is None
    assert len(logs) == 1 and "WARNING: skipped" in logs[0] and "not affected" in logs[0]
    assert not (tmp_path / "out" / "subtraction_test_flat_or_tilted_postcut.pdf").exists()


def test_unexpected_error_is_caught(tmp_path):
    bad = tmp_path / "lc.h5"
    bad.write_text("not an hdf5 file")
    logs = []
    assert st.run_diagnostic(bad, tmp_path / "out", log=logs.append) is None
    assert "WARNING: skipped after an error" in logs[0]


def test_default_tables_resolve_from_the_data_directory(tmp_path, monkeypatch):
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=600)
    data = tmp_path / "datadir" / "subtraction_test"
    data.mkdir(parents=True)
    os.replace(amps_path, data / Path(st.DEFAULT_AMPLITUDES).name)
    os.replace(second_path, data / Path(st.DEFAULT_SECOND_FIT.split("#")[0]).name)
    monkeypatch.setenv("QVC_DATA_DIR", str(tmp_path / "datadir"))
    monkeypatch.chdir(tmp_path)
    res = st.run_diagnostic(lc_path, tmp_path / "d", log=lambda s: None)
    assert res is not None
    assert Path(res["amplitudes_file"]["path"]).parent == data.resolve()
    assert Path(res["second_fit"]["path"]).parent == data.resolve() and res["second_fit"]["spec_src"] == "new"


# ------------------------------------------------------------------ continuum source of the light-curve file
def _variant_file(tmp_path, variant, n=800, r=0.5):
    """Synthetic light-curve file with components that close (f_cont + f_broad + f_feii + f_bc = f_AGN), then:
    clean | orig (f_cont rewritten to the kept flux, true continuum in armX_f_cont_orig) | rewritten (f_cont and the
    kept fraction = cont + r (AGN - cont), no orig column) | lines_high (normal, f_broad 30% too high)."""
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=n)
    with h5py.File(lc_path, "r+") as h:
        for b in st.BANDS:
            agn, cont = h[f"f_AGN_psf_{b}"][()], h[f"f_cont_psf_{b}"][()]
            other = agn - cont
            h[f"f_broad_psf_{b}"] = (1.3 if variant == "lines_high" else 1.0) * 0.7 * other
            h[f"f_line_psf_{b}"] = h[f"f_broad_psf_{b}"][()] + 0.02
            h[f"f_feii_psf_{b}"] = 0.2 * other
            h[f"f_bc_psf_{b}"] = 0.1 * other
            if variant in ("orig", "rewritten"):
                kept = cont + r * other
                del h[f"f_cont_psf_{b}"], h[f"psf_agn_fraction_lc_posterior_{b}"]
                h[f"f_cont_psf_{b}"] = kept
                h[f"psf_agn_fraction_lc_posterior_{b}"] = kept
                if variant == "orig":
                    h[f"armX_f_cont_orig_psf_{b}"] = cont
    st._CONTINUUM_WARNED.clear()
    return lc_path, amps_path, second_path


@pytest.mark.parametrize("variant,r,source,expect_used,expect_warn,expect_share", [
    ("clean", 0.5, "auto", "stored", False, 0.5),
    ("orig", 0.3, "auto", "orig", False, 0.3),
    ("rewritten", 0.5, "auto", "stored", True, 0.0),
    ("rewritten", 0.07, "auto", "stored", True, 0.0),
    ("lines_high", 0.5, "auto", "stored", True, 0.5),
    ("rewritten", 0.07, "rebuild", "rebuild", False, 0.07),
    ("orig", 0.3, "stored", "stored", True, 0.0),
])
def test_continuum_source_is_explicit_and_warned(tmp_path, variant, r, source, expect_used, expect_warn, expect_share):
    lc_path, amps_path, second_path = _variant_file(tmp_path, variant, r=r)
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "d", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            continuum=source, log=logs.append)
    assert res is not None, logs
    c = res["continuum"]
    assert c["source_requested"] == source and c["source_used"] == expect_used
    assert set(c["closure_stored"]) == set(st.BANDS)
    assert bool(c["warning"]) is expect_warn
    assert res["kept_line_share_median"] == pytest.approx(expect_share, abs=0.01)
    warns = [x for x in logs if "does not close" in x]
    assert len(warns) == (1 if expect_warn else 0)
    if expect_warn:
        assert "first_fit" in warns[0] and "continuum" in warns[0]
        assert all(f"{b} " in warns[0] for b in st.BANDS)
        assert res["reduction"].endswith("(unverified)")
    else:
        assert "unverified" not in res["reduction"]
    saved = json.loads((tmp_path / "d" / "subtraction_test_flat_or_tilted_postcut.json").read_text())
    assert saved["continuum"]["source_used"] == expect_used and saved["reduction"] == res["reduction"]


def test_orig_source_missing_and_first_fit(tmp_path):
    lc_path, amps_path, second_path = _variant_file(tmp_path, "rewritten", r=0.4)
    logs = []
    assert st.run_diagnostic(lc_path, tmp_path / "d", amplitudes=amps_path, second_fit=f"{second_path}#new",
                             continuum="orig", log=logs.append) is None
    assert "orig" in logs[0] and "WARNING: skipped" in logs[0]
    # the first fit (here: the true continuum) replaces the file's fractions; no closure warning
    sec = pd.read_parquet(second_path)
    with h5py.File(lc_path, "r") as h:
        first = pd.DataFrame({"object_id": sec.object_id})
        for b in st.BANDS:
            first[f"f_AGN_{b}"] = h[f"f_AGN_psf_{b}"][()]
            first[f"f_cont_{b}"] = h[f"f_AGN_psf_{b}"][()] - h[f"f_broad_psf_{b}"][()] - h[f"f_feii_psf_{b}"][()] - h[f"f_bc_psf_{b}"][()]
    first.to_parquet(tmp_path / "first.parquet")
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "e", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            first_fit=tmp_path / "first.parquet", log=logs.append)
    assert res is not None and res["continuum"]["source_used"] == "first spectral fit"
    assert not any("does not close" in x for x in logs) and "unverified" not in res["reduction"]
    assert res["kept_line_share_median"] == pytest.approx(0.4, abs=0.01)


# ------------------------------------------------------------------------------------------- component echoes
ECHO_R = dict(feii=0.2, bc=0.8, mgii=0.1, civ=0.9, ciii=0.5, lineother=0.5)   # share-weighted mean = R_TRUE
ECHO_SHARE = dict(feii=0.2, bc=0.2, mgii=0.15, civ=0.15, ciii=0.15, lineother=0.15)
LINE_GROUPS = ("mgii", "civ", "ciii", "lineother")


def write_echo_inputs(tmp_path, n=2000, resp=None, drop=(), normalization="continuum", line_factor=None):
    """The synthetic run refitted with component echoes: the light curves keep only the continuum
    (psf_agn_fraction_lc_posterior_<b> = f_cont) and each component (line groups, Fe II, Balmer continuum) is
    echoed with its own per-object responsivity. The non-continuum light f_AGN - f_cont is split into the
    components with ECHO_SHARE and the responsivities ECHO_R average to R_TRUE, so the kept fraction
    f_cont + sum_c R_c f_c equals the one of the plain synthetic run (where the noisy first fit gives
    f_cont > f_AGN, the components are negative and, as in the light-curve fit, count as zero).
    ``line_factor`` ({band: log10 factor}, default 0 in every band) is written as delta_log_amp_line_<b> and scales
    the line echoes; the light-curve summaries of echo fits always store it."""
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=n)
    resp = dict(ECHO_R, **(resp or {}))
    line_factor = line_factor or {b: 0.0 for b in st.BANDS}
    with h5py.File(lc_path, "a") as h:
        m = len(h["z"])
        expect = {}
        for b in st.BANDS:
            cont = h[f"f_cont_psf_{b}"][()]
            rest = np.clip(h[f"f_AGN_psf_{b}"][()] - cont, 0, None)
            scale = {c: 10.0 ** line_factor[b] if c in LINE_GROUPS else 1.0 for c in ECHO_SHARE}
            expect[b] = cont + sum(resp[c] * ECHO_SHARE[c] * rest * scale[c] for c in ECHO_SHARE)
            h[f"psf_agn_fraction_lc_posterior_{b}"][...] = cont
            for c in ECHO_SHARE:
                if c in LINE_GROUPS:
                    group = "other_broad" if c == "lineother" else c
                    h[f"f_broad_{group}_psf_{b}"] = ECHO_SHARE[c] * rest
                    # Narrow contamination confined to Mg II biases a split based on total lines.
                    h[f"f_{c}_psf_{b}"] = (1.8 if c == "mgii" else 1.) * ECHO_SHARE[c] * rest
                else:
                    h[f"f_{c}_psf_{b}"] = ECHO_SHARE[c] * (h[f"f_AGN_psf_{b}"][()] - cont)
            h[f"f_broad_psf_{b}"] = sum(ECHO_SHARE[g] for g in LINE_GROUPS) * rest
            h[f"f_line_psf_{b}"] = 1.2 * h[f"f_broad_psf_{b}"][()]
            h[f"delta_log_amp_line_{b}"] = np.full(m, line_factor[b])
        for c in ECHO_SHARE:
            name = c if c in st.ECHO_SHARED else f"line_{c}"
            h[f"resp_{name}"] = np.full(m, resp[c], float)
            h[f"resp_{name}_err"] = np.full(m, 0.1)
        h["component_echo"] = np.array([normalization.encode()] * m)
        for k in drop:
            del h[k]
    return lc_path, amps_path, second_path, expect


def kept(T, b):
    return T[T.band == b].f_keep.to_numpy()


@pytest.mark.parametrize("column", ["f_broad_psf_g", "f_broad_mgii_psf_g", "f_broad_other_broad_psf_g"])
def test_no_steady_line_fallback_in_echo_diagnostic(tmp_path, column):
    path, *_ = write_echo_inputs(tmp_path, drop=(column,))
    with pytest.raises(st.MissingInput, match=column):
        st.read_light_curve_fractions(path)


def test_inconsistent_native_broad_echo_fractions(tmp_path):
    path, *_ = write_echo_inputs(tmp_path)
    with h5py.File(path, "a") as h:
        h["f_broad_civ_psf_g"][...] += 0.01
    with pytest.raises(st.MissingInput, match="sum to f_broad_psf_g"):
        st.read_light_curve_fractions(path)


def test_component_echo_kept_fraction(tmp_path):
    lc_path, amps_path, second_path, expect = write_echo_inputs(tmp_path)
    T, info = st.read_light_curve_fractions(lc_path)
    for b in st.BANDS:
        np.testing.assert_allclose(kept(T, b), expect[b], rtol=1e-12)
    assert info["component_echo"]["warnings"] == [] and info["component_echo"]["bands_without_line_factor"] == []
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "diag", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            log=logs.append)
    assert res is not None, logs
    assert res["kept_line_share_median"] == pytest.approx(R_TRUE, abs=1e-9)
    run, const = res["panels"]["run"], res["lines_constant_limit"]
    assert abs(run["slope"]) < 0.08 and run["flat"] is True, run      # as the plain run with the right R
    assert const["slope"] > 0.45 and const["flat"] is False             # the lines-constant limit stays tilted
    assert any("line light kept: 50%" in line for line in logs)


def test_component_echo_line_band_factor(tmp_path):
    factor = dict(u=0.1, g=-0.2, r=0.0, i=0.3)       # log10, as the light-curve summaries store it
    lc_path, _, _, expect = write_echo_inputs(tmp_path, n=300, line_factor=factor)
    T, info = st.read_light_curve_fractions(lc_path)
    assert info["component_echo"]["line_band_factor"] == "10**delta_log_amp_line_<b>"
    for b in st.BANDS:
        np.testing.assert_allclose(kept(T, b), expect[b], rtol=1e-12)


def test_component_echo_log_responsivity(tmp_path):
    lc_path, _, _, expect = write_echo_inputs(tmp_path, n=300)
    with h5py.File(lc_path, "a") as h:      # log-prior fits store log_resp_<c> only, in base 10 like every log_ key
        for c in st.ECHO_SHARED:
            h[f"log_resp_{c}"] = np.log10(h[f"resp_{c}"][()])
            del h[f"resp_{c}"]
    T, _ = st.read_light_curve_fractions(lc_path)
    for b in st.BANDS:
        np.testing.assert_allclose(kept(T, b), expect[b], rtol=1e-12)


def test_no_echo_kept_fraction_unchanged(tmp_path):
    lc, _, _ = synthetic(n=300)
    lc_path, _, _ = write_inputs(tmp_path, n=300)
    with h5py.File(lc_path, "a") as h:
        assert st.add_component_echo(h, set(h.keys()), {}) is None
        h["component_echo"] = np.array([b"none"] * 300)
        assert st.add_component_echo(h, set(h.keys()), {}) is None
    T, info = st.read_light_curve_fractions(lc_path)
    assert info["component_echo"] is None
    for b in st.BANDS:
        np.testing.assert_array_equal(kept(T, b), lc[f"psf_agn_fraction_lc_posterior_{b}"])


def test_component_echo_row_level_problems(tmp_path):
    """A non-finite responsivity drops only that object's bands (counted and logged); an empty component_echo
    entry (merged catalogs) counts as echoes when the file holds responsivities, so an object with an empty entry
    and no finite responsivity is left out, never read as keeping no line light; kept > f_AGN is warned about."""
    lc_path, amps_path, second_path, expect = write_echo_inputs(tmp_path)
    with h5py.File(lc_path, "a") as h:
        r = h["resp_line_civ"][()]
        r[:5] = np.nan
        h["resp_line_civ"][...] = r
        ce = h["component_echo"][()]
        ce[5:10] = b""                              # empty, but finite responsivities: echoes
        ce[10:15] = b""                             # empty and no finite responsivity: not readable, left out
        h["component_echo"][...] = ce
        for c in ("resp_feii", "resp_bc") + tuple(f"resp_line_{g}" for g in LINE_GROUPS):
            v = h[c][()]
            v[10:15] = np.nan
            h[c][...] = v
        h["resp_bc"][20] = 50.0                     # makes the kept fraction exceed f_AGN
    T, info = st.read_light_curve_fractions(lc_path)
    rec = info["component_echo"]
    assert rec["n_values_dropped"] == 10 * len(st.BANDS)
    assert rec["n_above_f_agn"] >= 1 and len(rec["warnings"]) == 2
    for b in st.BANDS:
        k = kept(T, b)
        assert np.isnan(k[:5]).all()
        np.testing.assert_allclose(k[5:10], expect[b][5:10], rtol=1e-12)
        assert np.isnan(k[10:15]).all()
        np.testing.assert_allclose(k[21:], expect[b][21:], rtol=1e-12)
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "diag", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            log=logs.append)
    assert res is not None, logs
    assert any("not finite" in line and "left out" in line for line in logs)
    assert any("above f_AGN" in line for line in logs)


@pytest.mark.parametrize("case", ["no_resp", "no_fraction", "all_nonfinite", "agn_normalization", "no_line_factor",
                                  "empty_entries_all_nonfinite", "no_entry_column_all_nonfinite"])
def test_component_echo_without_responsivities_is_not_computable(tmp_path, case):
    drop = {"no_resp": ("resp_feii",), "no_fraction": ("f_bc_psf_g",),
            "no_line_factor": tuple(f"delta_log_amp_line_{b}" for b in st.BANDS),
            "no_entry_column_all_nonfinite": ("component_echo",)}.get(case, ())
    nonfinite = case in ("all_nonfinite", "empty_entries_all_nonfinite", "no_entry_column_all_nonfinite")
    lc_path, amps_path, second_path, _ = write_echo_inputs(
        tmp_path, n=300, drop=drop,
        resp={c: np.nan for c in ECHO_SHARE} if nonfinite and case != "all_nonfinite" else
        (dict(civ=np.nan) if case == "all_nonfinite" else None),
        normalization={"agn_normalization": "agn", "empty_entries_all_nonfinite": ""}.get(case, "continuum"))
    with pytest.raises(st.MissingInput, match="not computable"):
        st.read_light_curve_fractions(lc_path)
    logs = []
    assert st.run_diagnostic(lc_path, tmp_path / "out", amplitudes=amps_path, second_fit=f"{second_path}#new",
                             log=logs.append) is None
    assert len(logs) == 1 and "not computable" in logs[0] and "kept: 0%" not in logs[0]


def test_component_echo_some_bands_without_line_factor(tmp_path):
    """Line factors missing in some bands: those bands are left out for the objects with echoes, with a warning
    naming the bands; the other bands are unchanged."""
    lc_path, amps_path, second_path, expect = write_echo_inputs(tmp_path, drop=("delta_log_amp_line_u",
                                                                                "delta_log_amp_line_i"))
    T, info = st.read_light_curve_fractions(lc_path)
    rec = info["component_echo"]
    assert rec["bands_without_line_factor"] == ["u", "i"]
    assert any("band(s) u, i" in w for w in rec["warnings"])
    for b in st.BANDS:
        if b in ("u", "i"):
            assert np.isnan(kept(T, b)).all()
        else:
            np.testing.assert_allclose(kept(T, b), expect[b], rtol=1e-12)
    logs = []
    st.run_diagnostic(lc_path, tmp_path / "diag", amplitudes=amps_path, second_fit=f"{second_path}#new",
                      log=logs.append)
    assert any("band(s) u, i" in line and "WARNING" in line for line in logs)


def test_fit_without_echoes_is_labeled(tmp_path):
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=800)
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "d", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            log=logs.append)
    assert res is not None and "fit without component echoes" in res["reduction"]
    (tmp_path / "echo").mkdir()
    lc_path, amps_path, second_path, _ = write_echo_inputs(tmp_path / "echo", n=800)
    res = st.run_diagnostic(lc_path, tmp_path / "e", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            log=logs.append)
    assert res is not None and "without component echoes" not in res["reduction"]


def test_style_file_only_when_given(tmp_path):
    lc_path, amps_path, second_path = write_inputs(tmp_path, n=600)
    logs = []
    res = st.run_diagnostic(lc_path, tmp_path / "d", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            style_path=tmp_path / "no_such.mplstyle", log=logs.append)
    assert res is not None and res["style_file"] is None
    assert sum("style file" in line and "WARNING" in line for line in logs) == 1
    sheet = tmp_path / "s.mplstyle"
    sheet.write_text("font.size: 9\n")
    res = st.run_diagnostic(lc_path, tmp_path / "e", amplitudes=amps_path, second_fit=f"{second_path}#new",
                            style_path=sheet, log=logs.append)
    assert res["style_file"] == str(sheet.resolve())
