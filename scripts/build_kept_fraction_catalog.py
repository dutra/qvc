#!/usr/bin/env python3
"""Write a spectral catalog whose ``f_cont_psf_<band>`` is the kept (varying) fraction of one line treatment.

The light-curve fitter (``--subtract_psf_constant_flux --psf-fraction continuum --psf-fraction-mode median``)
keeps the fraction ``f_cont_psf_<band>`` of each band's mean flux as varying and subtracts the rest as constant.
This script replaces that column by

    K_b = f_cont' + sum_c R_c * k_c * f_c

where c runs over the broad-line species, Fe II and the Balmer continuum, R_c is the responsivity, k_c the amount
factor applied to the component's fitted share, and f_cont' = max(f_cont - sum_c (k_c - 1) f_c, 0): light added to
or removed from a component is taken from or given to the continuum. Host and narrow lines are constant (R = 0).

Shares come from a merged qvc_spectra_catalog_v3 file. The catalog stores the summed line share per band only, so the
broad-line share f_AGN - f_cont - f_feii - f_bc is split into species by fixed Vanden Berk et al. (2001) composite
ratios weighted by the band transmission at the redshifted line (5000 km/s FWHM), the split used by the band-ratio
campaign (make_band_ratio_plots.line_weights). Where no template line falls in a band, the broad share goes to the
"other UV" species. Line groups and the inside/outside rule are those of the campaign's figure 26
(p2_amounts_and_responsivities_plot.py): a species is "outside the spectrum" when its line centre is below 3700 A or
above 9200 A observed (the Balmer group is classed by H alpha).

Treatments (presets; numbers from the figure-26 fit, log entry 32-K):
  baseline            literature responsivities (broad lines 0.45, C IV / C III] 0.40, Fe II 0.20, Balmer continuum
                      1.0), all amounts x1 (the adopted reduction; equals the F1/L1 kept fractions).
  forced_best_change  amounts limited by the spectra and responsivities +-0.15 (shape chi2_nu 1.70 on 452 quasars):
                      Fe II x2.0; inside: Mg II x1.3, C IV + C III] x0.7, Lya + UV x1.2, Balmer lines x1.0;
                      outside: Mg II x1.0, C IV + C III] x0.5, Lya + UV x0.9, Balmer lines x0.5;
                      responsivities Fe II 0.05, Balmer continuum 0.85, Mg II 0.30, C IV + C III] 0.55,
                      Lya + UV 0.54, Balmer lines 0.60.
  fe2                 baseline with the Fe II amount x2 (tune_amounts_responsivities.py, 29 Nov).
  fe2_rfe0_mg13_civ07 Fe II amount x2 with responsivity 0, Mg II x1.3, C IV + C III] x0.7 (all redshifts),
                      other responsivities literature (tune_amounts_responsivities.py, 29 Nov).

usage:
  PYTHONPATH=<repo>/src python scripts/build_kept_fraction_catalog.py --spectra-h5 SPEC.h5 --ids IDS.csv \
      --treatment forced_best_change --out OUT.h5 [--reference REF.h5]
Objects missing from the catalog, with a failed fit or without valid fractions are listed in OUT_missing.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ("u", "g", "r", "i", "z")
SPECIES = ("Lya", "otherUV", "CIV", "CIII", "MgII", "Balmer")
# Vanden Berk et al. (2001) composite: rest wavelength [A], relative flux (Lya = 100), species
LINES = ((1215.67, 100.0, "Lya"), (1240.14, 2.5, "Lya"), (1399.8, 8.1, "otherUV"), (1549.06, 25.3, "CIV"),
         (1908.73, 15.9, "CIII"), (2798.75, 14.7, "MgII"), (4102.89, 1.0, "Balmer"), (4341.68, 2.6, "Balmer"),
         (4862.68, 8.6, "Balmer"), (6564.61, 30.8, "Balmer"))
LINE_FWHM_KMS = 5000.0
C_KMS = 299792.458
# line centre used for the inside/outside rule (figure 26)
LINE_CENTRE = {"Lya": 1215.7, "otherUV": 1399.8, "CIV": 1549.1, "CIII": 1908.7, "MgII": 2798.8, "Balmer": 6564.6}
SPECTRUM_BLUE, SPECTRUM_RED = 3700.0, 9200.0
GROUPS = {"MgII": ("MgII",), "CIV_CIII": ("CIV", "CIII"), "Lya_UV": ("Lya", "otherUV"), "Balmer": ("Balmer",)}

TREATMENTS = {
    "baseline": dict(
        feii_amount=1.0,
        amount_inside=dict(MgII=1.0, CIV_CIII=1.0, Lya_UV=1.0, Balmer=1.0),
        amount_outside=dict(MgII=1.0, CIV_CIII=1.0, Lya_UV=1.0, Balmer=1.0),
        responsivity=dict(feii=0.20, bc=1.0, MgII=0.45, CIV_CIII=0.40, Lya_UV=0.45, Balmer=0.45)),
    "fe2": dict(
        feii_amount=2.0,
        amount_inside=dict(MgII=1.0, CIV_CIII=1.0, Lya_UV=1.0, Balmer=1.0),
        amount_outside=dict(MgII=1.0, CIV_CIII=1.0, Lya_UV=1.0, Balmer=1.0),
        responsivity=dict(feii=0.20, bc=1.0, MgII=0.45, CIV_CIII=0.40, Lya_UV=0.45, Balmer=0.45)),
    "fe2_rfe0_mg13_civ07": dict(
        feii_amount=2.0,
        amount_inside=dict(MgII=1.3, CIV_CIII=0.7, Lya_UV=1.0, Balmer=1.0),
        amount_outside=dict(MgII=1.3, CIV_CIII=0.7, Lya_UV=1.0, Balmer=1.0),
        responsivity=dict(feii=0.0, bc=1.0, MgII=0.45, CIV_CIII=0.40, Lya_UV=0.45, Balmer=0.45)),
    "forced_best_change": dict(
        feii_amount=2.0,
        amount_inside=dict(MgII=1.3, CIV_CIII=0.7, Lya_UV=1.2, Balmer=1.0),
        amount_outside=dict(MgII=1.0, CIV_CIII=0.5, Lya_UV=0.9, Balmer=0.5),
        responsivity=dict(feii=0.05, bc=0.85, MgII=0.30, CIV_CIII=0.55, Lya_UV=0.54, Balmer=0.60)),
}


def norm_id(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def load_filter(band):
    """SDSS filter curve (wavelength [A], transmission) from jaxsedfit's resources."""
    from jaxsedfit.filters import load_filter_curve
    curve = load_filter_curve(f"{band}_sdss")
    return np.asarray(curve.wave, float), np.asarray(curve.transmission, float)


def line_weights(z, bands=BANDS, filters=None):
    """Per band: species -> share of the template broad-line flux in that band, and '_none' (no line in band)."""
    z = np.asarray(z, float)
    offsets = np.linspace(-3, 3, 41)
    g = np.exp(-0.5 * offsets ** 2)
    g /= g.sum()
    sig = LINE_FWHM_KMS / C_KMS / 2.354820045
    out = {}
    for b in bands:
        w, t = (filters or {}).get(b) or load_filter(b)
        t = t / t.max()
        raw = {s: np.zeros_like(z) for s in SPECIES}
        for lam, fl, s in LINES:
            grid = (lam * (1 + z))[:, None] * (1 + sig * offsets[None, :])
            raw[s] += fl * (np.interp(grid, w, t, left=0, right=0) @ g)
        tot = sum(raw.values())
        out[b] = {s: np.where(tot > 0, raw[s] / np.where(tot > 0, tot, 1), 0.0) for s in SPECIES}
        out[b]["_none"] = tot <= 0
    return out


def outside_spectrum(z):
    z = np.asarray(z, float)
    return {s: (lam * (1 + z) < SPECTRUM_BLUE) | (lam * (1 + z) > SPECTRUM_RED) for s, lam in LINE_CENTRE.items()}


def kept_fraction(shares, z, weights, treatment):
    """Kept fraction for one band.

    shares: dict with arrays AGN, cont, feii, bc (fractions of the band flux). Returns dict with K, the modified
    continuum, the species shares and diagnostics."""
    T = treatment
    agn, cont, feii, bc = (np.asarray(shares[k], float) for k in ("AGN", "cont", "feii", "bc"))
    broad = np.clip(agn - cont - feii - bc, 0.0, None)
    f = {s: broad * weights[s] for s in SPECIES}
    f["otherUV"] = np.where(weights["_none"], broad, f["otherUV"])
    out = outside_spectrum(z)
    extra = (T["feii_amount"] - 1.0) * np.nan_to_num(feii)
    K = T["responsivity"]["feii"] * T["feii_amount"] * feii + T["responsivity"]["bc"] * bc
    for g, members in GROUPS.items():
        for s in members:
            k = np.where(out[s], T["amount_outside"][g], T["amount_inside"][g])
            extra = extra + (k - 1.0) * np.nan_to_num(f[s])
            K = K + T["responsivity"][g] * k * f[s]
    cont_mod = np.clip(cont - extra, 0.0, None)
    K = K + cont_mod
    return dict(K=K, cont_mod=cont_mod, broad=broad, n_cont_clipped=int(np.sum(cont - extra < 0)), **f)


def select_rows(cat, ids):
    oids = [norm_id(v) for v in cat.frame["object_id"]]
    ok = cat.frame["fit_ok"].to_numpy(dtype=bool)
    where = {}
    for row, oid in enumerate(oids):
        if oid in where and ok[where[oid]] and not ok[row]:
            continue
        where[oid] = row
    rows, missing = [], []
    for oid in ids:
        if oid not in where:
            missing.append((oid, "not_in_catalog")); continue
        r = cat.frame.iloc[where[oid]]
        if not bool(r["fit_ok"]):
            missing.append((oid, "fit_failed")); continue
        good = [np.isfinite(r.get(f"f_{k}_psf_{b}", np.nan)) and 0 < r.get(f"f_{k}_psf_{b}", np.nan) <= 1
                for k in ("AGN", "cont") for b in BANDS]
        if not any(good):
            missing.append((oid, "no_valid_fraction")); continue
        rows.append(where[oid])
    return np.array(rows, dtype=int), pd.DataFrame(missing, columns=["object_id", "reason"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spectra-h5", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True, help="CSV with an object_id column")
    p.add_argument("--treatment", choices=sorted(TREATMENTS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=None,
                   help="catalog whose f_cont_psf_<band> should equal ours (e.g. the F1/L1 kept fractions)")
    args = p.parse_args(argv)

    from qvc.spectra.catalog_hdf5 import (JOINT_POSTERIOR_DRAW_FIELDS, read_spectra_catalog_hdf5,
                                          write_spectra_catalog_hdf5)
    T = TREATMENTS[args.treatment]
    print("treatment", args.treatment, json.dumps(T))
    ids = list(dict.fromkeys(norm_id(v) for v in pd.read_csv(args.ids, dtype={"object_id": str}).object_id))
    cat = read_spectra_catalog_hdf5(args.spectra_h5, include_fraction_draws=True)
    rows, missing = select_rows(cat, ids)
    print(f"requested {len(ids)}, usable {len(rows)}, missing {len(missing)}", missing.reason.value_counts().to_dict())
    frame = cat.frame.iloc[rows].reset_index(drop=True).copy()
    z = pd.to_numeric(frame["z"], errors="coerce").to_numpy(float)
    W = line_weights(z)
    stats = {}
    for b in BANDS:
        col = lambda k: pd.to_numeric(frame[f"f_{k}_psf_{b}"], errors="coerce").to_numpy(float)  # noqa: E731
        sh = {k: col(k) for k in ("AGN", "cont", "feii", "bc")}
        r = kept_fraction(sh, z, W[b], T)
        K = r["K"]
        valid_in = np.isfinite(sh["cont"]) & (sh["cont"] > 0) & (sh["cont"] <= 1)
        high = K > sh["AGN"] + 1e-12
        Kc = np.where(np.isfinite(K), np.clip(K, 1e-6, np.maximum(sh["AGN"], 1e-6)), np.nan)
        # where the stored continuum share is not a valid fraction the fitter leaves the band unsubtracted; keep it so
        Kc = np.where(valid_in, Kc, sh["cont"])
        bad = valid_in & ~np.isfinite(Kc)
        if bad.any():
            raise SystemExit(f"band {b}: {bad.sum()} object(s) with a valid continuum share but non-finite K")
        e_c = pd.to_numeric(frame[f"f_cont_psf_{b}_err"], errors="coerce").to_numpy(float)
        e_a = pd.to_numeric(frame[f"f_AGN_psf_{b}_err"], errors="coerce").to_numpy(float)
        span = sh["AGN"] - sh["cont"]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.clip(np.where(span > 0, (Kc - sh["cont"]) / span, 0.0), 0, 1)
        frame[f"kept_f_cont_orig_psf_{b}"] = sh["cont"]
        frame[f"kept_f_cont_orig_psf_{b}_err"] = e_c
        frame[f"kept_f_cont_mod_psf_{b}"] = r["cont_mod"]
        frame[f"f_cont_psf_{b}"] = Kc
        frame[f"f_cont_psf_{b}_err"] = np.where(valid_in, (1 - t) * e_c + t * e_a, e_c)
        stats[b] = dict(n_valid=int(valid_in.sum()), n_cont_clipped_at_0=r["n_cont_clipped"],
                        n_K_above_AGN=int(np.sum(high & valid_in)),
                        n_K_below_cont=int(np.sum((K < sh["cont"] - 1e-12) & valid_in)),
                        median_K_over_AGN=float(np.nanmedian((Kc / sh["AGN"])[valid_in])))
        print(b, stats[b])

    payload = dict(
        joint_posterior_draws={n: cat.joint_posterior_draws[n][rows] for n in JOINT_POSTERIOR_DRAW_FIELDS},
        joint_posterior_valid_count=cat.joint_posterior_valid_count[rows],
        joint_posterior_index=cat.joint_posterior_index[rows],
        joint_posterior_source_draw_count=cat.joint_posterior_source_draw_count[rows],
        joint_posterior_selection_seed=int(cat.joint_posterior_selection_seed),
        joint_psf_photometry_draws=cat.joint_psf_photometry_draws[rows],
        joint_psf_photometry_provenance=dict(cat.joint_psf_photometry_provenance),
    )
    from qvc.provenance import build_run_record
    rec = build_run_record(str(Path(__file__).resolve()), args,
                           input_paths={"spectra_h5": str(args.spectra_h5), "ids_csv": str(args.ids)})
    rec["kept_fraction"] = dict(treatment=args.treatment, numbers=T, band_stats=stats, n_missing=len(missing),
                                line_template=LINES, line_fwhm_kms=LINE_FWHM_KMS,
                                inside_outside_observed_A=[SPECTRUM_BLUE, SPECTRUM_RED])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_spectra_catalog_hdf5(args.out, frame, cat.fraction_draws[rows], cat.valid_count[rows],
                               provenance=rec, **payload)
    missing.to_csv(args.out.with_name(args.out.stem + "_missing.csv"), index=False)
    print("wrote", args.out, len(frame), "objects")

    back = read_spectra_catalog_hdf5(args.out, include_fraction_draws=True)  # strict v3 validation on read-back
    assert len(back.frame) == len(frame)
    if args.reference is not None:
        ref = read_spectra_catalog_hdf5(args.reference).frame
        ref = ref.assign(_id=ref.object_id.map(norm_id)).drop_duplicates("_id").set_index("_id")
        ours = frame.assign(_id=frame.object_id.map(norm_id)).set_index("_id")
        common = ours.index.intersection(ref.index)
        for b in BANDS:
            d = (ours.loc[common, f"f_cont_psf_{b}"].astype(float) - ref.loc[common, f"f_cont_psf_{b}"].astype(float))
            print(f"reference check {b}: {len(common)} objects, max |diff| {np.nanmax(np.abs(d)):.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
