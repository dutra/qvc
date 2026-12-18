# Baseline settings

Living note. Each line is the setting we currently treat as baseline, or the one to use in future work.
Status marks: **decided** (user decision, with date), **in use** (current practice, not a formal decision), **open** (not decided).
Update this file whenever a decision is made; the reasoning and the tests stay in `om0_redshift_trend_investigation_log.md`.

Last updated 18 Dec 2026.

## Sample

| setting | value | status |
|---|---|---|
| Parent | 38,825 Stripe 82 spectroscopic quasars | in use |
| Base requirements | 0.44 ≤ z ≤ 3.16, at least one SDSS epoch in g, r and i (36,646) | in use |
| Variability gate | new SDSS-only gate, G_S ≥ 20; the old all-survey gate G is not used to define new samples | decided 13 Dec ("we will make a correct sample so there is no ambiguity") |
| Reference sample | first 2,000 objects with G_S ≥ 20 in the seeded random order of the base sample (seed 20261208; `complete_parent/random_subset_gs.csv`); grows by taking the next ranks | decided 13 Dec |
| Low-redshift extension | 663 quasars, z < 0.44, G_S ≥ 20 (`parent_gs_membership.csv`, no other cut); separate labeled set, never merged into the reference sample; baseline NUTS spectra in Bouchet array 37149209 (33-LJ) | decided 13 Dec |
| Production Hubble cuts | [Current list](production_cuts.md). Exclude 1411485 and require stored SED reduced χ² ≤ 5. Retain original parent lists. Additional proposed flags are for review only. | updated 15 Dec |
| Fits that failed or lack photometry | kept in the list and reported by ID, never silently dropped | decided 13 Dec |
| Old production sample (21,051) | carries the old gate; used only as a comparison | in use |

## Photometry

| setting | value | status |
|---|---|---|
| Calibration | all photometry (light curves, SED points, colors) on our star-based zero points and errors; never published corrections | decided 11 Dec |
| SED ugriz | SDSS epochs only, star-based calibration (master calibrated catalog v3), unweighted flux mean | decided 11 Dec |
| SED external photometry | one uniform master table, GALEX GR6+7 unscaled | decided 5 Dec |
| Quasars with no external SED rows | fit on spectrum + star-calibrated ugriz, in a separate flagged array | in use (approved 8 Dec) |
| Light-curve photometry | master calibrated catalog v2 (the only version on Bouchet; SDSS validated, PS1/ZTF not) | in use; version for new light-curve fits **open** |

## Spectral fits

**Adopted 18 Dec 2026.** Use Full response (`echo`) for fresh QVC spectral fits. The [versioned preset](../../src/qvc/spectra/full_response.json) is selected by the joint spectrum + SED CLI. An explicit `--config-variant` replaces it. Resume uses the prior resume path. This leaves separate Model A light curves and their responsivity calibration unchanged.

| Setting | Adopted behavior |
|---|---|
| Dust | Both AGN and host E(B−V) extend to zero with constant density below 0.01 and log-uniform density above. There is no point mass at zero. [PR 193](https://github.com/burke86/jaxsedfit/pull/193) |
| SDSS ugriz | 5% fractional floor, replacing the extra variability term in these bands. Set the additional AGN width to zero there. [PR 191](https://github.com/burke86/jaxsedfit/pull/191) |
| Spectrum calibration | One tilt on all spectral light, separate from disk color changes. [PR 192](https://github.com/burke86/jaxsedfit/pull/192) |
| Epoch response | Fit disk normalization (0.1 dex prior width at rest 5100 Å) and bluer-when-brighter index (0.5 ± 0.2). Use JAXSEDFit’s [component response](https://github.com/burke86/jaxsedfit/pull/171) for lines, Fe II, Balmer continuum and torus. Keep host fixed between epochs. Use the pilot composite with full Tsuzuki06 UV Fe II at 2200–3500 Å. |
| Initialization | Screen 16 short full-model L-BFGS-B starts before staged Adam. Only the best finite candidate continues. One outer MAP by default. This protects against a stalled initial search. [PR 194](https://github.com/burke86/jaxsedfit/pull/194) |
| Fast uncertainty estimates | [PR 195](https://github.com/burke86/jaxsedfit/pull/195) makes first-order propagation at MAP the only Laplace implementation. Use paired draws for quick comparisons. Use `predict()` for model outputs and `linearized_values` for nonlinear derived quantities. A Gaussian can extend outside physical bounds. |
| NUTS | Target 0.8, maximum depth 8. Pilot used one chain with 500 warmup and 500 retained. Future Bouchet launches use four independent chains per object unless specified otherwise. |
| PSF | The tested Full response configuration uses circular capture. The earlier Gaussian recommendation remains a separate change to validate. |

The local JAXSEDFit production branch `integration/qvc-pipeline` at `729587d` includes all five changes. The QVC spectral CLI still defaults to `optax+nuts` for science runs. Selecting `laplace` uses linearized uncertainties automatically. The NUTS mass matrix and chain initialization are separate from the Laplace output method. Remote deployment is pending.

For quasar 1463046 the first short search stalled at a negative log density of +12,903. The seventh candidate reached −16,742 and continued to Adam. This compares starting solutions before refinement. Across [43 matched quasars](https://github.com/burke86/jaxsedfit/pull/195), the median absolute A₂₅₀₀ difference from NUTS fell from 0.310 to 0.036 mag. The magnitude improvement was less clear. These tests do not establish unbiased cosmological recovery.

### Archived 13 Dec baseline and earlier decisions

| setting | value | status |
|---|---|---|
| Code | qvc b761883, jaxsedfit `claude/nuts-narrowpoly-dec13` 3353606 | in use (clean baseline, 13 Dec) |
| Sampler | best fit (MAP, 3 starts) + Laplace + NUTS, 500 warmup / 500 samples, 1 chain, 1 CPU, 16G, memory-saving XLA setting | in use; 1 chain vs 4 chains **open** (9 Dec) |
| Model | baseline: both torus switches off, no calibration polynomial | in use; torus fixes and polynomial are tests, not baseline |
| PSF host response | `gaussian_fit` for all future tests (replaces `circular`); existing fits, including the z > 3.16 extension submitted 15 Dec, use `circular` — state which with every result | decided by the user 15 Dec, 12:35 AM EST; production refit not yet run |
| Line responsivities | literature values; tuned per quasar with dynesty (`responsivity_nested.py`); low-z Mg II / UV Fe II split not adopted (disfavored, σ_eq 3.7) | decided 24 Nov, 2 Dec; split result 13 Dec |
| Time limit on Bouchet | 8 hours | decided 13 Dec |

## Light-curve fits

Use separate Model A with the default untruncated ησ prior N(−0.48, 0.25²). The explicit modified profile retains N(−0.8, 0.5²). See the [production preflight](production_preflight.md) for the tested environments.

### Historical light-curve settings

| setting | value | status |
|---|---|---|
| Machine | Bouchet only | decided 2 Dec |
| Method | Laplace, PR 34 echo, separate line groups | in use |
| Code | 8 Dec version (qvc 4583b07) proposed so that only the spectra change; current integration is the alternative | **open** |
| Responsivity centers | tuned per quasar with dynesty on the clean NUTS v2 spectra (1,937 quasars): `resp_centers_lc.json` (line_mgii 0.0094, line_civ 0.8198, line_ciii 0.9847, line_lineother 0.4728, feii 0.0918, bc 0.7666); used by all NUTS light-curve arrays since 13 Dec, incl. the 2k extension; not re-tuned on the extension or low-z spectra | decided 9 Dec; done 13 Dec; verified from the file's own fields 14 Dec |

## Hubble fits

| setting | value | status |
|---|---|---|
| Machine and sampler | vega GPU, BlackJAX nested slice sampling, 500 live points, 250 deleted per step, mixed precision, ln Z in float64; one GPU job at a time | decided 13 Dec |
| Seeds | one seed per fit (seed 1); no second-seed or live-point repeats | decided 13 Dec |
| Sampler check | agrees with dynesty standard and with 1,000 / 2,000 live points (flat ΛCDM, AGN only) | measured 13 Dec |
| Errors-in-variables | `--eiv-mode latent-lf` | decided 29 Nov |
| `QVC_EIV_TAU_Z_FIXED` | 0 (baseline kept). Kept in mind: on the old-list G_S ≥ 20 sample (N 1,838) `eiv_tau_z` free gives −0.60 ± 0.09 for both spectra versions and is preferred at σ_eq 5.5–5.6, with little change in `Om0` (log 33-LF); recheck on the clean 2,000 | decided 7 Dec, reconfirmed 13 Dec |
| Error model | Gaussian; heavy tails only as a switchable test | decided 2 Dec |
| H0 | fixed 73.6 | in use |
| Prior box | `M0_agn` [−26, −18], `Om0` [0, 1]; narrow box for `alpha_agn` [5, 20], `beta_agn` [−8, 2] in the selection-term runs | in use |
| Variability selection term | not part of the baseline: works on mocks, over-corrects at the faint end on real data, does not remove the `alpha_agn` difference between gate levels; shown next to the fit without the term | in use; **open** |
| Best-fit (MAP) Hubble runs | none; go straight to the sampler | decided 3 Dec |
| Model preference | σ_eq = sqrt(2 Δ ln Z), naming the preferred model | decided |

## Principles

- Ω_m is never a target; choices are judged by physical correctness and cosmology-independent tests.
- No cosmology, distances, BH masses or Eddington ratios as inputs or criteria.
- One change at a time, always shown next to the previous version.
- Bug fixes are unconditional; switches only for modeling choices under test.

## Figures and reports

- Every new Hubble fit: corner plot (style of `gs_complete_fits/scripts/corner_complete.py`), updated overview of all fits (`plots/band_ratio_campaign/band_ratio_plots/hubble_fits_overview/`), clean Hubble diagram, L2500 plot, flat-or-tilted diagnostic.
- Style `src/style_default.mplstyle`, PDF, one bold title line with what the plot is and N.
- SN reference curve ("flat ΛCDM (Pantheon+ fit)", resid_vs_sn): flat ΛCDM Om0 0.333, H0 73.6 (median of our Pantheon+ SN-only posterior tsz_medium_lcdm_snonly; H0 as fixed in the AGN fits); replaces 0.361 / 73.5; patch applied to the laptop working tree 13 Dec (uncommitted; vega and Bouchet clones still on the old values). **decided** (13 Dec 2026, log 33-LG)

## Open decisions

1. Light-curve fits for the clean sample: code version and master calibrated catalog version.
2. Whether the clean sample grows to about 6,000 (next ranks of the same random order).
3. Whether the selection term, or a bright cut, belongs in the reference analysis.
4. One NUTS chain with split R-hat vs four chains.
5. Spectrograph effect (SDSS-I/II vs BOSS/eBOSS): the same-quasar pair pilot was cancelled before finishing.
6. Free dust coefficient: tested 13 Dec (log 33-LP). The result is stable across samples and spectra: the spread of AGN-only Om0 medians falls from 0.56 to 0.04-0.07, which is below one posterior sd. The value sits at the upper prior edge (Om0 0.87-0.97, c about 0.4-0.5) and is strongly preferred by ln Z. Not adopted until the user decides.
   Clean 2,000 (N 1,499, production light curves, NUTS magnitudes only; log 33-LQ): production − NUTS Om0 −0.30 with c = 1, −0.09 (within-z) and +0.001 (global) with c free; c free Om0 0.82–0.94, c 0.35–0.49, preferred at σ_eq 7.8–11.4.
