# QVC production cuts

Updated 25 December 2026. Keep the parent catalogs intact. Apply these decisions when preparing new Hubble fits. Record the cuts, the parent list and the excluded IDs with each result.

| Decision | Scope | Status |
|---|---|---|
| SDSS variability statistic G_S ≥ 20 | Parent eligibility, unchanged | Active |
| Exclude 1411485, SDSS J014349.15+002128.3 | Nearby M2 star shares the 2MASS association. Keep this exclusion if the χ² threshold changes. | Active |
| Finite stored `sed_reduced_chi2` ≤ 5 | Use the catalog SED value, including equality. Flag missing values for review. | Active, provisional |

[Baseline settings](baseline_settings.md) define parent membership, photometry and fit requirements. The z > 0.44 restriction defines a comparison sample only. The variability probability correction is a likelihood setting.

## SDSS comparison-star visit filter

The filtered two-DRW analysis screens individual SDSS imaging visits before fitting the light curves. Use the [SDSS comparison-star visit filter](sdss_visit_quality.md) in `qvc.light_curve.sdss_visit_quality`. It checks independent stars in the same run, camera column and field. The spectral color screen checks a different observation and cannot catch a failed imaging visit.

Flag a visit when at least two of g − r, r − i and i − z shift by at least 0.10 mag, or when at least two bands change in the same direction by more than 30% in flux. Each affected statistic must have at least five stars and a shift of at least twice its estimated standard error. The flux check catches visits where several bands go dark together.

Remove all bands of a flagged visit while retaining the quasar. Keep unassessed visits. Preserve targeting visits for review and rebuild the survey targeting contrast after masking. Record the coverage, decisions and reasons. The historical catalogs below keep their original membership and observations.

## Implementation and counts

The current combined diagnostic parent has 2,477 matched spectra and light curves. Removing the named object leaves 2,476. The SED rule removes 74 more, leaving 2,402. By redshift, 36 of 597 at z ≤ 0.44 and 38 of 1,879 above it fail the SED rule after the named veto. This is a redshift-dependent selection. No correction for the probability of passing the SED rule has been estimated.

The historical catalogs, ID lists and selection script are in the integration checkout under `codex_audits/variable_dust_validation_dec15/sed5/`. They are excluded from the production repository.

For this frozen sample, use the retained IDs. Rebuild for new parents. A pipeline using Tier 1 must set `QVC_CUT_SED_REDUCED_CHI2_MAX=5` and `QVC_CUT_SED_CHI2_STATISTIC=stored`. The generic Tier 1 default is 1.5 with reference preferred. Enabling all Tier 1 defaults also applies unrelated restrictions. The named veto is in the local Tier 0 list. Existing independent checkouts and frozen arrays require explicit filtering.

## Proposed quality checks, not applied

1. Check photometric associations first. Flag a nearby moving star or a second source consistent with an infrared match. Compare positions at the observation epoch, inspect images and refit without ambiguous bands before rejecting an AGN. [Example](../../codex_audits/variable_dust_validation_dec15/agnsn_nosel/Outlier_for_ChatGPT.md).
2. Review failed sampling. Of 2,402 retained rows, 31 report divergences. The reported R̂ exceeds 1.05 for 468 corrected UV magnitudes, 291 attenuated UV magnitudes, 12 UV variability amplitudes and 13 timescales. These sets overlap. Repeat suspect fits with independent chains. A single split chain can miss separate modes. A hard corrected-magnitude R̂ cut would flag 171 of 561 low-z objects and 297 of 1,841 higher-z objects.
3. Inspect the 15 spectra with stored spectroscopy reduced χ² > 3 for bad pixels, calibration problems, blends and redshift errors. The reference column is missing values throughout this sample. Check residuals at high signal-to-noise before adopting a spectrum threshold.
4. Inspect the 40 objects with total A2500 > 3 mag for multimodal dust solutions and cross-match failures. 31 are at z ≤ 0.44. Do not select on inferred dust, host fraction or Hubble residuals solely to improve agreement with a cosmology.

See `quality_review.csv` in the same audit directory. Test one proposed change at a time. Compare rejection fractions by redshift and brightness, recovery in mocks and held-out data, and changes in α and Ωm. Freeze any added rule before interpreting cosmological evidence.
