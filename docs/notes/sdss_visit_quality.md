# SDSS comparison-star visit filter

The calibration test for a spectrum uses stars on a spectroscopic plate. It cannot check the imaging obtained on a different night. This experimental check uses stars observed in the same SDSS imaging run, camera column and field as the quasar. A failure affects that visit only. Keep the other visits and the quasar.

## Build the reference

Use independent comparison stars with reliable photometry in other runs. Estimate each star's typical flux in each band without the run being checked. Keep zero and negative observed fluxes. Form the signed ratio of observed to reference flux in each band. Use a single reference source per field and a unique row per star and field. Avoid using the same stars to estimate an upstream calibration and to validate it.

In the Stripe 82 test we used stars held out of zero-point calibration. Split runs into two groups with `(run * 852919) % 813301 % 2`. In each band take the median signed flux from the opposite group of runs. Require ten unflagged observations there, a positive median flux and a median magnitude strictly between 15.3 and 20.5. Exclude duplicate measurements of a star in the same field. If the primary catalog supports no statistic in a field, a separate comparison with Stripe 82 standard stars can supply the field summary. Record that source and its coverage. Never pool the two catalogs as independent measurements.

For each color, compute the difference for each star with usable measurements in both bands, then take its median across stars. If the signed flux ratios are R_g and R_r, the shift in g − r is −2.5 log₁₀(R_g / R_r). Both ratios must exceed 0.1 for this calculation. The separate flux check retains even the darkest measurements.

## Make one decision per field

Require at least five comparison stars for each statistic. Estimate the standard error of a median as 1.253 × 1.483 × MAD / √N. Flag a field when either condition holds.

* At least two of g − r, r − i and i − z shift by at least 0.10 mag and at least twice their estimated standard errors.
* At least two of u, g, r, i and z have median ratios below 0.70, or at least two above 1.30. Each displacement from unity must also reach twice its estimated standard error.

Adjacent colors share bands. The thresholds are empirical safeguards against large calibration failures. They do not give a false-positive probability. The second check catches cases where several bands lose most of their flux together and colors become unreliable.

## Apply to the light curve

Use only SDSS imaging rows here. Keep the rest of the surveys separate. Each row needs the original run, camcol and field, the quasar objectId and a boolean target column. The star table needs star_id, the same three field identifiers and one signed ratio column for each of ugriz. Use NaN for missing bands.

```python
from qvc.light_curve.sdss_visit_quality import (
    exposure_code, field_decisions, summarize_stars, visit_decisions,
)

stars = stars.assign(code=exposure_code(stars))
fields = field_decisions(summarize_stars(stars))
flags = visit_decisions(sdss_visits, fields)
retained = sdss_visits.loc[~flags.drop_visit]
```

Keep all bands of a targeting visit if any of its rows is the targeting measurement. Review flagged targets separately. Fields without adequate stellar coverage remain in the sample with assessed set to false. Save coverage and rejection reasons along with the visit mask. Rebuild the light-curve normalization, time arrays and survey targeting contrast from the retained visits. Apply the identical observation mask to simulated light curves.

Check reproducibility by splitting the comparison stars and by comparing flagged visits with nearby visits of the same quasar. The quasar brightness, fitted timescale, Hubble residual and cosmology never enter the flag. This diagnostic cannot detect an error confined to one object or resolve an ambiguous decomposition of the spectrum.
