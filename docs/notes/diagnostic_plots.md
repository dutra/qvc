# QVC diagnostic plots

Use this index to find a figure by the question it answers. Add one row per new diagnostic and link to its script or methods note. Keep catalogs, plots and tables outside Git.

| Question | Diagnostic |
| --- | --- |
| How do observed, corrected and modeled variability compare in nine redshift bins? | [Two-DRW paper figure](../../scripts/plot_two_drw_variability.py) · [Run instructions](#two-drw-paper-figure) |
| How does the host and line correction affect the wavelength dependence? | [Continuum rms versus wavelength](../../scripts/plot_continuum_rms_vs_wavelength.py) |
| Does the wavelength dependence change with luminosity at fixed redshift? | [Continuum rms versus luminosity](../../scripts/plot_continuum_rms_luminosity.py) |
| How do the light-curve models compare on the same bands? | [Timescale and slope comparisons](../../scripts/plot_continuum_timescales.py) |
| Can dilution explain the band amplitude ratios? | [Stripe 82 amplitude ratios and toy spectrum](../../scripts/plot_band_amplitude_dilution.py) |
| How do the fitted spectral components vary with redshift? | [Spectral fractions](../../scripts/plot_spectral_components_vs_redshift.py) |
| How sensitive are Hubble residuals to the light-curve fit? | [Matched residual comparison](../../scripts/plot_hubble_residual_lc_comparison.py) |
| Does the Hubble pipeline recover injected parameters? | [Recovery and selection](../../scripts/plot_hubble_validation.py) |

## Two-DRW paper figure

Run from the repository root. Set QVC_STABILITY to the local stability output directory.

```sh
python scripts/plot_two_drw_variability.py \
  --input "$QVC_STABILITY/tables/bands1476_new.csv" \
  --output "$QVC_STABILITY/plots/variability_vs_wavelength"
```

The plotter reads a prepared band table and writes PNG, vector PDF, wavelength cells and slope summaries. It does not refit objects. Supply one row per object and SDSS band with `oid, plate, z, band, obs, eta, c, g, Z, fac, U, V, W, B` as defined in the [continuum methods](continuum_rms.md). Use seeing- and noise-corrected fractional rms for `obs` and the stationary continuum rms response for `B`. The plotter drops missing rms measurements and requires at least two remaining bands per AGN.

Gold gives total variability, red gives the inferred continuum after spectral, band and time corrections, and blue gives the two-DRW continuum prediction. All three share the same bands. The latter two use the same fitted timing response. The red and blue lines show within-object power-law slopes. Gold shows binned measurements only. Symbols show medians with small horizontal offsets for clarity. Uncertainties use 2,400 plate bootstrap draws.

In the slope CSV, `total`, `observed` and `eta` correspond to the gold, red and blue slopes. Check `bracket` against `n` before interpreting the normalization at 2500 Å. The figure requires sample coverage on both sides of that wavelength in every panel.
