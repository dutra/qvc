# QVC diagnostic plots

Use this index to find a figure by the question it answers. Add one row per new diagnostic and link to its script or methods note. Keep catalogs, plots and tables outside Git.

| Question | Diagnostic |
| --- | --- |
| How do observed, corrected and modeled variability compare in nine redshift bins? | [Two-DRW paper figure](../../scripts/plot_two_drw_variability.py) · [Run instructions](#two-drw-paper-figure) |
| How do the measured and fitted continua vary across all redshifts? | [Normalized variability, absolute RMS and wavelength slopes](#two-drw-paper-figure) |
| Which lines cross the filters as the observed and fitted colors change? | [Color ratios, residuals and transmission maps](../../scripts/variability_colors.py) · [Run instructions](#two-drw-paper-figure) |
| Which AGNs constrain individual line lags and responsivities? | [BLR versus luminosity and redshift](../../src/qvc/hubble/blr_diagnostics.py) · [Run instructions](#individual-blr-figures) |
| How does the host and line correction affect the wavelength dependence? | [Continuum rms versus wavelength](../../scripts/plot_continuum_rms_vs_wavelength.py) |
| Does the wavelength dependence change with luminosity at fixed redshift? | [Continuum rms versus luminosity](../../scripts/plot_continuum_rms_luminosity.py) |
| How do the light-curve models compare on the same bands? | [Timescale and slope comparisons](../../scripts/plot_continuum_timescales.py) |
| Can dilution explain the band amplitude ratios? | [Stripe 82 amplitude ratios and toy spectrum](../../scripts/plot_band_amplitude_dilution.py) |
| How complete is the AGN sample relative to the luminosity-function parent? | [Magnitude–redshift completeness grid](../../scripts/plot_completeness_grid.py) · [Run instructions](#hubble-diagram-companion-figures) |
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

Both Hubble fitters produce the following PNG and PDF figures in `diagnostics/`
when the matched band table is available. The command above regenerates the
same suite. No light curves are refitted. The file stem is
`variability_vs_wavelength`.

| Suffix | Contents |
| --- | --- |
| None | Nine redshift panels with filter spans and measured band centers |
| `_all` | All redshifts together, normalized at 2500 Å |
| `_slopes` | Normalized variability and per-quasar slopes versus rest wavelength |
| `_rms` | Absolute fractional RMS and the fitted continuum exponent compared with the slope across bands |
| `_color` | Observed and modeled u/r, g/r and i/r RMS ratios and fractional residuals with binned medians |
| `_color_wavelength` | Unbinned color ratios and residuals against rest wavelength, with spectral features |
| `_color_redshift` | The same data and curves against redshift, with spectral features |

Supply one row per quasar and SDSS band with
`oid, plate, z, band, obs, eta, c, g, Z, fac, U, V, W, B` as defined in the
[continuum methods](continuum_rms.md). Use seeing- and noise-corrected
fractional RMS for `obs` and the stationary continuum RMS response for `B`.
For the absolute model RMS provide `rms_pred` or the driver amplitude
`sig`. The latter cancels from color ratios. When provided, the Boolean
`stable` flag must be constant per object. The plotter keeps stable fits
with at least two measured bands. Each color additionally requires the
numerator and the reference r band in the same quasar.

The first redshift bin contains z < 0.44 and the last z > 3.16. Seven
equal intervals cover the range in between, including both endpoints.
The filter strips use the SDSS throughput curves from jaxsedfit at the
median redshift of the panel. The feature maps show throughput at the
redshifted line center or absorption edge. They do not measure line strength.

Gold shows total variability, red the inferred continuum after spectral,
band and time corrections, and blue the two-DRW continuum. Red and blue
share the fitted timing response. Power-law slopes use the same bands
within each quasar. The nine-panel and pooled figures show lines for
red and blue only. Grey shading marks extrapolation to 2500 Å outside
the measured range. Check `bracket` against `n` in the slope tables to
assess how many individual quasars straddle that wavelength.

The CSVs record the individual measurements, wavelength cells, slopes
and color ratios. In the slope tables, `total`, `observed` and `eta`
are the gold, red and blue slopes. The separate `lc` column gives the
median fitted exponent. White symbols show medians with 68% intervals
from resampling plates. Their small horizontal offsets are for display.
The unbinned curves use local fits to individual measurements.

## Individual BLR figures

The Hubble diagnostics also draw lags and responsivities against both
luminosity and redshift. They save four PNG and PDF figures named
`blr_{lag,responsivity}_vs_{luminosity,redshift}`, a four-page
`blr_individual.pdf` and the slopes in `blr_fitted_lines.csv`. All figures
match the Hubble fit by AGN ID and check redshifts. A missing matched-night
RMS measurement excludes that band only from the wavelength diagnostics.

Put `two_drw_groups.csv` beside `two_drw_bands.csv`. The two files belong
to one light-curve run. The group table may also be supplied alone in the
Hubble run directory. Supply one row per AGN and response group with
`oid, plate, z, group, log_l2500, numerical_pass`. The six group names
are Mg II, C IV, C III], Other lines, Fe II and Balmer continuum. Luminosities
are log₁₀ of λLλ in erg s⁻¹. Supply native `log_l3000` and `log_l1350`
for the Mg II and C IV Shen et al. comparison bands.

For each prefix `lag_d` and `eta`, include `_q50`, `_prior_q16`,
`_prior_q50`, `_prior_q84`, `_prior_sd_dex`, `_posterior_sd_dex`
and `_eligible`. Quantiles are in days or dimensionless responsivity.
Use actual prior quantiles and dispersions after truncation. Supply the
fit's prior family and scale metadata for the prior labels. The Boolean
eligibility flag records spectral coverage and agreement between independent
integrations for that parameter. The figure also requires a successful
numerical check. Highlighting requires at least a 20% reduction in the
standard deviation of the log parameter relative to its prior, separately
for each quantity and group. Only these AGNs enter each panel's medians
and straight line. Differences use each AGN's own prior median. These
slopes describe a selected subset and do not estimate a population law.

## Hubble diagram companion figures

AGN Hubble outputs from the standard and JAX fitters include the
magnitude–redshift completeness grid, variability amplitude ratios and the
[two-DRW diagnostics](#two-drw-paper-figure) in the run's diagnostics directory. These figures run independently of the
optional expanded completeness plots. The grid uses the observed and
normalized LF mock counts used to build the selection map, summed over
any host and slope dimensions. It shows the count ratio before clipping
or imposing magnitude tails. Gray cells have fewer than one expected
object after smoothing and normalization.

The amplitude ratio plot matches the fitted AGNs to the calibrated
Stripe 82 per-band amplitude table. It shows median log RMS ratios
relative to the r band, with bootstrap uncertainties. Light-curve
predictions are shown where the fit catalog supplies total band RMS.
The standard input is `subtraction_test/sdss_s82_band_amplitudes.parquet`.
It also accepts the archived Stripe 82 calibration table under
`plots/band_ratio_campaign/star_recalibration/tables`. Set
`QVC_BAND_AMPLITUDES` if the calibrated parquet is stored elsewhere. The run reports any unavailable plot, including when it has
no LF count grid or insufficient matched photometry.

Both Hubble fitters automatically collect the seven variability and four BLR
figures in `diagnostics/variability_and_blr.pdf`. Bookmarks link to the individual
figures. Each PNG and PDF is also saved separately. The book includes only
pages generated for the current sample.

Keep `two_drw_bands.csv` and `two_drw_groups.csv` together beside the input
AGN catalog. New Hubble output folders then need no setup. The fitters look
beside the catalog first, then in the Hubble run directory and finally in the
QVC data directory. Setting `QVC_TWO_DRW_BAND_TABLE` explicitly takes precedence.
The first location containing either table supplies both. Use tables from
the same spectral and light-curve fits as the catalog. The plotters check
redshifts and count each distinct fitted object once, even in a resampled fit.
Missing inputs trigger warnings. The remaining diagnostics still run.

To recreate the standalone MAP figure, provide the saved deterministic
LF grid and full MAP spectral catalog. This applies the host and dust
cuts and uses the attenuated 2500 Å magnitude. The footprint and
normalization are those of the supplied LF grid.

```sh
python scripts/plot_completeness_grid.py \
  --lf-grid /path/to/grids.npz \
  --catalog /path/to/spec1382.csv \
  --output /path/to/completeness_vs_magnitude_redshift
```
