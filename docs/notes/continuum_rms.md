# Continuum variability versus rest wavelength

Run the diagnostic from the QVC root with the directory of locally saved
stability tables. The command writes a PNG, a PDF, a wavelength-cell CSV and
a slope-summary CSV under the chosen stem. Keep all inputs and outputs out
of Git.

```sh
python scripts/plot_continuum_rms_vs_wavelength.py \
    --tables output/qvc_stability/tables \
    --output plots/continuum_rms_vs_wavelength
```

The archive adapter reads `power606_source.csv` and `zeta623_obj.csv`. It
matches on quasar ID and band, checks plate and redshift, and applies the
saved per-band membership flags. It reuses the fitted light-curve exponent
and spectral response factors. It does not rerun a fit.

## Running on a different sample

Replace `--tables DIRECTORY` with `--input FILE.csv` to supply your own
selected measurements. Supply one row per quasar and retained band, at
least two bands per quasar, with the following columns.

| Column | Meaning |
| --- | --- |
| `oid` | Unique quasar identifier shared across its bands |
| `plate` | Spectroscopic plate for clustered resampling |
| `z` | Positive redshift |
| `band` | One of u, g, r, i |
| `obs` | Positive noise-subtracted fractional RMS, in fractions or percent consistently |
| `k_current` | Positive response factor for the same band and photometric aperture |
| `eta` | Fitted light-curve continuum exponent, repeated for each band of the quasar |

The observed RMS is the square root of the sample flux variance minus the
calibrated noise variance, divided by the mean flux. Apply quality and
membership cuts upstream. The corrected RMS is `obs / k_current`. The
static response factor is the continuum fraction plus the sum of each
emission component's band fraction times its responsivity. All fractions
use the total band flux including host light. A static host contributes
zero variable flux. Applying an additional host division here would count
the dilution twice.

## What the curves measure

Gold and red use identical rows. Assign wavelengths by dividing the
observed ugri pivots by 1 + z. In each redshift panel and separately for
each series, fit

```text
x = log(wavelength / 2500 Å)
log(RMS_ib) = a_i + f(x_ib) + residual_ib
```

The shape f is piecewise linear with two bends at the rest-frame g and r
pivots at the median quasar redshift. Set f(0) = 0 and eliminate each
quasar's intercept by subtracting its mean from each design column and
from log RMS. Divide the measurements by exp(a_i) before taking cell
medians. Both series have their own 2500 Å scale. This compares shape
and removes absolute amplitude information. A quasar can lack a direct
2500 Å measurement. The summary column `bracket` counts those with bands
on both sides. The entire redshift bin must span the pivot.

The gold and red exponents come from separate single-power-law regressions
with a free intercept per quasar. The dashed curve shows the red regression.
The green curve uses the median fitted exponent and the fixed 45/55
two-response continuum model. It never enters the two measured curves.

By default, 900 plate bootstrap draws repeat the normalization and the
slope calculations using the same weights for both series. Bands show the
16th and 84th percentiles of the cell medians. Slope uncertainties are the
bootstrap standard deviations. These condition on the selected sample,
the input response factors and the fitted exponents. The summary's
`delta` is the corrected slope minus the observed slope.

## Seeing, cadence and luminosity at fixed redshift

The companion command makes two versions of the wavelength plot and the
matched luminosity plot. It uses archived measurements and does not refit a
quasar. Its output goes outside version control.

```sh
python scripts/plot_continuum_rms_luminosity.py \
    --archive output/qvc_stability \
    --output plots/continuum_rms
```

The `_mix` plot compares the amplitudes after removing the change in
relative fast and slow contributions with wavelength. The `_stationary`
plot retains the physical curvature of their sum. Both plots use gold
for measured RMS after subtracting the photometric noise variance. The
dashed gray curve divides that RMS by the original continuum plus echo
gain. Red uses the seeing-adjusted RMS and full transfer below. Green uses
the median light-curve exponent for comparison.

The `_luminosity` plot shows the observed slope, the corrected slope at
the 2500 Å mix, and the slope from the light-curve fit. The table includes
the stationary result, the paired faint-minus-bright differences, and a
whole-sample row denoted by bin −1. A positive difference means a flatter
spectrum in the fainter group. The option `--luminosity-only` skips both
wavelength reconstructions. This allows an analysis with insufficient
wavelength coverage for fitting the two bends.

### Observations and response

To use other measurements, pass `--input selected_bands.csv` in place of
`--archive`. Include one row per selected quasar and band. Keep at least
two different bands per quasar and use the following columns.

| Column | Meaning |
|---|---|
| `oid`, `plate`, `z`, `band` | Quasar identifier, spectroscopic plate, redshift and one of ugri |
| `m2500` | Intrinsic rest-frame apparent AB magnitude of the disk at 2500 Å |
| `eta` | Light-curve wavelength exponent at 2500 Å, for comparison only |
| `obs`, `seeing_rms` | Positive noise-subtracted fractional RMS before and after removing the dependence on seeing |
| `continuum` | Disk fraction of the total mean band flux, including the dilution by the host in the denominator |
| `echo` | Sum of the emission-component flux fractions times their adopted responsivities |
| `zp` | Multiplicative response calibration for this filter |
| `pivot_over_mean` | Flux reference used to fit the light curve divided by the SDSS mean used in this diagnostic |
| `U`, `V`, `W` | Dimensionless continuum variance, continuum–echo covariance and echo variance for this observing window |

In the archived experiment the seeing term removed in flux units was
γ times the host fraction, the light-curve flux reference and the centered
log seeing in the band. The two RMS estimates use the matched-night variance
minus the mean quoted variance and the signed adjustment derived from
stars. A band needs a positive mean and excess, at least ten registered
nights and a noise variance between zero and 0.15² times the squared mean.
The archive adapter applies the saved object gate. It checks both series
for support of at least 15 measurements in 0.04 dex rest-wavelength cells,
iterating this cut with the two-band requirement before intersecting the
two masks. A supplied CSV already represents the selected sample.

Use `cadence_terms(rest_days, tau, r, wavelength_ratio)` to construct
`U, V, W` for a band from the accepted observing times in the rest frame.
The timescale τ is in rest-frame days and r is the short-pole ratio. The
calculation projects the covariance onto all distinct pairs of observation
indices in that band. It keeps the original model's 45/55 split, two
short poles, long timescale and 68-day echo. The archive stores these
moments on its reference calendar. A new study should recompute them if
clipping or the observing times change.

With x = λ / 2500 Å, C the continuum fraction, E the echo gain, P the
flux ratio and Z the band calibration, define

```text
K(a) = Z P sqrt(C² U + 2 C E x^(−a) V + E² x^(−2a) W)
R_mix = seeing_rms / K(a)
R_stationary = R_mix sqrt(0.45 x^(−0.825) + 0.55 x^0.675)
```

Use the same a for the whole sample. Solve for a by equating it to
the fitted slope of log R_mix against log x with a separate intercept
per quasar. Only the line term in K depends on a. Each redshift and
luminosity group then has its own measured diagnostic slope. The
measurement is conditional on the spectral decomposition, timescales,
response law, flux reference and calibration. Avoid another host
subtraction since both C and E already use total flux in the denominator.

### Matching and uncertainties

Compute M₂₅₀₀ by subtracting a fiducial flat ΛCDM distance modulus with
H₀ = 73.6 km s⁻¹ Mpc⁻¹ and Ωₘ = 0.3 from `m2500`. The input magnitude
already includes the rest-frame convention. No additional redshift factor
enters. This is a label for matching and no cosmology is fitted.

Inside each displayed redshift bin, group quasars by floor(z / width)
and the exact subset of usable filters. The default width is 0.02.
In a cell of size n select floor(n / 3) objects at each extreme and
the same number around the median rank. Quasars left over are dropped.
Use each group's median absolute magnitude for the horizontal coordinate.
Weight individual slopes by the sum of squared deviations of log wavelength
about each quasar's mean. This gives the same corrected slope as a
regression with one intercept per quasar. Use identical weights for the
observed and fitted comparison slopes. The green wavelength curve uses
a median while the green luminosity points use these matched weights.

The luminosity errors use common plate resamples across all three groups.
They condition on the group assignments and the transfer. The archive
uses the parent set of plates, and a supplied CSV uses its own set.
The wavelength panels resample plates separately within each redshift
bin and re-estimate the normalization each time. The options `--draws`
and `--wave-draws` control the two bootstrap sizes. Neither procedure
propagates systematic uncertainty in host light, epoch censoring,
responsivity, or the noise model.

The archive adapter uses the object table `tables/source592.csv`, the
intrinsic magnitude in `tables/extend431_30000_plus546_low727.csv`,
`tables/band592_inputs.npz` and the arrays `inputs/all651.npz`,
`inputs/moments593.npz` and `inputs/ratio662.npz`. It checks IDs,
band order and redshifts before computing the curves. All inputs and
derived tables and plots stay outside Git.

## Matched light-curve kernels

Run the model comparison on the per-band tables from the same reduction.
The optional third input adds illumination and independent disk variability.
Omit it to compare just the single process with the two-process model.

```sh
python scripts/plot_continuum_timescales.py \
    --one output/qvc_stability/tables/one760.csv \
    --two output/qvc_stability/tables/bands746.csv \
    --physical output/qvc_stability/tables/bands_physical768.csv \
    --draws 4800 --redshift-draws 2400 --paper \
    --output plots/continuum_timescales
```

The `--paper` option leaves the wavelength heading and method note to
the caption. Without it the standalone plots include those labels.
Each table has one row per usable `oid, band` pair. Include `plate`, `z`,
`rf` (rest-frame angstroms), `eta` (the fitted wavelength exponent), and
`U, V, W`. These last three columns give the continuum variance, the
continuum--line covariance and the line variance for the actual dates.
Compute each using the corresponding kernel at unit variability amplitude
and zero common wavelength exponent. The cadence calculation subtracts
the average symmetrized covariance over all distinct epoch pairs from
the zero-lag covariance. The illumination model also needs its stationary
continuum RMS response `B` at zero common exponent, normalized at 2500 Å,
and its variance fraction `frac` before smoothing. This diagnostic uses
the fixed 55 percent slow component. Its actual fraction after smoothing
can be larger. The one-process cadence helper accepts `one_driver=True`.

The two-process file supplies the shared measured RMS `obs` after noise and
seeing treatment, flux reference `fac`, band calibration `Z`, continuum
weight `c` and line response `g`. If another file includes these columns,
the values must agree. Membership and wavelength coverage are checked
before the comparison. Ties at z = 0.44 are outside the strict split.

To estimate a continuum amplitude, write x = ln(λ / 2500 Å). A single
color e learned on other plates gives a line weight h = g exp(−e x).
Divide the measured RMS by Z fac sqrt(c² U + 2 c h V + h² W). The object's
fitted eta enters only the comparison curve. The cadence and line
corrections use the fitted kernel and timescales, so this is a conditional
consistency check. An independent forecasting test would withhold epochs.

- `_mix` compares the inferred and fitted continuum shapes after
  standardizing the mixture and smoothing to their 2500 Å values.
- `_full` multiplies both curves by the wavelength-dependent stationary
  response. This exposes curvature that the fitted power-law exponent
  alone does not describe.
- `_eta` shows the measured and fitted slopes with identical wavelength
  leverage and a free intercept for each quasar. The median fitted
  exponent is a separate reference. Redshift groups are diagnostics only.

For each wavelength panel the gold line uses the median fitted exponent,
with equal weight per quasar. Compute two reduced chi-squared values,
one for each set of bin medians relative to that line. The difference
vector d has entries yᵢ − (λᵢ / 2500 Å)^median_eta. The full covariance C of
d comes from resampling plates together across wavelengths. Recompute
the normalizations, amplitude medians, log wavelength medians and common
exponent on each draw. Form dᵀ C⁺ d divided by the numerical rank of C.
No slope or intercept is optimized against the final binned differences.
Only resamples with all cells populated enter C. If there are too few
draws or the statistic is undefined, the figure omits the number. The
summary tables include the rank and number of usable resamples for each
curve. The statistics measure departures from a common power law,
conditional on the fitted inputs, group definitions and calibration.
They do not test the full light-curve likelihood or give calibrated
model-selection probabilities.
