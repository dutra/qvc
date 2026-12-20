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
