# Two-DRW light curves

The default, `two_drw_independent`, fits the continuum and six delayed
responses separately for each quasar. This is the narrow-line corrected model
from the 4,990-object analysis. All objects use the same prior parameters.
There is no iterative population update inside these fits.

```sh
python -m qvc.light_curve.fit_light_curves --design "$DESIGN" --output-fit "$FIT"
python -m qvc.light_curve.two_drw --model_variant two_drw_fixed --design "$DESIGN" --output-fit "$FIXED_FIT"
```

The short entry point avoids initializing JAX. Both commands process one
object and require a C++17 compiler on first use. The compiler reads the
bundled sources and writes to a private user cache. Use a fresh output path.
The older Erlang demo and its batch launchers specify their model explicitly.

## What the design contains

Build a `Design` in `qvc.light_curve.two_drw` and call its `save` method.
The versioned NPZ is the handoff **after** field, colour and photometric
calibration. It does not read an uncalibrated catalogue, infer a targeting
epoch, or convert a previous posterior. Use the same ordered visits for all
columns, sorted by increasing rest-frame time. Simultaneous visits are allowed.

* `time` is elapsed observer days divided by $1+z$. `band` indexes
  $u,g,r,i$ in order, starting at zero. `survey` uses zero for SDSS and
  the two other noise groups use one and two.
* Divide the signed total PSF flux, its error and jitter scale by the same
  external band flux. Keep negative observations. Keep host and narrow-line
  light in the level. A second subtraction would dilute the variations twice.
  Calibration columns multiply independent unit normal coefficients.
  The initial reference levels only seed the band means.
* The four wavelengths are rest-frame effective wavelengths in Å.
  The response matrix has one row per band. The first column gives continuum
  flux as a fraction of total PSF light. The remaining columns give Mg II,
  C IV, C III], other broad lines, Fe II and Balmer continuum in that order.
  Use `spectral_response` with aligned posterior draws and four filter-integrated
  broad-line shares per band. Subtract narrow flux draw by draw before taking
  medians. The host and narrow lines produce no echo.
* The four contrast columns apply within-band SDSS targeting minus reference
  mean weights. Each sums to zero. Use zero columns for unavailable contrasts.
  `extra_variance` gives the added variance for one common 1% imaging
  contamination component. Set it to zero when inapplicable.
* Supply a positive numeric object identifier and redshift. The isolated
  excursion test protects the target observation and retains corroborated events.

## Continuum and echoes

Let $X$ and $Y$ be independent, stationary, unit-variance damped random walks.
The fraction $f$ and ratio $R>1$ determine their damping times,

$$
\tau_f=\frac{T}{1+f(R-1)},\qquad \tau_s=R\tau_f.
$$

Write $E_a$ for convolution with a causal exponential of mean $a$.
For $x=\lambda_{\rm rest}/2500\,{\rm Å}$, the continuum fluctuation is

$$
C(x)=\frac{\sigma x^{\eta_\sigma}}{\sqrt V}
\left[\sqrt{1-f}\,x^{-f c} E_{d x^{4/3}}X
+\sqrt f\,x^{(1-f)c} E_dY\right],
\quad V=(1-f)\frac{\tau_f}{\tau_f+d}+f\frac{\tau_s}{\tau_s+d}.
$$

Here $c$ is the colour contrast and $d$ is the reference disk response time.
Thus $\sigma$ is fractional continuum RMS at 2500 Å after smoothing.
$T$ is the integral timescale of the unsmoothed mixture. The continuum
integral timescale at 2500 Å is $\tau_{\rm UV}=T/V$.

For centroid $\ell_k$ and responsivity $\eta_k$ the fractional line response
is $\eta_k \sigma\sqrt{(1-f)/V}\,\Psi_k X$. For the first five groups
$\Psi_k=E_{0.65\ell_k} E_{0.35\ell_k}$, a serial convolution. For the Balmer
continuum $\Psi_k=E_{\ell_k}$. Multiply each fluctuation by its PSF fraction,
sum in each band and scale by its fitted mean. The mean is positive. The
linear Gaussian fluctuation model does not guarantee positive instantaneous
flux. A state-space filter evaluates the time-ordered covariance.

The separate comparison `two_drw_fixed` uses $f=0.55$, $R=9$, a fixed
colour contrast and an interpolated disk response. It uses one RMS-normalized
68-day echo with weight half the total of response columns 1 through 4
(zero based). To reproduce the historical total-line convention, supply
its original line fraction in those columns. It has six fitted coordinates.
Its internal magnitude amplitude is converted to fractional flux at output.

## Inference and units

Four independent MAP optimizations under the interim law locate the guide.
Store the initial values, scores, gradient checks and winning index. Curved
tempered SMC uses independent randomized streams and retains ancestry.
Inspect both the stream log-integral difference and the effective number of
original parents. A warning leaves the object in the output. Diagnostics on
the standalone fit cannot certify a subsequent population reweighting.

All times are rest-frame days. The output contains $\sigma$, $T$, both
damping times, $\tau_{\rm UV}$, continuum colour and the fractional
100-day structure function. The default also stores lags, responsivities,
slow variance fraction, timescale ratio, disk scale and colour contrast.
Use `log_direct` for standalone summaries. In the independent model this
uses a 900-day centre with 0.55 dex width and the expected-information
factor in log amplitude and log time, evaluated at reference nuisances.

The two tables use $q=(p_{0:3}-{\tt population\_pivot})/{\tt population\_units}$
with natural-log amplitude, natural-log $T$ and colour in $p$. Columns 1–3
are $q$ and column 4 is log mass with the interim density in $q$ removed
once. For each table sum the masses times the trial population density.
The numerator uses the full light curve, including the targeting information.
The denominator uses the marginal density of the measured contrasts with
the same noise and response model. An empty denominator table calls for
integration over the bounded population support. Additional sample cuts
must be handled in the corresponding conditional selection likelihood.
Never multiply the population likelihood by the standalone prior or
condition on the same targeting measurements a second time. Combine streams
in linear integral units. A common object-specific constant cancels when
comparing cosmologies for a fixed light-curve model.
