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
  medians. The host and narrow lines produce no echo. In the independent
  4,990-object fits the calibrated design has one additional response factor
  per band. Multiply the output of `spectral_response` by
  `band_factor[:, None]` exactly once, before saving the design. This factor
  scales the variable terms only. A row of the resulting response matrix
  can sum to more than one. Do not rescale the data, the errors or the host.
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

## Amplitude and colour at 2500 Å

For the independent light curves use $q=(s,t,u)$, with
$s=\log_{10}(\sigma_{2500}/\sigma_*)$, $t=\log_{10}(T/200\,{\rm d})$
and $u=(\eta_\sigma+0.5)/0.22$. Here $\sigma_{2500}$ is the continuum
amplitude parameter, $\sigma_*=0.2\ln(10)/2.5$ in fractional flux, $T$
is the rest-frame driver timescale and $\eta_\sigma$ is the wavelength
exponent of the amplitude. At fixed absolute magnitude $M=M_{2500}$ use
independent standard normal draws $e_s,e_t,e_u$,

$$
\begin{aligned}
t &= t_0 + t_{\rm lum}(M+24) + S_t e_t,\\
s &= (M-M_0-\beta t)/\alpha + S_s e_s,\\
u &= \mu_u + S_u\left(\rho e_s + \sqrt{1-\rho^2}\,e_u\right).
\end{aligned}
$$

Here $S_s,S_t$ are intrinsic scatters in dex and $S_u$ is the marginal
scatter of standardized colour. Fit one `rho_sigma_eta` across all redshifts.
It measures how colour varies between quasars at fixed $M,T$. It allows the
amplitude and colour residuals to correlate without requiring them to be
independent at an arbitrary reference wavelength. It adds no time or
redshift dependence to the colour law.

The last entry in each pilot and starting vector is $\rho$ in $[-0.99,0.99]$.
At zero the uncorrelated law is recovered. Use the joint covariance for
both integrals, selection training and the per-object expected bias.
For the direct distance keep $M_0+\alpha\hat s+\beta\hat t$ with the
marginal colour prior. Conditioning colour on $e_s$ in this prediction
would require the magnitude being predicted.

## Hubble likelihood and sample selection

Use the independent light curves, with the same calibrated observations in
all analyses. Let $x$ contain the measured spectral inputs and design,
$y$ the light curve, and $t=t(y)$ the observed targeting contrasts. For
a retained object write $f_\theta(q\mid x)$ for the conditional population
from the spectral measurements and luminosity function. Use one population
law throughout the redshift range. The light-curve density $L_y(q)$ and its
marginal $L_t(q)$ average over the same nuisance parameters. Define
$a(q,x,t)$ as the probability of passing all separate measurements given
these variables, and $b(q,x,t)$ as the probability of passing the light-curve
requirements given the separate cuts. Then

$$
  p_\theta(y\mid x,t,\mathrm{pass})\ \propto\
  \frac{\int_{\mathcal Q} f_\theta(q\mid x)L_y(q)\,a(q,x,t)\,dq}
       {\int_{\mathcal Q} f_\theta(q\mid x)L_t(q)\,a(q,x,t)b(q,x,t)\,dq}.
$$

Here $\mathcal Q$ is the physical support. This expression assumes that
once $x,t,q$ are given, the separate measurements add no information about
the rest of $y$ beyond their pass probabilities. If the measurement used
to cut is already fully conditioned on, it requires no extra factor.
If the measured label shares additional noise with $y$, the numerator needs
the conditional pass probability given $y$. Calling a cut spectral does
not establish conditional independence. The implemented gate design is
a working approximation. Validate it for each new set of cuts.

* A pass probability independent of $q$ for a separate measurement
  cancels exactly. The measured light curve already determines its own
  pass label. Counting that probability in the numerator would be incorrect.
* Multiply **conditional** probabilities in sequence. Train later cuts on
  earlier survivors. After each separate cut update the weights of the
  possible $q$ values for training. Earlier light-curve cuts are known once
  the light curve is given. They restrict membership only.
* Fit train-only populations and pass probabilities with all objects on
  the same plate in the same fold. Check prediction on held-out plates
  against gates that use observed covariates alone. Refit the calibration
  or propagate its score when estimating uncertainty on differences between
  fits. Individual cut samples and the parent overlap.
* A good match to the pass rate or a smaller fitted matter density does not
  validate a cut. Test paired recovery, bias, redshift structure and sensitivity
  to shared measurement errors independently of the preferred cosmology.

### Computing both integrals

The independent model has a dedicated Hubble handoff. A Gaussian guide $g$
constructed from trial populations puts integration samples where the Hubble
likelihood needs them. The numerator samples a density proportional to
$L_y(q)g(q)$ with the light-curve nuisances retained. Its base weights divide
out $g(q)$ once. The targeting integral draws the same physical support,
using the product of the **conditional** truncated-normal widths in the
proposal density, including for objects without targeting contrasts.
The local proposal can miss the tails when the optimizer tries a very
different population. This can underestimate the denominator and inflate
the likelihood. We therefore also sample a broad proposal over the full
log-amplitude and log-timescale rectangle and a wider Gaussian in colour.
For targeting integrand $f$, proposals $g_1,g_2$ and a fixed function
$0<w(q)<1$, we use
\[
 Z = E_{g_1}\!\left[\frac{w f}{g_1}\right]
   + E_{g_2}\!\left[\frac{(1-w) f}{g_2}\right].
\]
Here $w$ is largest near the local guide. Any fixed partition of this form
gives the same integral. Each contribution uses its own proposal density
and draw count. A nuisance tilt in the first proposal is included in its
weights. This is one targeting correction. A distant candidate population
still needs an independent accuracy check with proposals centred there.

The reporting integration draws are independent of the budget pilots.
Never renormalize the two reporting streams separately. Freeze their
coordinates and weights during all four optimizations.

The following calls take calibrated designs, a matching `SpectralInputs`
catalogue, its unique numeric IDs in the same order, pilot parameter vectors
in `conditional_population.NAMES` order and at least four distinct Hubble
starting points. Construct the pass labels on the entire parent list before
selecting anything.

~~~python
from qvc.light_curve.two_drw.integration import integrate
from qvc.hubble.quality_cuts import Cut
from qvc.hubble.two_drw import population_checks, fit_samples

checks = population_checks(spectra, pilot_parameters)
rows = [integrate(d, c) for d, c in zip(designs, checks, strict=True)]
spectral = Cut("spectrum", spectrum_passes)
host = Cut("host", host_passes)
lc = Cut("LC quality", light_curve_passes, "light_curve")
runs = fit_samples(
    spectra, ids, rows, starts,
    samples={"quality": (spectral, lc), "with_host": (spectral, host, lc)},
    plate=plate, survey=survey,
)
~~~

Each call to `integrate` is independent. Save one record per AGN and reuse
the same records for paired fits. The result of `fit_samples` records the
retained masks, optimizer starts and solutions, plate folds, training fits,
gates and final diagnostics. With no samples specified it fits just the parent.
The direct light-curve prediction continues to come from the standalone fit.

Inspect `integration_ok` on each result. Audit both likelihood integrals at
the **fitted** population and actual cut probabilities. Each stream must have
at least 150 effective original parents, with no parent carrying 4.5% or more
of its weight. The absolute log-integral split must be below 0.10.
These numerical tests apply per AGN. A failed check requires improved
integration and a new Hubble fit with the same membership, including the
training folds. Keep unresolved results provisional. Agreement of two streams
can miss a common mode and does not certify the physical model.

### Repeating a weak integral

The two checks answer different questions. For a Hubble fit, an object
contributes a ratio of two integrals. The numerator includes its measured
light curve. The denominator averages over possible light curves conditional
on the observed targeting data. A separate spectral or host measurement
contributes its pass probability to both integrals. A deterministic cut on
the fitted light curve contributes a probability only to the denominator
for a retained AGN. A standalone distance uses the light curve alone with the reporting prior.
Increasing the number of Hubble parameter samples cannot recover an
undersampled object integral.

Pass the standalone records keyed by numeric ID to `fit_samples` as
`standalone=` to audit the plotted estimator too. The records and likelihood
tables must describe the same cleaned inputs. Older records without the
design fingerprint can be read, but must be regenerated for a linked replay.
The following replaces only the affected tables. The seeds must be fresh.

~~~python
from qvc.hubble.two_drw import refinement_checks
from qvc.light_curve.two_drw.integration import refine_prediction

need = refinement_checks(runs, spectra, ids)
for i, oid in enumerate(ids):
    if oid in need:
        rows[i] = integrate(
            designs[i], need[oid], previous=rows[i], seed=next_eiv_seed
        )

# If standalone was supplied, include every sample in the precision request.
weak = {}
for a in runs.get("predictions", {}).values():
    for oid, stats, flag in zip(a["object_id"], a["stats"], a["flagged"], strict=True):
        if flag:
            weak.setdefault(oid, []).append(stats)
for i, oid in enumerate(ids):
    if oid in weak:
        standalone[oid] = refine_prediction(
            designs[i], standalone[oid], weak[oid], seed=next_prediction_seed
        )
~~~

Repeat `fit_samples` with the same parent, cuts and starts after updating EIV
tables. Read `integration_ok` separately in each fit and prediction. For
a prediction-only update, `prediction_audit` can check the existing solution
directly using spectra in the retained order. The additional distance check
requests refinement when the stream means differ by more than 0.2 mag or
one tenth of the total prediction standard deviation. No light curve is
excluded for a numerical discrepancy.

When the targeting integral alone is weak, the replay keeps the verified
light-curve table, increases the targeting budget up to the supplied limit
and draws both targeting streams again. The stored seeds identify which
integral changed. This avoids repeating a costly light-curve fit because of
a failure in the selection denominator.

For a weak light-curve integral, the replay explores the posterior from four
independently optimized starting points. NUTS or importance pilots inform
the proposal only. In a transformed coordinate $x$, let $h(x)$ be the
frozen mixture proposal and $f(x)$ the target including the Jacobian.
Two fresh sequential Monte Carlo runs bridge $h$ to $f$ through
$h^{1-b}f^b$. The weight increment is $(f/h)^{\Delta b}$. Accumulate
the mean weight at each resampling and track ancestry through all steps.
Remove the guide density exactly once from the resulting measure before
evaluating the population or applying the measurement prior. The observed
frequency of modes in the pilot does not enter the Hubble likelihood.
