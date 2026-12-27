# Production fixes ledger

Purpose: keep one branch that carries every bug fix, so that no fix made on a
side branch is forgotten.

- Branch: `production/all-fixes` (local worktree `../qvc_wt_production_fixes`).
  **Private, never pushed.**
- Built on 2026-12-14 from integration/qvc-pipeline (5fb247a9, committed
  state) plus a merge of the GPU Hubble-fit line (026c88ce, the commit the
  current production Hubble fits run), then the reviewed or pending fixes below.
- Rule: every bug fix made on any side branch is added here and cherry-picked
  onto production/all-fixes once reviewed; status is updated when a fix is
  reviewed, merged upstream, or used in production runs.

Commits on top of 5fb247a9: 26555607 (merge of 026c88ce), bdb25793, 2b38c1a0,
ff41e28f, c2206383 (cherry-picks with `-x`, in that order), 6f53208d (test
double of the zero-point flag tests accepts the parquet row filters that the
pipeline line's object-id loader now passes; test-only, needed after the merge).
Added 2026-12-14 (afternoon): ee9025aa (gap_aligned_bins edge fix, partial
cherry-pick of 4c90afe5), 3460b755 (subtraction-test module with the
component-echo fixes), 82fa6c76 (finite-value mask in the light-curve
covariance summary). Independent review of these three (2026-12-14): base
and ee9025aa accepted; 3460b755 and 82fa6c76 accepted with changes, made in
e1298253 and 3acb23a7 (subtraction test) and f761a432 (summary medians).
Head: f761a432. Tests at f761a432 (same files plus the new tests): 292 passed, 0 failed; test_end_to_end.py not collected (missing modules).

Tests after these three (laptop, JAX 0.6.2 env): 284 passed, 0 failed over the
changed-module test files plus the four fix-test files; test_end_to_end.py not
collected (missing jaxqsofit / jaxsedfit, pre-existing).

Tests (2026-12-14, laptop, env with JAX 0.6.2): 1739 passed, 55 failed, 11
files not collected (missing jaxsedfit, jaxqsofit, rich, textual in that env).
54 of the failures also fail on 5fb247a9 and/or 026c88ce (agn pivot
checkpoint, run_demo needs xonsh, LF-comparison launcher, sfitspectra, tau_z
float equality on the Hubble line); the one new failure after the merge
(zero-point resume test) is fixed by 6f53208d.

Merge of the GPU Hubble-fit line (commit 26555607 on production/all-fixes):
two conflicts, both resolved without a choice of scientific behavior.
`fit_light_curves.py` (Laplace Hessian): the Hubble line carries the original
Laplace commit (same patch as the one already in the pipeline line), which the
pipeline line later replaced with the reviewed per-variant exact /
finite-difference Hessian; kept the pipeline version.
`multiband_generate_lc.py`: docstring only, kept both paragraphs.

## Fixes

| Fix | Files | Original commit, branch | On production/all-fixes | Code line that needs it | Review | In integration/qvc-pipeline / PR to preview | Results the bug affected |
|---|---|---|---|---|---|---|---|
| Hubble selection term: numerically stable integrals when the (s, t) measurement covariance is nearly singular (correlation near +-1 gave isolated wrong values, some log-probabilities above 0) | `src/qvc/hubble/hubble_eiv_lf.py`, `src/qvc/hubble/hubble_eiv_jax_gpu.py`, tests | 08a76c1d, claude/fix-selection-numerator-dec14 | bdb25793 | GPU Hubble-fit line | independently reviewed 2026-12-14: "accept with minor changes" (same integral rule confirmed on 24,000 random inputs to 1.4e-11) | not in integration (the selection term lives only on the Hubble line); no PR | all Hubble fits with the selection term. Measured so far: refit of the clean + low z baseline with this fix gives the same result as the production code (Om0 0.133 vs 0.132, ln Z 99.42 vs 99.42), so the numerics bug did not bias that fit |
| Hubble selection term: finite gradients at singular covariances (safe square roots, var_s = 0 guard); author's response to the review above | `src/qvc/hubble/hubble_eiv_lf.py`, `src/qvc/hubble/hubble_eiv_jax_gpu.py`, tests | b8c1aead, claude/fix-selection-numerator-dec14 | ff41e28f | GPU Hubble-fit line | not reviewed | no; no PR | gradient-based fits (NUTS, MAP) with the selection term at degenerate covariances |
| Light-curve summary: (log sigma, log tau) correlation from the sample moments; before, the percentile-based ratio was capped at 1 - eps and gave exactly degenerate (s, t) error ellipses | `src/qvc/light_curve/multiband_fit_utils.py`, tests | a2336d99, claude/fix-selection-numerator-dec14 | 2b38c1a0 | both lines (the summaries are made by the light-curve pipeline; applies cleanly to integration) | independently reviewed 2026-12-14: "accept with minor changes" | not in integration; no PR | all Hubble fits using these light-curve summaries; existing catalogs need corrected covariances (re-summarize from the stored draws). Correlation was inflated for 79% of objects and clipped for 13%; refits with corrected inputs are running |
| Light-curve summary: rank-based correlation (Spearman, converted with 2 sin(pi r_s / 6)), replacing the moment correlation of the row above; author's response to the review | `src/qvc/light_curve/multiband_fit_utils.py`, tests | cc2a09f0, claude/fix-selection-numerator-dec14 | c2206383 | both lines | not reviewed | no; no PR | same as the row above |
| Subtraction ("flat or tilted") test: count component-echo light in the run's kept fraction; base-10 responsivities, per-band line factor, per-row checks (before, the "this run" panel of echo fits equaled the lines-constant limit) | `src/qvc/hubble/subtraction_test.py`, `tests/test_subtraction_test.py` | a0ce866d and 0a15b65a, claude/fix-subtraction-test-echo-dec14 (on f85a496e of feat/diagnostic-plots) | 3460b755: the standalone module as of 0a15b65a (no qvc imports; one docstring path shortened) and its tests minus the hubble_fit hook/CLI tests, the band-ratio / variability-curve reader checks and the reference-figure regression. Not brought: hubble_fit wiring, band_ratio_test.py, variability_curve.py, style sheets | analysis scripts importing the module; feat/diagnostic-plots line | 3460b755 accepted with changes (review 2026-12-14), made in e1298253 (no silent lines-constant fallback: empty component_echo entries with only non-finite responsivities are left out or raise MissingInput; missing delta_log_amp_line_<b> in every band raises, in some bands drops those bands with a warning; a fit without echoes is labeled so) and 3acb23a7 (lines-constant panel removed, value kept only as `lines_constant_limit`; untracked plots/ fallback paths removed; no default style sheet, matplotlib defaults without warning, since src/style_default.mplstyle is not tracked on this branch); these two not yet reviewed | no; no PR | flat-or-tilted slopes of fits with component echo |
| `gap_aligned_bins`: restart edge after a first large gap of at most half a bin (180-182.5 d) put at the middle of the gap (before, first-cluster epochs moved into the next bin or `np.digitize` raised on non-monotone edges) | `src/qvc/light_curve/variability_metrics.py`, `tests/test_gap_aligned_bins.py` | 4c90afe5 (bug-fix hunk only), feat/gs-gate-statistic | ee9025aa | both lines (binned chi-square variability gate) | accepted (independent review 2026-12-14) | merged to preview (PR #46); not in integration | none measured: on the raw g-band epochs (SDSS, and SDSS+PS1+ZTF) of all 39,2xx local Stripe 82 objects the shortest first >180 d gap is 234 d, so 0 objects of the parent selection (38,825) and of the nov20 sample (7,376) are in the affected range (raw epochs, before the pipeline's cleaning) |
| Light-curve summary: drop non-finite draw pairs before the percentile widths and the rank correlation of (log sigma, log tau); fewer than 4 finite pairs gives correlation 0 (before, one NaN draw gave a silent NaN covariance) | `src/qvc/light_curve/multiband_fit_utils.py`, `tests/test_lc_covariance_summary.py` | new on production/all-fixes (follow-up to c2206383) | 82fa6c76, f761a432 | both lines | 82fa6c76 accepted (review 2026-12-14); follow-up f761a432 (medians and widths of every summary parameter from its finite draws; all-finite draws bitwise unchanged) not yet reviewed. The legacy column `log_sigma_uv_log_tau_uv_rf_cov_psd_old` (psd_cov_from_samples, moment covariance, still NaN with a non-finite draw) is a candidate for removal | no; no PR | light-curve summaries whose posterior draws hold a non-finite value (count not measured) |
| Requeued spectral-fit tasks: `--skip-finished-tasks` lets a requeued task whose chunk catalog exists exit without refitting. Currently an option; project rule says bug fixes are unconditional, so it still has to become the default | `hpc_scripts/sfitspectra.xsh`, tests | ffbab98b, claude/hostdust-switches-dec14 | **not applied** (listed only; make it the default first) | pipeline line | not reviewed | no; no PR | requeued spectral-fit tasks (refit work, possible duplicate rows) |
| `f_host_2500_psf` uses the PSF host-capture law of the fitted config (was always the circular law, wrong for `gaussian_fit` fits; circular fits unchanged bit for bit). FWHM still fixed at 1.4″ (open question); catalog attribute `f_host_2500_psf_capture_model` does not yet name the law | `src/qvc/spectra/fit_spectra_jaxsedfit_joint.py`, `tests/test_fit_spectra_jaxsedfit_joint.py` | ca994e2f, claude/f-host-2500-psf-law-dec15 | fe00f29d (2026-12-15) | joint spectral fit, derived column only (not in the likelihood) | diff read by the main session; 6 tests pass, 2 Gaussian tests skip with the production jaxsedfit; no separate reviewer | not in integration; no PR | none for circular fits; `f_host_2500_psf` of existing `gaussian_fit` fits is stale until recomputed |
| Laplace spectral fits: convergence judged in units of the posterior widths (before, the raw gradient limit of 1 rejected converged fits with tightly constrained parameters), Newton refinement where L-BFGS-B stalls, up to eight starts when none of the first four converges; QVC accepts and records four to eight starts | jaxsedfit `fitting/refinement.py`, `fitting/core.py`; `src/qvc/spectra/fit_spectra_jaxsedfit_joint.py`, tests | jaxsedfit d9baedf on local `integration/qvc-pipeline`; QVC part new on production/all-fixes | this commit | pipeline line (spectral fits) | not independently reviewed; replay of 120 saved AGN fits on Bouchet, 23 Dec: see the investigation log | jaxsedfit part yes, QVC part no; no PR | disk and current MAP runs of 22 and 23 Dec 2026: 391 fits ended with "No certified Laplace mode". Finished fits stay valid. New fits carry `scaled_gradient` in the start records |
| Spectral fits: smooth lookup of the host fiber capture table (before, linear interpolation with a slope jump at every grid point) and a stellar velocity kernel that falls smoothly to zero (before, a hard floor with a cusp). Both put false minima in the likelihood where Laplace fits stop without converging | jaxsedfit `context/spectral_data.py`, `model/sed.py`, `spectral/model.py`, tests | jaxsedfit 93da0be on local `integration/qvc-pipeline`; no QVC code change | this commit | pipeline line (spectral fits) | not independently reviewed; replay of 120 saved AGN fits on Bouchet, 23 Dec: 59 of 60 failed fits recovered (37 without), 56 of 60 passed fits unchanged within 0.08 sigma | no; no PR | adopted by Isaque 23 Dec 2026. Fits made with it carry `smoothed_model_kinks` in `convergence_check.json`. Earlier fits stay on the unsmoothed model |

## Candidate fixes found on other branches

Scan of 2026-12-14 over all local branches and over commits since 2026-11-20
mentioning "fix" (patch-id comparison with `git cherry`, ancestry checks and
`gh pr list`). Commits titled "review fixes" on unmerged feature branches
belong to that feature and are not listed.

| Fix | Commit, branch | Where it stands |
|---|---|---|
| Light-curve fits: memory stays flat for parallel NUTS chains on CPU-limited jobs (PJRT_NPROC) | ddddeb91, fix/nuts-cpu-memory-leak | in integration (so on production/all-fixes); PR #42 merged to preview |
| Light-curve loader ignores survey-file columns that collide with the catalog merge | 227ad580, fix/loader-extra-columns-preview | in integration (same patch, 5fb247a9); PR #52 open to preview |
| MAP starts: review fixes (non-finite starts, resume guard, stable columns) | 1ecd52b3, claude/map-multistart-default | in integration (c1b54882); PR #43 merged |
| `gap_aligned_bins`: restart edge after a short first gap put at the middle of the gap (before, edges could decrease and `np.digitize` could raise; affects the binned chi-square variability gate) | 4c90afe5, feat/gs-gate-statistic | merged to preview (PR #46); not in integration or the Hubble line; fix part on production/all-fixes as ee9025aa (see Fixes) |
| EIV L2500 predictor and per-object distance modulus: NaN instead of errors for objects without usable inputs | 9813f49a, fix/l2500-posterior-predictor (also feat/eiv-likelihood) | merged to preview (inside PR #35); the predictor code is not in integration or the Hubble line, so nothing to fix there |
| Lag diagnostic plots: draw component-echo lags (Balmer-continuum shared lag, L2500 fallback) | f8754054, claude/fix-lag-diagnostic-plots | **not in integration, not in preview, not on production/all-fixes**; applies cleanly to production/all-fixes but also adds an optional `bin_means` feature; not reviewed |
| Pin jaxsedfit to the last commit compatible with JAX 0.6.2 | 9b6bacfa, fix/preview-tests | merged to preview (PR #38); not in integration. Environment pin, conflicts with the machines' jaxsedfit integration branch; do not cherry-pick |
| Tests: AGN pivot checkpoint and LF-comparison launcher tests | c49378b3, 138554cd, fix/tests-agn-pivot-and-launcher | PR #37 closed; test-only; not in integration (see test results) |

## Not applied, with reason (2026-12-14)

| Fix | Commit | Reason |
|---|---|---|
| Lag diagnostic plots: component-echo lags | f8754054 | bundles an optional `bin_means` feature; not reviewed |
| Requeued spectral-fit tasks: `--skip-finished-tasks` | ffbab98b | still an option; to be made unconditional before it is applied |
| EIV L2500 predictor / distance modulus NaN for unusable inputs | 9813f49a | the predictor code exists only in preview, not on this branch |
| jaxsedfit pin for JAX 0.6.2 | 9b6bacfa | environment pin that conflicts with the machines' jaxsedfit branch; must not be applied |

## Requested optional analysis tools, 15 December

| Commit | Scope | Verification |
|---|---|---|
| 42b99dd9 on private production/all-fixes | User-requested AGN-only selection prediction in experiments/hubble_gpu_evidence/run_nss.py. Default sampling unchanged. No historical outputs replaced. | 21 tests passed. Two saved-input replays matched the prototype. A 40-object smoke test verified the NSS handoff. Full selected w0wa validation and deployment remain open. |


## 18 Dec 2026 — Full response spectral default

Adopted locally for fresh spectrum + SED fits on integration and private production. See [baseline settings](baseline_settings.md#spectral-fits) for model choices, dependencies and pilot settings. Preserve historical bundles and explicit variants. Deployment to compute hosts is pending. No light-curve or Hubble likelihood changes.

### JAXSEDFit production update

Both local JAXSEDFit checkouts use `integration/qvc-pipeline` at `729587d`. New configurations default to the SDSS 5% floor, all-component tilt, extended dust and 16 starts. [Linearized Laplace](https://github.com/burke86/jaxsedfit/pull/195) builds on [multistart](https://github.com/burke86/jaxsedfit/pull/194). Paired perturbations preserve MAP medians. Keep NUTS for final inference. The combined implementation passed 33 focused tests and 13 additional I/O tests.

## 2026-12-22 — Default spectral priors

New joint spectrum and SED fits use one total AGN dust screen for the disk,
AGN lines, Fe II and Balmer continuum. Its E(B−V) follows a half Student t
with four degrees of freedom and scale 0.03, truncated at 3. The host and
torus retain the host screen, with density flat below 0.01 and proportional
to 1/E up to 1. Host dust contributes zero to disk A2500. Legacy bundles
keep their original model. Keep their catalogs separate.

The intrinsic long-wavelength disk slope has a normal prior with center
−2.33 and scale 0.30 truncated to [−2.7, −1]. The natural log of bend width
has a normal prior with center ln(1.25) and scale 0.50, truncated to physical
widths from 0.1 to 10. The full-response settings remain in effect.

For the overnight timing comparison use
`--fit-method optax+nuts --optax-steps 5000 --nuts-chains 1 --nuts-warmup 500 --nuts-samples 500`.
No prior preset is needed. Four full optimizations (default seeds 3, 13, 23,
33) run inside one JAXSEDFit call with no preliminary screen. This also applies to fresh fits on resume. Inspect the per-start loss record, late loss
change and selected seed. One chain cannot establish between-chain convergence.
The new priors still need a scientific recovery comparison.

## 2026-12-25 — Default bend priors

Decided by Isaque. New joint spectrum and SED fits use a bend location prior of
Normal(900, 500) Å on 500 to 1500 Å (center was 1000 Å) and a normal prior on
the natural log of the bend width with center ln(0.9) and scale 0.70 on widths
0.1 to 10 (was ln(1.25) and 0.50). QVC now sets both explicitly, and the
JAXSEDFit defaults on `integration/qvc-pipeline` match. Fits made before this
date use the old priors; keep the two apart when comparing.

## 2026-12-25 — Default Gaussian PSF host response

Decided by Isaque. New joint spectrum and SED fits use
`galaxy.psf_host_response = "gaussian_fit"`, the host fraction recovered by a
Gaussian PSF fit, in place of the circular aperture law. QVC sets this for every
new fit and stops if JAXSEDFit lacks the option. JAXSEDFit
`integration/qvc-pipeline` now carries the option with the same default. Saved
fits without the setting still load as circular. State which law older fits used.

## 2026-12-25 — Jeffreys priors and the targeting correction in the Hubble fit

Requested by Isaque. `src/qvc/hubble/conditional_population.py` holds the flat
ΛCDM fit that integrates over each light curve and divides by the integral of
the recorded target contrast (the selection correction). The denominator tables
come from `conditional_eiv.py`, committed earlier.
`src/qvc/light_curve/jeffreys_prior.py` holds the Jeffreys prior in
ln σ_UV and ln τ_UV for any variability covariance.

`light_curve_summary` offers `jeffreys` (alone) and `jeffreys_tau_population`
(multiplied by a lognormal at 940 d with 0.55 dex, the default). The matched
MAP and NUTS spectra comparison of 24 Dec used the second. Both affect only the
light-curve prediction, its residuals and its RMS. Neither enters the
likelihood that gives Ωm.

Checks on the saved 1,777-AGN inputs, kept outside Git: per-AGN likelihoods and
residuals agree with the research code to 1e-13, and four-start refits return
Ωm 0.2728 (MAP spectra) and 0.2881 (NUTS spectra) as before. The Jeffreys prior
agrees with the research grids to 1e-5 for five real light curves.

Not included: the two-DRW light-curve model and the adaptive light-curve
integration that build the numerator tables.

## 2026-12-26 — Selection correction for quality cuts, and the expected bias of the Hubble plot

Requested by Isaque. All of this is off unless a caller passes cuts. No cut is
adopted and no default threshold exists.

- `src/qvc/hubble/host_cut.py`: pass probability of the host-fraction cut, in
  four forms (from local branch `claude/host-cut-correction`, unchanged).
- `src/qvc/hubble/quality_cuts.py`: any set of cuts. Host fraction, A2500 and
  spectrum chi-square change both integrals. Light-curve S/N changes only the
  normalization, because the light curve itself fixes the label.
- `src/qvc/hubble/expected_bias.py`: Delta per AGN for the plotted distance. It
  is a plotting quantity and does not enter the Ωm likelihood. Its light-curve
  term assumes a Gaussian light-curve likelihood.

Checks on the saved NUTS inputs of 23 Dec (1,858 AGNs), kept outside Git.
Four-start refits return the saved Ωm: 0.482 for S/N >= 5 and spectrum
chi-square <= 1.3, 0.570 for host fraction < 0.2 (logistic form), 0.449 without
cuts. Delta agrees with the research code to 1e-8 mag.

**Not reliable:** the combined host fraction and A2500 cut. With the S/N and
spectrum cuts, its corrected Ωm sits at the 0.99 limit, a larger rise than in
any of 228 mocks. Cause not established. Do not quote that Ωm as a result.

## 2026-12-26 — Selection correction for light-curve LOO and SED chi-square cuts

Requested by Isaque. Off unless a caller gives a limit. No cut is adopted.

- `fit_quality_cuts(table, loo_max=None, sed_max=None)` in
  `src/qvc/hubble/quality_cuts.py` cuts on `loo_chi2_eff` and
  `sed_reduced_chi2_ref`. SED chi-square changes both integrals. LOO changes
  only the normalization, because the light curve itself fixes the label.
- `vary_slopes=True` lets the dependence of passing on variability change with
  magnitude, redshift and number of epochs. Off by default.

| Limit | Status |
|---|---|
| LOO <= 1.1 | Usable. Corrected Ωm within 0.01 of no cut in simulated light curves. |
| SED chi-square <= 5 | Usable. The change on the real sample is within random removal. |
| LOO <= 1 | Not usable. Rejects 44% of light curves that follow the model exactly. |
| SED chi-square <= 1.5 | Not usable. Real Ωm rises from 0.45 to 0.65 or more after the correction, cause not established. |

The SED simulations were simplified: the pass label came from assumed
dependences on variability and the m2500 error, and the SED fits were not
simulated. The LOO simulations have no optical targeting.

**Still open:** a made-up mismatch between the light curves and the model
lowered the median simulated Ωm from about 0.33 to 0.12 without any cut (extra
nightly scatter of 5% of sigma, true errors 5% below the quoted ones on average
with 10% scatter). It was tuned to give LOO values like the real ones. Whether
the real light curves have a mismatch that biases Ωm is being tested. The cuts
and this correction do not address it.

Checks on the saved NUTS inputs of 23 Dec (1,858 AGNs), kept outside Git: tables
for the S/N and spectrum cuts are identical to those of the previous commit.
Four-start refits return the saved Ωm, 0.449 without cuts and 0.482 with the S/N
and spectrum cuts. With the new cuts they return the research values.

## 2026-12-26 — Default host size prior

Decided by Isaque. New joint spectrum and SED fits use one physical prior on the
host half-light radius, log10(R / kpc) ~ Normal(log10 5, 0.25), converted to
arcsec at each redshift with Planck 2018. Before, the prior was
ln(R / arcsec) ~ Normal(ln 3, 1) at every redshift, about 25 kpc at z = 1.
QVC sets the prior for each fit, so the JAXSEDFit default is unchanged. Saved
fits keep the prior they were made with. State which size prior older fits used.

## 2026-12-26 — Default host stellar mass prior

Decided by Isaque. New joint spectrum and SED fits use log10(M* / Msun) ~
Normal(10.8, 0.5) for the total host stellar mass, the same width on both sides
and no limits. Before, QVC set no prior and used the JAXSEDFit default. Saved
fits keep the prior they were made with. State which mass prior older fits used.

## 2026-12-26 — Point-source narrow lines, hot dust and slope priors

Decided by Isaque, for new joint spectrum and SED fits. QVC sets all three, so
the JAXSEDFit defaults for other users are unchanged and saved fits keep their
own settings.

- `agn.narrow_line_spatial = "point_like"`. Narrow lines are captured like the
  nucleus, no longer like the host, so they stop setting the host size. Total
  narrow-line fluxes such as [O III] now assume no light outside the fiber
  beyond the PSF. On 31 AGNs at z < 0.8 the total [O III] is about half the
  earlier value and the flux inside the fiber is unchanged.
- `hot_lam` (hot dust peak, micron) ~ LogNormal(ln 2.0, 0.35), no limits.
  Before, uniform from 1.0 to 5.5. The running test uses a center of 2.35.
- `pl_slope` ~ normal centered on -2.33 with width 0.15 on the blue side and
  0.30 on the red side, no limits. Before, Normal(-2.33, 0.30) cut at -2.7 and
  -1. Same form as the running test of the slope prior.

Needs JAXSEDFit with `agn.narrow_line_spatial` and `SplitNormal`.

## 2026-12-26 — Balmer continuum strength and velocity priors

Decided by Isaque, for new joint spectrum and SED fits. Set by QVC; off by
default in JAXSEDFit, so saved fits and other users are unchanged.

- Strength: soft limit on the Balmer continuum flux over the disk flux at rest
  3000 Angstrom (or the nearest pixel of the spectrum), both as observed. No
  penalty below 0.3; above, a half-normal penalty of width 0.35 in ln(ratio).
- Velocity: log-normal with the same center, width 0.4 below and 0.3 above in
  ln. The earlier hard limit at 4,247 km/s is removed.

## 2026-12-26 — Input files: spectrum seeing and fit photometry

Decided by Isaque. Two files hold the inputs of the spectral fits. Both are
data, so they stay outside Git. Join them to any QVC table by `object_id`.

**Spectrum seeing: `qvc_seeing_master.fits`** (also `.csv`; `README.md` with it)

- One row for each of the 38,846 AGNs. Use `seeing_fwhm`, in arcsec.
- Copies: `output/seeing_master_dec26/` in the QVC checkout, the project folder
  on the cluster (`claude/seeing_master_dec26/`) and the QVC data directory,
  where the code reads it. Built by `make.py` in the first folder.
- Default for every joint spectrum and SED fit. The fitter reads it from
  `QVC_DATA_DIR` (`--spectrum-seeing-path` for another file) and stops if the
  file or an AGN is missing, a value is not positive, or the plate or MJD
  differs. `hpc_scripts/sfitspectra.xsh` refuses to submit without it and
  `scripts/check_production.py` checks it. `--no-spectrum-seeing` is only for
  objects outside the sample, such as the demo. Resumed fits keep their own.
- Before, the fitter set no spectrum seeing. The run scripts of December 2026
  passed SDSS `SEEING50` themselves.
- `seeing_flag`: 0 SDSS value (29,580); 1 no SDSS value, measured from guide
  images (429); 2 the same for nights before 10 Feb 2010 (642), may still be up
  to 5% too small; 3 SDSS average included zeros, corrected (634 on 8 plates);
  4 SDSS value raised by 5% (7,561), because the guider software of 13 Feb to
  10 Nov 2010 used a too small width factor.
- `sdss_seeing50` keeps the original SDSS value and `seeing_used_dec26` the
  value used by fits up to 26 December 2026.
- SDSS imaging PSF widths (host light in the ugriz photometry, `f_host_2500`)
  and the per-epoch seeing of the light curves are other quantities and do not
  use this file.

**Fit photometry: `fit_photometry.fits.gz`** (also `.parquet` and `.csv.gz`)

- 415,339 fluxes of 38,820 AGNs, exactly as given to the fits. One row per AGN
  and filter in PHOTOMETRY, one row per AGN in STATUS.
- Copies: `output/fit_photometry_dec26/` in the QVC checkout and
  `claude/fit_photometry_dec26/` on the cluster. Built by
  `build_fit_photometry.py` there. Columns in `fit_photometry_columns.csv`.
- Fluxes in mJy, not corrected for Galactic extinction (the fit does that).
  Where `is_upper_limit` is true (WISE W3 and W4 below S/N 3), `flux_mjy` is
  three times the error.
- SDSS fluxes are epoch means on our star-based calibration. GALEX, UKIDSS,
  VHS, 2MASS and WISE keep their published zero points. AKARI and IRAS are left
  out.
- 26 AGNs have no fit photometry: 22 without a usable calibrated SDSS epoch, 4
  lacking one SDSS band. `reason_missing` in STATUS gives the reason.
- A record of the fit inputs. No code reads it by default; the fitter still
  takes its table from `--sed-photometry-path`.

## 2026-12-26 — Tighter hot dust prior on the short side

Decided by Isaque, for new joint spectrum and SED fits. The hot dust peak is now
a split normal in ln(micron): center ln 2.0, width 0.15 toward short wavelengths
and 0.35 toward long ones, no limits. It replaces LogNormal(ln 2.0, 0.35) of the
same day. The sampled site is `log_hot_lam`; `hot_lam` is derived from it.

With the wider prior the peak fell below 1 micron in about 7% of 1,907 AGNs,
where the component stood in for Balmer continuum (z > 0.5) or starlight
(z < 0.5). In best fits of those AGNs the tighter side leaves 1 of 23 below 1
micron at z > 0.5 and 6 of 18 at z < 0.5; 19 normal AGNs do not change. In 5 of
the 23, dust reddening rises instead.

Use a JAXSEDFit with "Skip diverged MAP starts": before it, one diverged start
could end the whole fit.

## 2026-12-27 — Galaxy velocity sampled in units of its prior width

Decided by Isaque, for new joint spectrum and SED fits. The prior on `gal_v_kms`
is unchanged, Normal(0, 150) km/s. JAXSEDFit now moves it in units of 150 km/s,
as `gal_v_kms_std`, and still saves `gal_v_kms`. No QVC setting is needed; the
change is in JAXSEDFit cebc29c.

In raw km/s the unit floor on the Laplace curvature kept NUTS steps near 1 km/s,
so the chains did not mix, and Laplace draws of `gal_v_kms` had a width of at
most about 1 km/s. In a test on 48 AGNs with four NUTS chains, the R-hat of
`gal_v_kms` is above 1.05 in 1 fit instead of 47. For `m_2500_dereddened` the
count is 7 instead of 11, with a median change of 0.000 mag. Most AGNs of that
test were chosen for prior problems.

Older fits: do not use their `gal_v_kms` width. Best-fit values are unaffected.
