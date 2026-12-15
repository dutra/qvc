# Predicting the effect of variability selection

Use `run_nss.py --predict-selection` for a quick AGN-only comparison starting from a completed selection-off run. The ordinary sampler stays unchanged when the option is absent. Predictions are approximate. Confirm final evidence claims with full selection-on fits.

## Inputs

Run in a tmux window with the usual GPU evidence environment. Use the work directory that generated the original posterior. For each model it contains the prepared `static_<target>.npz`, `meta_<target>.json` and `ids_<target>.txt` in exactly the same object order. The preparation step in `check_ll.py` now saves the IDs. Provide the selection-off NSS NPZ and its original JSON sidecar. The selection table must cover all fitted IDs and use the same gate, measurements and pass definition. A larger table is fine because the loader matches by ID.

The supported targets are `lcdm` and `w0wa` with constant alpha, H0 fixed at 73.6, tau redshift coefficient fixed at zero, sampled log_f and the baseline seven other nuisance parameters. The estimator uses the prepared box priors and early dark energy guard. It uses float64, the true-x numerator, adaptive quadrature with nine nodes per axis and the moment approximation. It handles the variability selection likelihood. Additional quality cuts still need their own selection assessment.

## Example

From the repository root, set GPU_WORK and the gate file location in the environment and pass the actual posterior filename.

```sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export QVC_EIV_TAU_Z_FIXED=0
python experiments/hubble_gpu_evidence/run_nss.py lcdm \
    --predict-selection "$GPU_WORK/$OFF_FILE" \
    --selection-table "$GATE_FILE" --seed 1 --tag _screen
```

The table may also be specified through `QVC_EIV_SELECTION_TABLE` for prediction. Omit the prediction flag for an ordinary run. Use different tags for different tables or settings. The output name includes the source stem and prediction seed. Repeating the same name replaces the prior prediction.

For an all-redshift sample concentrated at low matter density, `--omega-shape 3` proposes more draws there. The default of 1 samples uniformly across the matter-density prior. The weight calculation accounts for the proposal in either case. Choose a different seed for independent repetitions.

## Estimator

1. Measure the log likelihood change on `--training 160` selection-off draws. Regress the nuisance parameters on distances and scatter, then use the estimated change to move the proposal.
2. Evaluate `--candidates 32768` cheap candidates. Form sampling probabilities from the estimated selected likelihood times prior divided by proposal density, raised to the power 0.85.
3. Systematically resample `--checks 640` points and evaluate the full selected likelihood at each distinct point. Each occurrence contributes the selected likelihood times prior divided by the proposal density, candidate count and sampling probability. Average these contributions for the evidence and normalize for posterior weights. Repeated rows are combined.

## Outputs and checks

The separate `prediction_*.npz` contains `points`, `weights` and `labels`. Use the weights in summaries and plots. The JSON contains weighted percentiles, approximate log evidence, effective sample sizes, maximum weight, evaluation count, settings and input hashes. No nested-sampling error estimate applies. Check several seeds and increase the proposal pool and checks if estimates drift. The warning at an effective count below 100 or maximum weight above 5% is a diagnostic heuristic. Even apparently healthy weights can miss a mode.

New runs record input hashes. Changed files cause a mismatch. For older runs without hashes, verify the source object order and configuration separately. The warning and `source_hashes_verified` field identify these cases. The historical validation compared three overlapping flat LCDM samples. The w0wa implementation has been checked for numerical agreement with the prototype only.
