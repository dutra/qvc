# Production preflight

Use the private QVC branch `production/all-fixes` and JAXSEDFit `integration/qvc-pipeline` at `729587d8908e8f54d7e33f576afc1be530a589b0`. The generic installation instructions target the public demo. Upstream JAXSEDFit alone lacks the five local changes. Keep the two tested environments separate. Run from the QVC root in a fresh Bash shell for each stage.

```bash
source scripts/production_env.bash
python scripts/check_production.py spectra
```

Repeat the check in the corresponding environment for each row. Sourcing the file sets the source paths, enables float64 and fixes the timescale population evolution coefficient to zero. Override `JAXSEDFIT_SRC` before sourcing if the checkouts are not siblings.

| Stage | Local environment | Checks |
|---|---|---|
| `spectra` | `jaxcpu`, JAX 0.12.1 | Full Response preset, screened MAP, NUTS, input paths and cache presence |
| `light_curve` | `qvc_jax062`, JAX 0.6.2 | Model A imports and ησ prior moments |
| `hubble` | `qvc_jax062`, JAX 0.6.2 | Shared rest-frame timescale population and EIV likelihood import |

## Before submission

- Use the project filesystem on Bouchet. Check bytes and inode quota, the exact object list, calibrated inputs, output prefix and any existing jobs. The local data link is machine-specific. A nonempty cache alone cannot demonstrate complete coverage.
- Check the actual compute environment, including the Python executable and data paths in `hpc_scripts/sfitspectra.xsh`. Verify the loaded JAXSEDFit revision. Local tests cannot check the cluster environment.
- Fresh joint NUTS submissions default to four chains in one task per quasar, four CPUs, 500 warmup steps and 500 retained samples per chain. For a single requested chain the automatic CPU count is one. Keep the fit settings and per-chain diagnostics with the results.
- Put `qvc_seeing_master.fits` in the QVC data directory. Joint fits read the seeing of each spectrum from this file and stop without it. See the [ledger entry](production_fixes_ledger.md) of 26 December 2026.
- The spectral preset is `src/qvc/spectra/full_response.json`. The launcher passes explicit variants through. The optional reference χ² and sub-Lyman extensions are absent in the paired JAXSEDFit checkout. Leave sub-Lyman exclusion off. Unavailable reference χ² columns remain NaN.
- Use a single shared timescale population at all redshifts. The environment sets the stored SED reduced χ² threshold to 5 for pipelines that use that cut. It does not enable an entire tier of cuts. Verify actual membership against the [production cuts](production_cuts.md). Keep the straight Hubble relation as the baseline. The log-cosh alternative requires matched metadata and its own selection calculations. See [the likelihood note](../../experiments/hubble_gpu_evidence/LOGCOSH.md).
- Review sampling diagnostics before scientific use. This preflight performs no fits, submissions or data transfers. It does not validate GPU speed, host availability, convergence or cosmological recovery.
