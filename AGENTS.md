# QVC experiment priorities

Use one shared intrinsic rest-frame variability-timescale population across all redshifts (T0). Do not fit separate low- and high-redshift distributions or introduce redshift-dependent population parameters. Redshift bins may be used for diagnostics. Keep the same population law and parameters within each joint fit.

For new Bouchet fits, submit one Slurm job array per run with one array task per quasar or injection. Request `--ntasks=1` and one CPU per requested chain. A single-chain fit uses `--cpus-per-task=1`. Run all chains for that object inside the task, using four independent chains in parallel by default unless the user specifies a different count. Preserve separate seeds, checkpoints and diagnostics for each chain. Report object counts, array task counts and chain counts separately.

On Bouchet, submit all ready authorized tasks and let Bouchet manage the queue. Do not impose local limits on running, pending or submitted tasks, including array concurrency caps. Respect scheduler-enforced limits and retry rejected submissions after reconciling the queue and saved results. For priority runs, put them first among the user's queued work using permitted Slurm priority controls. Verify the resulting order and report any scheduler restrictions. Only manage the user's own jobs. Launch and supervise jobs in tmux.

Run and report the requested experiment before its controls. Give the experimental fits, retries and analysis first use of available resources. Keep the input, numerical and convergence checks needed for a reliable experiment.

Use compatible archived controls when available. Missing controls must never delay the experiment, reduce its sample or block reporting. By default, skip new control fits. If the user explicitly requests a control or comparison, complete the primary experiment first, then run the requested comparison. State which conclusions require a control.
