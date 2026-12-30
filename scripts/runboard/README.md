# QVC Runboard

A read-only Textual dashboard using the Monokai Bright palette. Pass a local configuration or specify the job arrays on the command line. It can be closed without affecting jobs or the separate results collector.

From the repository root, open the dashboard in a detached window in the current tmux session.

```bash
scripts/runboard/runboard --config scripts/runboard/experiments.local.json
tmux select-window -t :runboard
```

To install in a fresh checkout use Python 3.12 in tmux.

```bash
cd scripts/runboard
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_board
```

| Key | Action |
|---|---|
| ↑ ↓ | Inspect a task |
| Enter | Show or hide details |
| f | Cycle active, all, queued, ready, failed and other |
| a | Cycle arrays |
| / | Find an object, job, phase or compute node |
| Esc | Reset filters |
| n | Switch configured experiments |
| r | Fetch an updated snapshot |
| ? | Show help |
| q | Close the viewer |

## Other experiments

For another set of zero-based Slurm arrays, supply each job ID and task count. A separate window keeps the original dashboard open.

```bash
RUNBOARD_WINDOW=other scripts/runboard/runboard --host bouchet --jobs 123456:200 123457:200
```

For named experiments create an experiments.local.json file containing a JSON array of experiments. Pass the file with --config. Each experiment has a title, SSH host (or local), refresh interval in seconds and runs. Each run needs job, key, name and count. Optional first gives the initial consecutive task index. Only use a common sample if the task order is identical across arrays. The read-only probe uses the signed-in account's squeue and sacct. SSH must already work in batch mode. No installation on the remote host is required beyond Python 3 and Slurm.

Paths under root are relative to the remote login directory. The optional sample CSV supplies id, z and faint in array order. An optional results CSV uses arm and id, with optional div and depth. Each row must be a validated result. Without results, Slurm COMPLETED counts as ready. Other includes jobs missing from accounting and unverified completions. Ready counts do not certify convergence. The local analysis CSV is relative to the configuration file and supplies arm, dA and dm for the optional paired medians. These can lag the remote results.

The progress reader looks for .out and .err files with log_pattern under log_dir. It recognizes FAST16, WIN16 and tqdm stages. Supply steps keyed by total iteration count and warmup and draws for a contiguous NumPyro progress bar. The displayed ETA covers only the current stage. During adaptation that estimate can fluctuate. Log age is based on file modification time at refresh. Stale logs may reflect buffered output or compilation. The monitor preserves its last snapshot if SSH fails. Use --offline for cached data.

A local JSON feed can also be displayed by specifying snapshot relative to the configuration file instead of using SSH. Provide an object with at (Unix time) and tasks (one row per task with job as a string, index, code, and optional oid, phase, n, total, elapsed, eta, verified). The run definitions must match the task job IDs. Set verified to true for finished results. The feed is reread at the configured interval.


## Machine labels

The Machine column shows the execution site, or the intended site while queued. Node shows the individual Slurm compute host when allocated. The running count is grouped by machine. Search with / and type the machine name. For mixed JSON feeds, set machine on each task. The viewer falls back to the task host, then the run's machine, then the project machine or SSH host. To combine Slurm and Vega tasks, set worker_root to the Vega directory containing vega.csv, raw.csv and logs and set slurm_count on each run to the Slurm subset size. Set worker_host to the SSH alias for Vega (default vega).
