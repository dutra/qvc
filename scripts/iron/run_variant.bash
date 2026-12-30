#!/bin/bash
# Linux. FROZEN contains qvc/, jaxsedfit/ and COMMITS.json.
# Usage: run_variant.bash FROZEN OUTPUT_DIR OBJECT_ID VARIANT_JSON_OR_EMPTY CORES [joint fitter options...]
set -eu
if (( $# < 5 )); then
    echo "Expected FROZEN OUTPUT_DIR OBJECT_ID VARIANT_JSON_OR_EMPTY CORES [joint fitter options...]" >&2
    exit 2
fi
frozen=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
id=$3
variant=$4
cores=$5
shift 5
mkdir "$out/all" "$out/figs"
py=${PYTHON:-python3}
data=$(cd "${QVC_DATA_DIR:-$frozen/qvc/data}" && pwd)
dir="$frozen/qvc/scripts/iron"
export PYTHONPATH="$frozen/qvc/src:$frozen/jaxsedfit/src" PYTHONNOUSERSITE=1 JAX_ENABLE_X64=True
export QVC_XLA_MEMORY_SAVING=1 QVC_DATA_DIR="$data" NUM_CORES=1 MPLBACKEND=Agg
nc=$(taskset -c "$cores" "$py" -c 'import os; print(len(os.sched_getaffinity(0)))')
export PJRT_NPROC=$nc OMP_NUM_THREADS=$nc OPENBLAS_NUM_THREADS=$nc MKL_NUM_THREADS=$nc
cmd=(taskset -c "$cores" "$py" "$dir/driver.py" --run-dir "$out")
if [[ -n "$variant" ]]; then
    cp "$variant" "$out/variant.json"
    cmd+=(--variant "$out/variant.json")
fi
cmd+=(--mode fit "$out/catalog.h5" --cache-dir "$data/spectra_cache_all" --verbose
      --dsps-ssp-fn "$data/ssp_data_continuum_fsps_v3.2_lgmet_age.h5"
      --optax-steps 5000 --optax-lr 0.005 --seed 3
      --sed-photometry-path "$data/jul14_master_input_file_chisqgt20_bandwagon_photometry.csv"
      "$@" --fit-method optax --output-dir "$out/all" --fig-dir "$out/figs"
      --filter_object_id "$id" --nproc 1 --xla-memory-saving)
printf '%q ' "${cmd[@]}" > "$out/command.txt"
t0=$(date +%s)
rc=0
"${cmd[@]}" > "$out/fit.log" 2>&1 || rc=$?
drc=-1
shopt -s nullglob
bundles=("$out"/all/*_joint_samples.h5)
if (( rc == 0 && ${#bundles[@]} == 1 )); then
    drc=0
    PJRT_NPROC=1 OMP_NUM_THREADS=1 taskset -c "${cores%%[,-]*}" "$py" "$dir/diagnose.py" \
        "${bundles[0]}" "$out/diag.json" > "$out/diag.log" 2>&1 || drc=$?
fi
"$py" - "$frozen" "$out" "$rc" "$drc" "$t0" "$cores" "$variant" <<'PY'
import hashlib, json, socket, sys, time
from pathlib import Path
frozen, out = map(Path, sys.argv[1:3])
rc, drc, start = map(int, sys.argv[3:6])
cores, variant = sys.argv[6:]
driver = frozen / "qvc/scripts/iron/driver.py"
rss = [line for line in (out / "fit.log").read_text(errors="replace").splitlines() if "maxrss" in line]
prov = dict(json.loads((frozen / "COMMITS.json").read_text()),
            frozen_checkout=str(frozen), host=socket.gethostname(), start=start,
            wall_s=int(time.time()) - start, cores=cores, fit_exit=rc, diag_exit=drc,
            command=(out / "command.txt").read_text().strip(),
            variant_source=variant or None, config_dump=str(out / "config.json"),
            variant_json=json.loads((out / "variant.json").read_text()) if variant else None,
            driver_sha256=hashlib.sha256(driver.read_bytes()).hexdigest(), maxrss=rss[-1] if rss else None)
(out / "provenance.json").write_text(json.dumps(prov, indent=2))
print(f"{out} fit exit {rc} diag exit {drc}")
PY
(( rc == 0 && drc == 0 ))
