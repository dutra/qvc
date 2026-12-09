#!/bin/bash
# One joint MAP fit of quasar 1437127 (optax 5000 steps, lr 0.005, seed 3 unless overridden by extra args) from a
# FROZEN code checkout, then its diagnostics; writes provenance.json next to the outputs.
# usage: run_variant.sh <frozen dir with qvc/ jaxsedfit/ COMMITS.json> <tag> <variant json or ''> <cores e.g. 0-3> [extra wrapper args]
FROZEN=$1; TAG=$2; VAR=$3; CORES=$4; shift 4; EXTRA="$*"; ID=1437127
B=$HOME/claude_qvc/iron1437127; R=$B/runs/$TAG; PY=$HOME/.conda/envs/jaxcpu5_sdev/bin/python; QD=$HOME/sdev/qvc/data
[ -e $R ] && { echo "refusing: $R exists"; exit 2; }
mkdir -p $R/all $R/figs
NC=$(echo $CORES | awk -F- '{print ($2==""?1:$2-$1+1)}')
export PYTHONPATH=$FROZEN/qvc/src:$FROZEN/jaxsedfit/src PYTHONNOUSERSITE=1 JAX_ENABLE_X64=True NUM_CORES=1 MPLBACKEND=Agg
export PJRT_NPROC=$NC OMP_NUM_THREADS=$NC OPENBLAS_NUM_THREADS=$NC MKL_NUM_THREADS=$NC IRON_CONFIG_DUMP=$R/config.json
[ -n "$VAR" ] && cp "$VAR" $R/variant.json
CMD="taskset -c $CORES $PY $FROZEN/qvc/scripts/iron_1437127/iron1437127_driver.py --variant $([ -n "$VAR" ] && echo $R/variant.json) --mode fit $R/${TAG}_$ID.h5 --cache-dir $QD/spectra_cache_all --verbose --fit-method optax --optax-steps 5000 --optax-lr 0.005 --output-dir $R/all --fig-dir $R/figs --filter_object_id $ID --nproc 1 --seed 3 --sed-photometry-path $QD/jul14_master_input_file_chisqgt20_bandwagon_photometry.csv --allow-missing-reference-chi2 $EXTRA"
T0=$(date +%s); START=$(date -Is)
cd $HOME/sdev/qvc
echo "$CMD" > $R/command.txt
$CMD > $R/fit.log 2>&1; RC=$?
B5=$(ls $R/all/*_joint_samples.h5 2>/dev/null | head -1)
DRC=-1
if [ -n "$B5" ]; then
  PJRT_NPROC=1 OMP_NUM_THREADS=1 taskset -c ${CORES%%-*} $PY $FROZEN/qvc/scripts/iron_1437127/iron1437127_diag.py $B5 $R/diag.json > $R/diag.log 2>&1; DRC=$?
fi
$PY - "$FROZEN" "$TAG" "$R" "$RC" "$DRC" "$START" "$(( $(date +%s) - T0 ))" "$CORES" "$VAR" <<'PY'
import hashlib, json, os, socket, sys
frozen, tag, r, rc, drc, start, wall, cores, var = sys.argv[1:10]
commits = json.load(open(os.path.join(frozen, "COMMITS.json")))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
log = open(os.path.join(r, "fit.log")).read()
rss = [l for l in log.splitlines() if "maxrss_kb" in l]
prov = {"tag": tag, "frozen_checkout": frozen, **commits, "host": socket.gethostname(), "start": start,
        "wall_s": int(wall), "cores": cores, "fit_exit": int(rc), "diag_exit": int(drc),
        "command": open(os.path.join(r, "command.txt")).read().strip(),
        "variant_json": json.load(open(os.path.join(r, "variant.json"))) if os.path.exists(os.path.join(r, "variant.json")) else None,
        "variant_source": var or None, "config_dump": os.path.join(r, "config.json"),
        "driver_sha256": sha(os.path.join(frozen, "qvc/scripts/iron_1437127/iron1437127_driver.py")),
        "maxrss": rss[-1] if rss else None}
json.dump(prov, open(os.path.join(r, "provenance.json"), "w"), indent=1)
PY
echo "$TAG fit exit $RC diag exit $DRC $(( $(date +%s) - T0 )) s" | tee -a $B/runs/status.txt
