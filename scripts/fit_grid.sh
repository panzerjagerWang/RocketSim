#!/usr/bin/env bash
# Two-parameter fit of the ascent to chosen Falcon 9 flights:
# scripts/fit_grid.sh OUTDIR "FLIGHT ..." "KICK ..." "POST_BUCKET_THROTTLE ..." [PARALLEL]
# Writes OUTDIR/K<kick>_P<throttle>_<flight>.json (last line of compare_telemetry.py).
out=${1:?}; flights=${2:?}; kicks=${3:?}; thrs=${4:?}; par=${5:-5}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$out"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY=${ROCKETSIM_PY:-python} out
one() {   # name file payload reserve preset kick throttle
  "$PY" scripts/compare_telemetry.py "paper/telemetry/$2" - "$3" \
    "{\"meco_reserve\": $4, \"baseline\": {\"kick_base_deg\": $6, \"post_bucket_throttle\": $7}}" "" "$5" \
    > "$out/K$6_P$7_$1.txt" 2>&1
  tail -n 1 "$out/K$6_P$7_$1.txt" > "$out/K$6_P$7_$1.json"
}
export -f one
for fl in $flights; do
  line=$(grep "^$fl " paper/telemetry/flights.txt)
  for k in $kicks; do for t in $thrs; do echo "$line $k $t"; done; done
done | xargs -P "$par" -L 1 bash -c 'one "$@"' _
