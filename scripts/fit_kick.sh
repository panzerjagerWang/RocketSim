#!/usr/bin/env bash
# Seven Falcon 9 flights (paper/telemetry/flights.txt: name, telemetry,
# payload kg, MECO reserve, preset) flown by the baseline with each pitch kick:
# scripts/fit_kick.sh OUTDIR "K1 K2 ..." [PARALLEL]. One JSON summary per
# flight and kick (last line of compare_telemetry.py) in OUTDIR.
out=${1:?output directory}; kicks=${2:?kicks}; par=${3:-4}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$out"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY=${ROCKETSIM_PY:-python} out
R=paper/telemetry
one() {   # name file payload reserve preset kick
  "$PY" scripts/compare_telemetry.py "paper/telemetry/$2" - "$3" \
    "{\"meco_reserve\": $4, \"baseline\": {\"kick_angle_deg\": $6}}" "" "$5" > "$out/K$6_$1.txt" 2>&1
  tail -n 1 "$out/K$6_$1.txt" > "$out/K$6_$1.json"
}
export -f one
for k in $kicks; do
  while read -r n f p r pre; do echo "$n $f $p $r $pre $k"; done < $R/flights.txt
done | xargs -P "$par" -L 1 bash -c 'one "$@"' _
