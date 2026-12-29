#!/usr/bin/env bash
# Seven Falcon 9 flights (paper/telemetry/flights.txt) flown by the
# baseline with one ascent parameter set to each value (the presets keep their
# own settings otherwise): scripts/fit_param.sh OUTDIR PARAM "V1 V2 ..." [PARALLEL].
# One JSON summary per flight and value in OUTDIR, named K<value>_<flight>.json
# (so scripts/fit_kick_table.py reads it).
out=${1:?output directory}; param=${2:?parameter}; vals=${3:?values}; par=${4:-4}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$out"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PY=${ROCKETSIM_PY:-python} out param
R=paper/telemetry
one() {   # name file payload reserve preset value
  "$PY" scripts/compare_telemetry.py "paper/telemetry/$2" - "$3" \
    "{\"meco_reserve\": $4, \"baseline\": {\"$param\": $6}}" "" "$5" > "$out/K$6_$1.txt" 2>&1
  tail -n 1 "$out/K$6_$1.txt" > "$out/K$6_$1.json"
}
export -f one
for v in $vals; do
  while read -r n f p r pre; do echo "$n $f $p $r $pre $v"; done < $R/flights.txt
done | xargs -P "$par" -L 1 bash -c 'one "$@"' _
