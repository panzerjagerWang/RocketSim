#!/usr/bin/env bash
# Run a job list ("TASK PRESET LEARNER SEED" per line; LEARNER pilot / replay evaluates the reference autopilot /
# its replay on the test seeds) with at most MAX jobs at once.
#   learn_queue.sh ROCKETSIM_DIR PYTHON OUT_ROOT JOBLIST MAX
RS=$1; PY=$2; ROOT=$3; JOBS=$4; MAX=$5
HERE=$(cd "$(dirname "$0")" && pwd)
while read -r TASK PRESET L SEED; do
  [ -z "$TASK" ] && continue
  while [ "$(pgrep -c -f '[r]un_learner.sh')" -ge "$MAX" ]; do sleep 30; done
  if [ "$L" = pilot ] || [ "$L" = replay ]; then
    D=$ROOT/${TASK}_${PRESET}/$L; mkdir -p "$D"
    if [ "$L" = pilot ]; then
      (cd "$RS" && PYTHONPATH=$RS OMP_NUM_THREADS=1 $PY scripts/eval_once.py $TASK $PRESET 16 $D/test 101 102 103 > $D/eval.log 2>&1; touch $D/done) &
    else
      (cd "$RS" && PYTHONPATH=$RS OMP_NUM_THREADS=1 $PY scripts/eval_policy_once.py $TASK $PRESET 16 $D/test replay 101 102 103 > $D/eval.log 2>&1; touch $D/done) &
    fi
  else
    setsid nohup bash "$HERE/run_learner.sh" "$RS" "$PY" "$ROOT" $TASK $PRESET $L $SEED < /dev/null > /dev/null 2>&1 &
  fi
  sleep 2
done < "$JOBS"
wait
echo queue done
