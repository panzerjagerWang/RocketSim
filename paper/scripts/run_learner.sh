#!/usr/bin/env bash
# Train one learner on one task and seed, then evaluate best.pt on the test seeds (../learning/preregistration.md).
#   run_learner.sh ROCKETSIM_DIR PYTHON OUT_ROOT TASK PRESET LEARNER SEED
set -u
RS=$1; PY=$2; ROOT=$3; TASK=$4; PRESET=$5; L=$6; SEED=$7
cd "$RS"
export PYTHONPATH=$RS OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
D=$ROOT/${TASK}_${PRESET}/${L}_s${SEED}
mkdir -p "$D"
T0=$(date +%s)
case $L in
  ppo)    $PY -m rocketsim train $TASK --preset $PRESET --out $D/run --steps 4e6 --envs 64 --gamma 0.995 --lr 3e-4 --seed $SEED --threads 2 ;;
  sac)    $PY -m rocketsim train $TASK --preset $PRESET --algo sac --out $D/run --steps 1e6 --envs 32 --gamma 0.995 --utd 0.25 --seed $SEED --threads 2 ;;
  td3bc)  $PY -m rocketsim train $TASK --preset $PRESET --algo td3 --demos 100000 --demo-frac 0.25 --bc-coef 1 --out $D/run --steps 1e6 --envs 32 --gamma 0.995 --utd 0.25 --seed $SEED --threads 2 ;;
  dagger) $PY -m rocketsim imitate $TASK --preset $PRESET --out $D/run --iterations 12 --steps 30000 --envs 32 --seed $SEED ;;
  ft)     S=$ROOT/${TASK}_${PRESET}/dagger_s${SEED}/done
          while [ ! -f "$S" ]; do sleep 60; done
          $PY -m rocketsim train $TASK --preset $PRESET --init $ROOT/${TASK}_${PRESET}/dagger_s${SEED}/run/best.pt --init-std 0.05 \
              --vf-warmup 100 --lr 3e-5 --gamma 0.995 --target-kl 0.01 --bc-coef 10 --out $D/run --steps 3e6 --envs 64 --seed $SEED --threads 2 ;;
esac > $D/train.log 2>&1
T1=$(date +%s)
$PY scripts/eval_policy_once.py $TASK $PRESET 16 $D/test $D/run/best.pt 101 102 103 > $D/eval.log 2>&1
echo "{\"train_s\": $((T1-T0))}" > $D/time.json
touch $D/done
