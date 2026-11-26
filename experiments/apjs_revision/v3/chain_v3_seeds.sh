#!/usr/bin/env bash
# PROTOCOL_V3.md, Addendum 8: additional training runs, each scored against the unlensed-pair background.
#   chain_v3_seeds.sh ET2|O4 [GPU] ["JOBS"]
# A job is VARIANT:SEED:TAG:SIGNMODE[:TRAINING_ROOT]; the default job lists are those of Addendum 8.
# ET: PI-ResNet seeds 44 and 45, and seed 42 with one sign per lensed pair (--sign-mode pair, tag pi_sp).
# O4: the stream-A-only ablation (pi3A, seed 42) and PI-ResNet seeds 44 and 45.
set -uo pipefail
CFG=$1; GPU=${2:-0}
REPO=/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main
V3=$REPO/experiments/apjs_revision/v3
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev; L=$REV/logs
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
cd $REPO
case $CFG in
  ET2) TRAIN=$REV/data_v3_ET; RUNS=$REV/work_v3_ET/runs; JOBS="pi:44::event pi:45::event pi:42:_sp:pair" ;;
  O4)  TRAIN=$REV/data_v3_O4; RUNS=$REV/work_v3_O4/runs; JOBS="pi3A:42::event pi:44::event pi:45::event" ;;
  *) echo "unknown configuration $CFG"; exit 2 ;;
esac
[ -n "${3:-}" ] && JOBS=$3
D=$REV/data_v3_$CFG; W=$REV/work_v3_$CFG
M0=$W/manifests; M=$W/manifests_uu; P=$W/predictions_uu; A=$W/allpairs
for job in $JOBS; do
  IFS=: read v s tag mode troot <<< "$job"
  troot=${troot:-$TRAIN}
  run=$RUNS/${v}${tag}_seed$s
  t=${v}${tag}; [ "$s" != 42 ] && t=${t}_s$s
  if [ ! -f $run/summary.json ]; then
    $PY $V3/train_v3.py --root $troot --variant $v --output-root $RUNS --device cuda:$GPU --seed $s --sign-mode $mode \
        --run-tag "$tag" > $L/v3_seeds_${CFG}_train_$t.log 2>&1 || { echo "training of $t failed"; continue; }
  fi
  echo "[$(date +%m-%d\ %H:%M)] trained $t"
  $PY $V3/score_all_pairs.py --root $D --run-dir $run --manifest-dir $M0 --output-dir $A --tag $t --device cuda:$GPU \
      > $L/v3_seeds_${CFG}_allpairs_$t.log 2>&1 || { echo "all-pairs scoring of $t failed"; continue; }
  for td in "" "--time-delay"; do
    sfx=$([ -n "$td" ] && echo _tdc)
    $PY $V3/analyze_all_pairs.py --scores $A/${t}_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
        --output $A/${t}${sfx} $td > $L/v3_seeds_${CFG}_analysis_${t}${sfx}.log 2>&1 || echo "analysis of $t$sfx failed"
  done
  $PY $V3/infer_v3.py --root $D --run-dir $run --manifest-dir $M --output-dir $P --device cuda:$GPU --tag $t \
      > $L/v3_seeds_${CFG}_infer_$t.log 2>&1 || echo "manifest scoring of $t failed"
  echo "[$(date +%m-%d\ %H:%M)] scored $t"
done
echo CHAIN_SEEDS_${CFG}_DONE
