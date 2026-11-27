#!/usr/bin/env bash
# PROTOCOL_V3.md, Addendum 10: the ET networks trained on the development catalog with corrected image
# times (data_v3_ET3) and scored on the ET evaluation catalog (data_v3_ET2) against unlensed pairs.
#   chain_v3_et3.sh GPU [QUEUE_FILE ...]
# Jobs are taken one at a time from the first queue file that still holds one (one job per line), so
# several GPUs can share the files: each works through its own list and then helps with the others.
# A job is VARIANT:SEED:TAG:EXTRA; EXTRA holds further train_v3.py options with "+" for spaces.
set -uo pipefail
GPU=$1
REPO=/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main
V3=$REPO/experiments/apjs_revision/v3
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev; L=$REV/logs
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
TRAIN=$REV/data_v3_ET3; D=$REV/data_v3_ET2; W=$REV/work_v3_ET3; RUNS=$W/runs
M0=$REV/work_v3_ET2/manifests; M=$REV/work_v3_ET2/manifests_uu; P=$W/predictions_uu; A=$W/allpairs
shift; QUEUES=${*:-$W/queue.txt}
mkdir -p $RUNS $P $A
cd $REPO
pop() {  # first line of a queue file, removed from it, under a lock shared by all workers
  ( flock 9; head -n 1 "$1"; sed -i 1d "$1" ) 9> $W/queue.lock
}
while :; do
  job=
  for Q in $QUEUES; do
    job=$(pop $Q)
    [ -n "$job" ] && break
  done
  [ -z "$job" ] && break
  IFS=: read v s tag extra <<< "$job"
  run=$RUNS/${v}${tag}_seed$s
  t=${v}${tag}; [ "$s" != 42 ] && t=${t}_s$s
  if [ ! -f $run/summary.json ]; then
    $PY $V3/train_v3.py --root $TRAIN --variant $v --output-root $RUNS --device cuda:$GPU --seed $s --run-tag "$tag" ${extra//+/ } \
        > $L/v3_et3_train_$t.log 2>&1 || { echo "training of $t failed"; continue; }
  fi
  echo "[$(date +%m-%d\ %H:%M)] trained $t (GPU $GPU)"
  case $v in pi|pi3A|v2info)
    $PY $V3/score_all_pairs.py --root $D --run-dir $run --manifest-dir $M0 --output-dir $A --tag $t --device cuda:$GPU \
        > $L/v3_et3_allpairs_$t.log 2>&1 || echo "all-pairs scoring of $t failed"
    for td in "" "--time-delay"; do
      sfx=$([ -n "$td" ] && echo _tdc)
      $PY $V3/analyze_all_pairs.py --scores $A/${t}_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
          --output $A/${t}${sfx} $td > $L/v3_et3_analysis_${t}${sfx}.log 2>&1 || echo "analysis of $t$sfx failed"
    done ;;
  esac
  $PY $V3/infer_v3.py --root $D --run-dir $run --manifest-dir $M --output-dir $P --device cuda:$GPU --tag $t \
      > $L/v3_et3_infer_$t.log 2>&1 || echo "manifest scoring of $t failed"
  $PY $V3/combine_td.py --root $D --manifest-dir $M --pred-dir $P --variant $t --span-from 0228 --suffix tdc \
      >> $L/v3_et3_td.log 2>&1 || echo "time delay of $t failed"
  echo "[$(date +%m-%d\ %H:%M)] scored $t"
done
echo WORKER_ET3_GPU${GPU}_DONE
