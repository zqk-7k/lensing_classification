#!/usr/bin/env bash
# PROTOCOL_V3.md, Addendum 6: background of unlensed-unlensed pairs.
#   chain_v3_uu.sh ET2|O4 [GPU]
# 1. manifests with 100 000 distinct unlensed pairs per partition (registered positives and split);
# 2. all-pairs scoring and analysis of the PI-type models (fp32), with and without the time delay;
# 3. the registered models scored on the new manifests with the unchanged infer_v3.py (bf16), the
#    time-delay statistic with T from the searched catalog, and the unchanged frozen analysis.
set -uo pipefail
CFG=$1; GPU=${2:-0}
REPO=/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main
V3=$REPO/experiments/apjs_revision/v3
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev; L=$REV/logs
D=$REV/data_v3_$CFG; W=$REV/work_v3_$CFG
M0=$W/manifests; M=$W/manifests_uu; P=$W/predictions_uu; C=$W/compare_uu; A=$W/allpairs
RUNS=$W/runs; [ "$CFG" = ET2 ] && RUNS=$REV/work_v3_ET/runs  # the ET models were trained under work_v3_ET
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
cd $REPO
case $CFG in
  ET2) MODELS="pi:42:pi pi:43:pi_s43 v2info:42:v2info pi3A:42:pi3A early:42:early cqt:42:cqt cqt:43:cqt_s43"
       PAIRS="pi:v2info pi:cqt pi:early pi:cqt_s43 pi:pi3A pi_s43:cqt_s43 pi_s43:cqt" ;;
  O4)  MODELS="pi:42:pi pi:43:pi_s43 v2info:42:v2info early:42:early cqt:42:cqt"
       PAIRS="pi:v2info pi:cqt pi:early pi_s43:cqt pi_s43:v2info" ;;
  *) echo "unknown configuration $CFG"; exit 2 ;;
esac
TD_PAIRS="pi_tdc:pi pi_tdc:cqt_tdc pi_tdc:v2info_tdc pi_tdc:early_tdc pi_s43_tdc:cqt_tdc"
mkdir -p $P $C $A
$PY $V3/build_uu_manifests.py --data-root $D --registered-manifests $M0 --output-dir $M > $L/v3_uu_${CFG}_manifests.log 2>&1 \
  || { echo "manifests failed"; exit 1; }
echo "[$(date +%H:%M:%S)] manifests"
for vt in $MODELS; do
  IFS=: read v s t <<< "$vt"
  case $v in pi|v2info|pi3A) ;; *) continue ;; esac
  $PY $V3/score_all_pairs.py --root $D --run-dir $RUNS/${v}_seed$s --manifest-dir $M0 --output-dir $A --tag $t \
      --device cuda:$GPU > $L/v3_uu_${CFG}_allpairs_$t.log 2>&1 || { echo "all-pairs scoring of $t failed"; continue; }
  $PY $V3/analyze_all_pairs.py --scores $A/${t}_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/${t} > $L/v3_uu_${CFG}_analysis_$t.log 2>&1 || echo "analysis of $t failed"
  $PY $V3/analyze_all_pairs.py --scores $A/${t}_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/${t}_tdc --time-delay > $L/v3_uu_${CFG}_analysis_${t}_tdc.log 2>&1 || echo "time-delay analysis of $t failed"
  echo "[$(date +%H:%M:%S)] all pairs $t"
done
for vt in $MODELS; do
  IFS=: read v s t <<< "$vt"
  $PY $V3/infer_v3.py --root $D --run-dir $RUNS/${v}_seed$s --manifest-dir $M --output-dir $P --device cuda:$GPU --tag $t \
      > $L/v3_uu_${CFG}_infer_$t.log 2>&1 || { echo "scoring of $t failed"; continue; }
  $PY $V3/combine_td.py --root $D --manifest-dir $M --pred-dir $P --variant $t --span-from 0228 --suffix tdc \
      >> $L/v3_uu_${CFG}_td.log 2>&1 || echo "time delay of $t failed"
  echo "[$(date +%H:%M:%S)] scored $t"
done
for p in $PAIRS $TD_PAIRS; do
  IFS=: read x y <<< "$p"
  [ -f $P/${x}_predictions_0228_sis.csv.gz ] && [ -f $P/${y}_predictions_0228_sis.csv.gz ] || continue
  $PY $V3/compare_v3.py --pred-dir $P --a $x --b $y --manifest-dir $M --out $C/${x}_vs_${y} > $L/v3_uu_${CFG}_compare_${x}_${y}.log 2>&1 &
done
wait
$PY $V3/collect_v3.py --work $W --compare-dir compare_uu --out $W/collected_uu.json > $L/v3_uu_${CFG}_collected.md 2>&1
echo CHAIN_UU_${CFG}_DONE
