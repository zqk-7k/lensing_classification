#!/usr/bin/env bash
# PROTOCOL_V3.md, Addendum 7: the elliptical-NFW lens set (data_v3_ET2/NFW_data_0228, generate_enfw_v3.py)
# scored by the galaxy-trained ET networks against the background of unlensed-unlensed pairs.
#   chain_v3_nfw.sh [GPU [GPU2]]     (the five scoring runs of step 3 are spread over the two GPUs)
# 1. manifests of the family in the registered layout, then with 100 000 distinct unlensed pairs per partition;
# 2. all-pairs scoring and analysis of the PI-type models (fp32);
# 3. the five models on the unlensed-pair manifests with the unchanged infer_v3.py (bf16) and the frozen analysis.
set -uo pipefail
GPU=${1:-0}; GPU2=${2:-$GPU}
REPO=${REPO:-/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main}
V3=${V3:-$REPO/experiments/apjs_revision/v3}
BUILDER=${BUILDER:-$REPO/experiments/reproducibility/build_0228_pair_manifests.py}
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev; L=$REV/logs
D=$REV/data_v3_ET2; W=$REV/work_v3_ET2; RUNS=$REV/work_v3_ET/runs
M0=$W/manifests_nfw; M=$W/manifests_nfw_uu; P=$W/predictions_nfw_uu; C=$W/compare_nfw_uu; A=$W/allpairs_nfw
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
MODELS="pi:42:pi pi:43:pi_s43 v2info:42:v2info early:42:early cqt:42:cqt"
PAIRS="pi:cqt pi:early pi:v2info pi_s43:cqt"
cd $REPO
mkdir -p $P $C $A
$PY $BUILDER --data-root $D --output-dir $M0 --families SIS,NFW > $L/v3_nfw_manifests.log 2>&1 || { echo "registered-layout manifests failed"; exit 1; }
$PY $V3/build_uu_manifests.py --data-root $D --registered-manifests $M0 --output-dir $M --family NFW > $L/v3_nfw_manifests_uu.log 2>&1 \
  || { echo "unlensed-pair manifests failed"; exit 1; }
echo "[$(date +%H:%M:%S)] manifests"
for vt in $MODELS; do
  IFS=: read v s t <<< "$vt"
  case $v in pi|v2info) ;; *) continue ;; esac
  [ -f $A/${t}.json ] && { echo "all pairs $t: already done"; continue; }
  $PY $V3/score_all_pairs.py --root $D --family NFW --run-dir $RUNS/${v}_seed$s --manifest-dir $M0 --output-dir $A --tag $t \
      --device cuda:$GPU > $L/v3_nfw_allpairs_$t.log 2>&1 || { echo "all-pairs scoring of $t failed"; continue; }
  $PY $V3/analyze_all_pairs.py --scores $A/${t}_allpairs_0228_nfw.npz --root $D --family NFW --registered-manifests $M0 --uu-manifests $M \
      --output $A/${t} > $L/v3_nfw_analysis_$t.log 2>&1 || echo "analysis of $t failed"
  echo "[$(date +%H:%M:%S)] all pairs $t"
done
k=0
for vt in $MODELS; do
  IFS=: read v s t <<< "$vt"
  g=$GPU; [ $((k % 2)) -eq 1 ] && g=$GPU2; k=$((k + 1))
  ( $PY $V3/infer_v3.py --root $D --family NFW --run-dir $RUNS/${v}_seed$s --manifest-dir $M --output-dir $P --device cuda:$g --tag $t \
        > $L/v3_nfw_infer_$t.log 2>&1 && echo "[$(date +%H:%M:%S)] scored $t" || echo "scoring of $t failed" ) &
done
wait
for p in $PAIRS; do
  IFS=: read x y <<< "$p"
  [ -f $P/${x}_predictions_0228_nfw.csv.gz ] && [ -f $P/${y}_predictions_0228_nfw.csv.gz ] || continue
  $PY $V3/compare_v3.py --pred-dir $P --a $x --b $y --manifest-dir $M --out $C/${x}_vs_${y} --family nfw > $L/v3_nfw_compare_${x}_${y}.log 2>&1 &
done
wait
$PY $V3/collect_v3.py --work $W --compare-dir compare_nfw_uu --family nfw --out $W/collected_nfw_uu.json > $L/v3_nfw_collected.md 2>&1
echo CHAIN_NFW_DONE
