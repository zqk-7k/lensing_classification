#!/usr/bin/env bash
# PROTOCOL_V3.md, Addenda 10 and 11: what follows the training queue of chain_v3_et3.sh.
#   finish_v3_et3.sh [GPU]
# 1. frozen comparisons of the retrained ET networks on the unlensed-pair manifests, and their collection;
# 2. detection reweighting of pi (with and without the time delay);
# 3. the elliptical-NFW sets (unscaled: data_v3_ET2; at the S/N of the galaxy pairs: data_v3_ET2m)
#    scored by the retrained networks: all pairs for the PI-type models, manifests for all five;
# 4. the window-offset check of Addendum 11 for pi (ET) .
# Every step is skipped when its output exists, so the script can be run again after more runs finish.
set -uo pipefail
GPU=${1:-0}
REPO=/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main
V3=$REPO/experiments/apjs_revision/v3
BUILDER=$REPO/experiments/reproducibility/build_0228_pair_manifests.py
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev; L=$REV/logs
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
D=$REV/data_v3_ET2; W=$REV/work_v3_ET3; RUNS=$W/runs
M0=$REV/work_v3_ET2/manifests; M=$REV/work_v3_ET2/manifests_uu; P=$W/predictions_uu; C=$W/compare_uu; A=$W/allpairs
cd $REPO
mkdir -p $C

compare() {  # compare PRED_DIR MANIFEST_DIR OUT_DIR FAMILY LOGTAG "A:B ..."
  local pd=$1 md=$2 od=$3 fam=$4 lt=$5 n=0; shift 5
  for p in $*; do
    IFS=: read x y <<< "$p"
    [ -f $pd/${x}_predictions_0228_${fam}.csv.gz ] && [ -f $pd/${y}_predictions_0228_${fam}.csv.gz ] || continue
    [ -f $od/${x}_vs_${y}/core/core_results.json ] && continue
    $PY $V3/compare_v3.py --pred-dir $pd --a $x --b $y --manifest-dir $md --out $od/${x}_vs_${y} --family $fam \
        > $L/${lt}_compare_${x}_${y}.log 2>&1 &
    n=$((n + 1)); [ $((n % 6)) -eq 0 ] && wait
  done
  wait
}

# 1. galaxy set
PAIRS="pi:v2info pi:cqt pi:early pi:pi3A pi:cqt_s43 pi_s43:cqt_s43"
for s in 43 44 45; do PAIRS="$PAIRS pi_s$s:cqt pi_s$s:early pi_s$s:v2info pi_s$s:pi3A"; done
PAIRS="$PAIRS pi_sp:pi pi_un:pi pi_x2:pi"
TD_PAIRS="pi_tdc:pi pi_tdc:cqt_tdc pi_tdc:v2info_tdc pi_tdc:early_tdc pi_s43_tdc:cqt_tdc pi_s43_tdc:pi_s43 pi_s44_tdc:pi_s44 pi_s45_tdc:pi_s45"
compare $P $M $C sis v3_et3 $PAIRS $TD_PAIRS
$PY $V3/collect_v3.py --work $W --compare-dir compare_uu --out $W/collected_uu.json > $L/v3_et3_collected.md 2>&1
echo "[$(date +%m-%d\ %H:%M)] galaxy comparisons"

# 2. detection reweighting
for t in pi pi_tdc; do
  [ -f $A/pi_allpairs_0228_sis.npz ] || break
  [ -f $A/${t}_detrw.json ] && continue
  td=$([ $t = pi_tdc ] && echo --time-delay)
  $PY $V3/analyze_all_pairs.py --scores $A/pi_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/${t}_detrw --detection-reweight $td > $L/v3_et3_analysis_${t}_detrw.log 2>&1 || echo "reweighting of $t failed"
done
echo "[$(date +%m-%d\ %H:%M)] detection reweighting"

# 3. elliptical-NFW sets
MODELS="pi:42:pi pi:43:pi_s43 v2info:42:v2info early:42:early cqt:42:cqt"
for set in nfw nfwm; do
  DN=$D; [ $set = nfwm ] && DN=$REV/data_v3_ET2m
  MN0=$REV/work_v3_ET2/manifests_nfw; MN=$REV/work_v3_ET2/manifests_nfw_uu
  if [ $set = nfwm ]; then
    MN0=$W/manifests_nfwm; MN=$W/manifests_nfwm_uu
    [ -f $MN0/pair_manifest_audit.json ] || $PY $BUILDER --data-root $DN --output-dir $MN0 --families SIS,NFW > $L/v3_et3_${set}_manifests.log 2>&1 \
      || { echo "manifests of $set failed"; continue; }
    [ -f $MN/unlensed_blocks.npz ] || $PY $V3/build_uu_manifests.py --data-root $DN --registered-manifests $MN0 --output-dir $MN --family NFW \
      > $L/v3_et3_${set}_manifests_uu.log 2>&1 || { echo "unlensed-pair manifests of $set failed"; continue; }
  fi
  PN=$W/predictions_${set}_uu; CN=$W/compare_${set}_uu; AN=$W/allpairs_${set}
  mkdir -p $PN $CN $AN
  for vt in $MODELS; do
    IFS=: read v s t <<< "$vt"
    run=$RUNS/${v}_seed$s
    [ -f $run/summary.json ] || continue
    case $v in pi|v2info)
      if [ ! -f $AN/${t}.json ]; then
        $PY $V3/score_all_pairs.py --root $DN --family NFW --run-dir $run --manifest-dir $MN0 --output-dir $AN --tag $t \
            --device cuda:$GPU > $L/v3_et3_${set}_allpairs_$t.log 2>&1 || { echo "all-pairs scoring of $t on $set failed"; continue; }
        $PY $V3/analyze_all_pairs.py --scores $AN/${t}_allpairs_0228_nfw.npz --root $DN --family NFW --registered-manifests $MN0 \
            --uu-manifests $MN --output $AN/${t} > $L/v3_et3_${set}_analysis_$t.log 2>&1 || echo "analysis of $t on $set failed"
      fi ;;
    esac
    [ -f $PN/${t}_predictions_0228_nfw.csv.gz ] || $PY $V3/infer_v3.py --root $DN --family NFW --run-dir $run --manifest-dir $MN \
        --output-dir $PN --device cuda:$GPU --tag $t > $L/v3_et3_${set}_infer_$t.log 2>&1 || echo "manifest scoring of $t on $set failed"
  done
  compare $PN $MN $CN nfw v3_et3_${set} pi:cqt pi:early pi:v2info pi_s43:cqt
  $PY $V3/collect_v3.py --work $W --compare-dir compare_${set}_uu --family nfw --out $W/collected_${set}_uu.json > $L/v3_et3_${set}_collected.md 2>&1
  echo "[$(date +%m-%d\ %H:%M)] $set"
done

# 4. window offsets (Addendum 11)
if [ -f $RUNS/pi_seed42/summary.json ] && [ ! -f $A/pi_jit.json ]; then
  $PY $V3/score_all_pairs.py --root $D --run-dir $RUNS/pi_seed42 --manifest-dir $M0 --output-dir $A --tag pi_jit --device cuda:$GPU \
      --offset-jitter-seed 20261127 > $L/v3_et3_allpairs_pi_jit.log 2>&1 || echo "offset scoring failed"
  $PY $V3/analyze_all_pairs.py --scores $A/pi_jit_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/pi_jit > $L/v3_et3_analysis_pi_jit.log 2>&1 || echo "offset analysis failed"
fi
echo FINISH_ET3_DONE
