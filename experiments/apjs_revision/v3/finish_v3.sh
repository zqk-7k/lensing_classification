#!/usr/bin/env bash
# PROTOCOL_V3.md, Addenda 10 to 12, 15 and 16: what follows the training runs.
#   finish_v3.sh ET3|O4 [GPU]
#   FINISH_ONLY="pi early ..." finish_v3.sh ET3   restricts the script to these runs (for use while other
#                                                  runs are still being trained or scored)
# ET3: the ET networks retrained on data_v3_ET3 (work_v3_ET3), evaluated on data_v3_ET2. O4: work_v3_O4.
# 1. all-pairs analysis of every PI-type run (with and without the time delay), with the intervals that
#    include the threshold uncertainty; detection reweighting of pi (to the injected waveform, and to a
#    selection on the whole band, Addendum 17);
# 2. manifests whose calibration background is every within-block pair of calibration unlensed events;
#    every model scored on them in fp32 (PI-type models: the all-pairs scores of these pairs; early fusion
#    and CQT-DeiT: infer_v3.py --precision fp32), the time-delay statistic, the frozen analysis and its
#    collection, and the bootstrap that also resamples the calibration background;
# 3. ET3 only: the elliptical-NFW sets (unscaled: data_v3_ET2; at the S/N of the galaxy pairs: data_v3_ET2m);
# 4. the window-offset check of Addendum 11 for pi.
# The 100 000-pair manifests of Addendum 6 are no longer scored (Addendum 16).
# Every step is skipped when its output exists, so the script can be run again after more runs finish.
set -uo pipefail
CFG=$1; GPU=${2:-0}
REPO=/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main
V3=$REPO/experiments/apjs_revision/v3
BUILDER=$REPO/experiments/reproducibility/build_0228_pair_manifests.py
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev; L=$REV/logs
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
case $CFG in
  ET3) D=$REV/data_v3_ET2; W=$REV/work_v3_ET3; WM=$REV/work_v3_ET2
       MODELS="pi:42:pi pi:43:pi_s43 pi:44:pi_s44 pi:45:pi_s45 pi3A:42:pi3A v2info:42:v2info early:42:early early:43:early_s43 early:44:early_s44 early:45:early_s45 pi3A:43:pi3A_s43 pi3A:44:pi3A_s44 pi3A:45:pi3A_s45 cqt:42:cqt cqt:43:cqt_s43 pi_sp:42:pi_sp pi_un:42:pi_un pi_x2:42:pi_x2" ;;
  O4)  D=$REV/data_v3_O4; W=$REV/work_v3_O4; WM=$W
       MODELS="pi:42:pi pi:43:pi_s43 pi:44:pi_s44 pi:45:pi_s45 pi3A:42:pi3A v2info:42:v2info early:42:early early:43:early_s43 cqt:42:cqt" ;;
  *) echo "unknown configuration $CFG"; exit 2 ;;
esac
NFW_MODELS="pi:42:pi pi:43:pi_s43 v2info:42:v2info early:42:early cqt:42:cqt"
only() { local out="" vt; for vt in $*; do case " $FINISH_ONLY " in *" ${vt##*:} "*) out="$out $vt" ;; esac; done; echo $out; }
if [ -n "${FINISH_ONLY:-}" ]; then MODELS=$(only $MODELS); NFW_MODELS=$(only $NFW_MODELS); fi
ready() {  # ready TAG: true unless FINISH_ONLY is set and does not name the run of this tag
  [ -z "${FINISH_ONLY:-}" ] && return 0
  case " $FINISH_ONLY " in *" ${1%_tdc} "*) return 0 ;; esac
  return 1
}
RUNS=$W/runs; M0=$WM/manifests; M=$WM/manifests_uu; M2=$WM/manifests_uu_cal; A=$W/allpairs
T=v3_fin_$CFG
PAIRS="pi:v2info pi:cqt pi:early pi:pi3A pi:cqt_s43 pi_s43:cqt_s43 pi:early_s43 pi_s43:early_s43 early:early_s43 pi_sp:pi pi_un:pi pi_x2:pi"
for s in 43 44 45; do PAIRS="$PAIRS pi_s$s:cqt pi_s$s:early pi_s$s:v2info pi_s$s:pi3A"; done
TD_PAIRS="pi_tdc:pi pi_tdc:cqt_tdc pi_tdc:v2info_tdc pi_tdc:early_tdc pi_tdc:early_s43_tdc pi_tdc:pi3A_tdc pi_s43_tdc:cqt_tdc pi_s43_tdc:pi_s43 pi_s44_tdc:pi_s44 pi_s45_tdc:pi_s45"
cd $REPO
mkdir -p $A

is_pi() { case $1 in pi|pi3A|v2info|pi_sp|pi_un|pi_x2) return 0 ;; *) return 1 ;; esac; }

fp32_only() {  # fp32_only PRED_DIR FAMILY: every prediction file of the directory must be an fp32 one
  local f
  for f in $1/*_predictions_0228_$2.metadata.json; do
    case $f in *_tdc_predictions_*) continue ;; esac
    [ -f $f ] || continue
    grep -q '"precision": "fp32"' $f || { echo "$f is not fp32"; return 1; }
  done
}

predict() {  # predict VARIANT TAG RUN DATA_ROOT FAMILY ALLPAIRS_NPZ MANIFEST_DIR PRED_DIR LOG: fp32 scores of a manifest
  local v=$1 t=$2 run=$3 d=$4 fam=$5 npz=$6 md=$7 pd=$8 log=$9
  if is_pi $v; then
    [ -f $npz ] || { echo "no all-pairs scores of $t for $(basename $pd)"; return 1; }
    $PY $V3/predictions_from_allpairs.py --scores $npz --manifest-dir $md --family $fam --output-dir $pd --tag $t > $log 2>&1
  else
    $PY $V3/infer_v3.py --root $d --family $fam --run-dir $run --manifest-dir $md --output-dir $pd --device cuda:$GPU --tag $t \
        --precision fp32 > $log 2>&1
  fi
}

compare() {  # compare PRED_DIR MANIFEST_DIR OUT_DIR FAMILY "A:B ..."
  local pd=$1 md=$2 od=$3 fam=$4 n=0; shift 4
  mkdir -p $od
  for p in $*; do
    IFS=: read x y <<< "$p"
    ready $x && ready $y || continue
    [ -f $pd/${x}_predictions_0228_${fam}.csv.gz ] && [ -f $pd/${y}_predictions_0228_${fam}.csv.gz ] || continue
    [ -f $od/${x}_vs_${y}/core/core_results.json ] && continue
    $PY $V3/compare_v3.py --pred-dir $pd --a $x --b $y --manifest-dir $md --out $od/${x}_vs_${y} --family $fam \
        > $L/${T}_compare_$(basename $od)_${x}_${y}.log 2>&1 &
    n=$((n + 1)); [ $((n % 6)) -eq 0 ] && wait
  done
  wait
}

boot() {  # boot PRED_DIR FAMILY OUT_JSON "A:B ..."   (models: every prediction file present)
  local pd=$1 fam=$2 out=$3; shift 3
  local tags="" pairs=""
  for f in $pd/*_predictions_0228_${fam}.csv.gz; do t=$(basename $f _predictions_0228_${fam}.csv.gz); ready $t && tags="$tags,$t"; done
  for p in $*; do
    IFS=: read x y <<< "$p"
    ready $x && ready $y || continue
    [ -f $pd/${x}_predictions_0228_${fam}.csv.gz ] && [ -f $pd/${y}_predictions_0228_${fam}.csv.gz ] && pairs="$pairs,$p"
  done
  $PY $V3/manifest_threshold_bootstrap.py --pred-dir $pd --family $fam --models "${tags#,}" --pairs "${pairs#,}" --out $out \
      > ${out%.json}.txt 2>&1 || echo "bootstrap of $(basename $pd) failed"
}

# 1. all pairs
for vt in $MODELS; do
  IFS=: read v s t <<< "$vt"
  is_pi $v || continue
  run=$RUNS/${v}_seed$s; [ -f $run/summary.json ] || continue
  [ -f $A/${t}_allpairs_0228_sis.npz ] || $PY $V3/score_all_pairs.py --root $D --run-dir $run --manifest-dir $M0 --output-dir $A --tag $t \
      --device cuda:$GPU > $L/${T}_allpairs_$t.log 2>&1 || { echo "all-pairs scoring of $t failed"; continue; }
  for sfx in "" _tdc; do
    grep -q roc_intervals $A/${t}${sfx}.json 2>/dev/null && continue
    $PY $V3/analyze_all_pairs.py --scores $A/${t}_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
        --output $A/${t}${sfx} $([ -n "$sfx" ] && echo --time-delay) > $L/${T}_analysis_${t}${sfx}.log 2>&1 || echo "analysis of $t$sfx failed"
  done
done
for t in pi pi_tdc; do
  [ -f $A/pi_allpairs_0228_sis.npz ] || break
  grep -q roc_intervals $A/${t}_detrw.json 2>/dev/null && continue
  $PY $V3/analyze_all_pairs.py --scores $A/pi_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/${t}_detrw --detection-reweight $([ $t = pi_tdc ] && echo --time-delay) > $L/${T}_analysis_${t}_detrw.log 2>&1 \
      || echo "reweighting of $t failed"
done
for t in pi pi_tdc; do   # Addendum 17: weights towards a selection on the S/N from the low-frequency limit of the data
  [ -f $A/pi_allpairs_0228_sis.npz ] || break
  grep -q roc_intervals $A/${t}_detrw5.json 2>/dev/null && continue
  $PY $V3/analyze_all_pairs.py --scores $A/pi_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/${t}_detrw5 --detection-reweight --reweight-snr low $([ $t = pi_tdc ] && echo --time-delay) \
      > $L/${T}_analysis_${t}_detrw5.log 2>&1 || echo "full-band reweighting of $t failed"
done
echo "[$(date +%m-%d\ %H:%M)] all pairs"

# 2. enlarged calibration background
[ -f $M2/unlensed_blocks.npz ] || $PY $V3/build_uu_manifests.py --data-root $D --registered-manifests $M0 --output-dir $M2 --calibration-all \
    > $L/${T}_manifests_uu_cal.log 2>&1 || { echo "manifests with the enlarged calibration background failed"; exit 1; }
for set in uu_cal; do
  MM=$M2
  P=$W/predictions_$set; mkdir -p $P
  for vt in $MODELS; do
    IFS=: read v s t <<< "$vt"
    run=$RUNS/${v}_seed$s; [ -f $run/summary.json ] || continue
    if [ ! -f $P/${t}_predictions_0228_sis.csv.gz ]; then
      if [ $set = uu_cal ]; then
        predict $v $t $run $D SIS $A/${t}_allpairs_0228_sis.npz $MM $P $L/${T}_infer_${set}_$t.log
      else
        $PY $V3/infer_v3.py --root $D --run-dir $run --manifest-dir $MM --output-dir $P --device cuda:$GPU --tag $t \
            > $L/${T}_infer_${set}_$t.log 2>&1
      fi || { echo "manifest scoring of $t ($set) failed"; continue; }
    fi
    [ -f $P/${t}_tdc_predictions_0228_sis.csv.gz ] || $PY $V3/combine_td.py --root $D --manifest-dir $MM --pred-dir $P --variant $t \
        --span-from 0228 --suffix tdc >> $L/${T}_td_$set.log 2>&1 || echo "time delay of $t ($set) failed"
  done
  if [ $set = uu_cal ]; then fp32_only $P sis || { echo "analysis of $set skipped"; continue; }; fi
  compare $P $MM $W/compare_$set sis $PAIRS $TD_PAIRS
  $PY $V3/collect_v3.py --work $W --compare-dir compare_$set --out $W/collected_$set.json > $L/${T}_collected_$set.md 2>&1
  boot $P sis $W/threshold_bootstrap_$set.json $PAIRS $TD_PAIRS
  echo "[$(date +%m-%d\ %H:%M)] manifests $set"
done

# 3. elliptical-NFW sets
if [ $CFG = ET3 ]; then
  for set in nfw nfwm; do
    DN=$D; MN0=$WM/manifests_nfw; MN=$WM/manifests_nfw_uu
    if [ $set = nfwm ]; then
      DN=$REV/data_v3_ET2m; MN0=$W/manifests_nfwm; MN=$W/manifests_nfwm_uu
      [ -f $MN0/pair_manifest_audit.json ] || $PY $BUILDER --data-root $DN --output-dir $MN0 --families SIS,NFW > $L/${T}_${set}_manifests.log 2>&1 \
        || { echo "manifests of $set failed"; continue; }
      [ -f $MN/unlensed_blocks.npz ] || $PY $V3/build_uu_manifests.py --data-root $DN --registered-manifests $MN0 --output-dir $MN --family NFW \
        > $L/${T}_${set}_manifests_uu.log 2>&1 || { echo "unlensed-pair manifests of $set failed"; continue; }
    fi
    MN2=$W/manifests_${set}_uu_cal
    [ -f $MN2/unlensed_blocks.npz ] || $PY $V3/build_uu_manifests.py --data-root $DN --registered-manifests $MN0 --output-dir $MN2 --family NFW \
        --calibration-all > $L/${T}_${set}_manifests_uu_cal.log 2>&1 || { echo "enlarged-calibration manifests of $set failed"; continue; }
    PN=$W/predictions_${set}_uu_cal; AN=$W/allpairs_${set}
    mkdir -p $PN $AN
    for vt in $NFW_MODELS; do
      IFS=: read v s t <<< "$vt"
      run=$RUNS/${v}_seed$s; [ -f $run/summary.json ] || continue
      if is_pi $v && [ ! -f $AN/${t}.json ]; then
        $PY $V3/score_all_pairs.py --root $DN --family NFW --run-dir $run --manifest-dir $MN0 --output-dir $AN --tag $t \
            --device cuda:$GPU > $L/${T}_${set}_allpairs_$t.log 2>&1 || { echo "all-pairs scoring of $t on $set failed"; continue; }
        $PY $V3/analyze_all_pairs.py --scores $AN/${t}_allpairs_0228_nfw.npz --root $DN --family NFW --registered-manifests $MN0 \
            --uu-manifests $MN --output $AN/${t} > $L/${T}_${set}_analysis_$t.log 2>&1 || echo "analysis of $t on $set failed"
      fi
      [ -f $PN/${t}_predictions_0228_nfw.csv.gz ] || predict $v $t $run $DN NFW $AN/${t}_allpairs_0228_nfw.npz $MN2 $PN \
          $L/${T}_${set}_infer_$t.log || echo "manifest scoring of $t on $set failed"
    done
    fp32_only $PN nfw || { echo "analysis of $set skipped"; continue; }
    compare $PN $MN2 $W/compare_${set}_uu_cal nfw pi:cqt pi:early pi:v2info pi_s43:cqt
    $PY $V3/collect_v3.py --work $W --compare-dir compare_${set}_uu_cal --family nfw --out $W/collected_${set}_uu_cal.json > $L/${T}_${set}_collected.md 2>&1
    boot $PN nfw $W/threshold_bootstrap_${set}_uu_cal.json pi:cqt pi:early pi:v2info pi_s43:cqt
    echo "[$(date +%m-%d\ %H:%M)] $set"
  done
fi

# 4. window offsets (Addendum 11)
if [ -f $RUNS/pi_seed42/summary.json ] && [ ! -f $A/pi_jit.json ]; then
  $PY $V3/score_all_pairs.py --root $D --run-dir $RUNS/pi_seed42 --manifest-dir $M0 --output-dir $A --tag pi_jit --device cuda:$GPU \
      --offset-jitter-seed 20261127 > $L/${T}_allpairs_pi_jit.log 2>&1 || echo "offset scoring failed"
  $PY $V3/analyze_all_pairs.py --scores $A/pi_jit_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/pi_jit > $L/${T}_analysis_pi_jit.log 2>&1 || echo "offset analysis failed"
fi
if [ -f $RUNS/pi_seed42/summary.json ] && [ ! -f $A/pi_jit1.json ]; then   # Addendum 19: offsets of at most one step of 1/128 s
  $PY $V3/score_all_pairs.py --root $D --run-dir $RUNS/pi_seed42 --manifest-dir $M0 --output-dir $A --tag pi_jit1 --device cuda:$GPU \
      --offset-jitter-seed 20261128 --offset-jitter-units 1 > $L/${T}_allpairs_pi_jit1.log 2>&1 || echo "small-offset scoring failed"
  $PY $V3/analyze_all_pairs.py --scores $A/pi_jit1_allpairs_0228_sis.npz --root $D --registered-manifests $M0 --uu-manifests $M \
      --output $A/pi_jit1 > $L/${T}_analysis_pi_jit1.log 2>&1 || echo "small-offset analysis failed"
fi
echo FINISH_${CFG}_DONE
