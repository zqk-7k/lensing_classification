#!/usr/bin/env bash
# After finish_v3.sh ET3 and finish_v3.sh O4: export of the small result files, the descriptive
# analyses of PROTOCOL_V3.md, Addendum 13, the example pair of the figure and the catalog summary.
#   export_v3.sh OUT_DIR        (writes OUT_DIR/ET3, OUT_DIR/ET3_NFW, OUT_DIR/ET3_NFWm, OUT_DIR/O4)
set -uo pipefail
OUT=$1
REPO=/root/autodl-tmp/wjx_project/classcify-gw-lensing-pairs-main
V3=$REPO/experiments/apjs_revision/v3
PY=/root/miniconda3/bin/python
REV=/root/autodl-tmp/apjs_rev
export LD_LIBRARY_PATH=/root/miniconda3/lib TMPDIR=/root/autodl-tmp/tmp MPLCONFIGDIR=/root/autodl-tmp/tmp/mpl OMP_NUM_THREADS=4
for CFG in ET3 O4; do
  case $CFG in
    ET3) D=$REV/data_v3_ET2; W=$REV/work_v3_ET3; WM=$REV/work_v3_ET2 ;;
    O4)  D=$REV/data_v3_O4;  W=$REV/work_v3_O4;  WM=$W ;;
  esac
  # mean of the logits of the four PI-ResNet trainings (PROTOCOL_V3.md, Addendum 20)
  A=$W/allpairs
  if [ -f $A/pi_s45_allpairs_0228_sis.npz ]; then
    [ -f $A/pi_mean_allpairs_0228_sis.npz ] || $PY $V3/average_scores.py --scores $A/pi_allpairs_0228_sis.npz $A/pi_s43_allpairs_0228_sis.npz \
        $A/pi_s44_allpairs_0228_sis.npz $A/pi_s45_allpairs_0228_sis.npz --output $A/pi_mean_allpairs_0228_sis.npz || echo "mean of the trainings ($CFG) failed"
    for sfx in "" _tdc; do
      grep -q roc_intervals $A/pi_mean${sfx}.json 2>/dev/null && continue
      $PY $V3/analyze_all_pairs.py --scores $A/pi_mean_allpairs_0228_sis.npz --root $D --registered-manifests $WM/manifests --uu-manifests $WM/manifests_uu \
          --output $A/pi_mean${sfx} $([ -n "$sfx" ] && echo --time-delay) > /dev/null || echo "analysis of pi_mean$sfx ($CFG) failed"
    done
  fi
  $PY $V3/export_results.py --base $REV --cfg $CFG --out $OUT/$CFG || { echo "export of $CFG failed"; exit 1; }
  for npz in $W/allpairs/*_allpairs_0228_sis.npz; do
    t=$(basename $npz _allpairs_0228_sis.npz)
    [ -f $W/allpairs/$t.json ] || continue
    $PY $V3/background_anatomy.py --scores $npz --analysis $W/allpairs/$t.json --root $D --output $OUT/$CFG/$t > /dev/null \
        || echo "background anatomy of $t ($CFG) failed"
    $PY $V3/selection_function.py --results $OUT/$CFG --tag $t --pair-meta $D/SIS_data_0228/pair_meta.csv > /dev/null \
        || echo "selection function of $t ($CFG) failed"
  done
  # means of the trainings of a network on the common set of pairs (Addendum 21)
  P=$W/predictions_uu_cal; PM=$W/predictions_uu_cal_means
  case $CFG in
    ET3) MEANS="pi_mean:pi,pi_s43,pi_s44,pi_s45 early_mean:early,early_s43,early_s44,early_s45 pi3A_mean:pi3A,pi3A_s43,pi3A_s44,pi3A_s45"
         MPAIRS="pi_mean:early_mean,pi_mean:pi3A_mean,pi_mean_tdc:early_mean_tdc,pi_mean_tdc:pi3A_mean_tdc" ;;
    O4)  MEANS="pi_mean:pi,pi_s43,pi_s44,pi_s45 early_mean:early,early_s43"
         MPAIRS="pi_mean:early_mean,pi_mean_tdc:early_mean_tdc" ;;
  esac
  mtags=""
  for m in $MEANS; do
    name=${m%%:*}; members=${m#*:}
    for sfx in "" _tdc; do
      $PY $V3/average_predictions.py --pred-dir $P --tags "$(echo $members | sed "s/,/$sfx,/g")$sfx" --output-tag $name$sfx --out-dir $PM > /dev/null \
          || echo "mean of $members$sfx ($CFG) failed"
      mtags="$mtags,$name$sfx"
    done
  done
  $PY $V3/manifest_threshold_bootstrap.py --pred-dir $PM --family sis --models "${mtags#,}" --pairs "$MPAIRS" \
      --out $W/threshold_bootstrap_uu_cal_means.json > $W/threshold_bootstrap_uu_cal_means.txt 2>&1 || echo "bootstrap of the means ($CFG) failed"
  for f in threshold_bootstrap_uu_cal_means.json threshold_bootstrap_uu_cal_means.txt threshold_bootstrap_uu_cal_means_roc.csv; do
    [ -f $W/$f ] && sed "s#$REV/##g" $W/$f > $OUT/$CFG/$f
  done
  for t in pi pi_s43 pi_s44 pi_s45 pi_mean; do   # thresholds among pairs of similar chirp mass (Addendum 20)
    [ -f $W/allpairs/${t}_allpairs_0228_sis.npz ] || continue
    $PY $V3/chirp_mass_window.py --scores $W/allpairs/${t}_allpairs_0228_sis.npz --root $D --output $OUT/$CFG/$t > /dev/null \
        || echo "chirp-mass windows of $t ($CFG) failed"
    $PY $V3/chirp_mass_window.py --scores $W/allpairs/${t}_allpairs_0228_sis.npz --root $D --output $OUT/$CFG/${t}_tdc --time-delay > /dev/null \
        || echo "chirp-mass windows of ${t}_tdc ($CFG) failed"
  done
done
for s in NFW NFWm; do
  DN=$REV/data_v3_ET2; [ $s = NFWm ] && DN=$REV/data_v3_ET2m
  for f in $OUT/ET3_$s/*_lensed_scores.csv; do
    [ -f "$f" ] || continue
    t=$(basename $f _lensed_scores.csv)
    $PY $V3/selection_function.py --results $OUT/ET3_$s --tag $t --pair-meta $DN/NFW_data_0228/pair_meta.csv > /dev/null \
        || echo "selection function of $t (ET3_$s) failed"
  done
done
$PY $V3/export_example_pair.py --root $REV/data_v3_ET2 --manifest-dir $REV/work_v3_ET2/manifests --out $OUT/ET3/example_pair.npz > /dev/null \
    || echo "export of the example pair failed"
$PY $V3/population_summary.py --base $REV --out $OUT/population_summary.json > /dev/null || echo "population summary failed"
echo EXPORT_DONE
