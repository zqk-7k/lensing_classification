#!/usr/bin/env bash
# Build the v4 Zenodo payloads on the analysis server (the analysis of experiments/apjs_revision/v3 on the
# catalogs with corrected type-II sign; PROTOCOL_V3.md, Addenda 10 to 21).
#
#   bash release/zenodo/build_v4_release.sh analysis   # trained networks, scores, result files -> $OUT/software/
#   bash release/zenodo/build_v4_release.sh source     # git archive of HEAD                    -> $OUT/software/
#   bash release/zenodo/build_v4_release.sh catalogs   # strain catalogs                        -> $OUT/dataset/
#
# Nothing here is uploaded; release/zenodo/deposit_v3.py does that and stops at a draft.
# release/zenodo/check_v4_payloads.py compares the payloads with the files they were packed from.
set -euo pipefail
BASE=${BASE:-/root/autodl-tmp/apjs_rev}
OUT=${OUT:-$BASE/zenodo_v4}
EXPORT=${EXPORT:-$BASE/export_final}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
GZ=$(command -v pigz >/dev/null && echo "pigz -p 16" || echo gzip)

manifest() {  # sha256 of every regular file under $1, paths relative to $1
  (cd "$1" && find -L . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
}
link() { [ -e "$1" ] && ln -s "$1" "$2" || echo "missing: $1"; }

case "${1:-}" in
analysis)
  S=$OUT/stage_analysis/pi-resnet-v4-analysis; rm -rf "$OUT/stage_analysis"; mkdir -p "$S" "$OUT/software"
  for cfg in ET O4; do
    W=$([ $cfg = ET ] && echo "$BASE/work_v3_ET3" || echo "$BASE/work_v3_O4")
    WM=$([ $cfg = ET ] && echo "$BASE/work_v3_ET2" || echo "$BASE/work_v3_O4")
    mkdir -p "$S/$cfg/runs" "$S/$cfg/all_pairs" "$S/$cfg/common_set"
    for r in "$W"/runs/*/; do                       # every trained network: best checkpoint, configuration, history, split
      n=$(basename "$r"); [ -f "$r/summary.json" ] || continue
      mkdir -p "$S/$cfg/runs/$n"
      for f in best.pt config.json history.csv split.npz summary.json; do [ -e "$r/$f" ] && ln -s "$r/$f" "$S/$cfg/runs/$n/$f"; done
    done
    # all-pairs scores: the analyses of every network; the score arrays of the seed-42 PI-ResNet only (the others are
    # reproduced from the checkpoints and the catalogs with score_all_pairs.py)
    for f in "$W"/allpairs/*.json "$W"/allpairs/*_roc.csv "$W"/allpairs/*_roc_intervals.csv; do [ -e "$f" ] && ln -s "$f" "$S/$cfg/all_pairs/"; done
    link "$W/allpairs/pi_allpairs_0228_sis.npz" "$S/$cfg/all_pairs/pi_allpairs_0228_sis.npz"
    for d in predictions_uu_cal compare_uu_cal predictions_uu_cal_means; do link "$W/$d" "$S/$cfg/common_set/$d"; done
    for f in collected_uu_cal.json threshold_bootstrap_uu_cal.json threshold_bootstrap_uu_cal.txt threshold_bootstrap_uu_cal_roc.csv \
             threshold_bootstrap_uu_cal_means.json threshold_bootstrap_uu_cal_means.txt threshold_bootstrap_uu_cal_means_roc.csv; do
      link "$W/$f" "$S/$cfg/common_set/$f"; done
    link "$WM/manifests" "$S/$cfg/manifests_split"
    link "$WM/manifests_uu_cal" "$S/$cfg/manifests_common_set"
  done
  for s in nfw nfwm; do                             # elliptical-NFW sets (ET networks)
    W=$BASE/work_v3_ET3; mkdir -p "$S/ET/$s"
    for f in "$W"/allpairs_$s/*.json "$W"/allpairs_$s/*_roc*.csv; do [ -e "$f" ] && ln -s "$f" "$S/ET/$s/"; done
    for d in predictions_${s}_uu_cal compare_${s}_uu_cal manifests_${s}_uu_cal; do [ -e "$W/$d" ] && ln -s "$W/$d" "$S/ET/$s/$d"; done
    for f in collected_${s}_uu_cal.json threshold_bootstrap_${s}_uu_cal.json threshold_bootstrap_${s}_uu_cal.txt; do [ -e "$W/$f" ] && ln -s "$W/$f" "$S/ET/$s/$f"; done
  done
  link "$EXPORT" "$S/results"                         # the result files kept in the repository (results_uu)
  mkdir -p "$S/generation"
  for d in data_v3_ET3 data_v3_ET2 data_v3_O4; do link "$BASE/$d/generation_meta_v3.json" "$S/generation/${d}_generation_meta_v3.json"; done
  for cfg in ET O4; do link "$BASE/ler_$cfg/ler_data_$cfg/ler_params.json" "$S/generation/ler_params_$cfg.json"; done
  for f in "$BASE"/data_v3_*/*/type2_sign_correction.json "$BASE"/data_v3_ET2*/NFW_data_0228/generation_meta_nfw*.json; do
    [ -L "$(dirname "$f")" ] && continue
    ln -s "$f" "$S/generation/$(basename "$(dirname "$(dirname "$f")")")_$(basename "$(dirname "$f")")_$(basename "$f")"
  done
  link "$BASE/bench" "$S/bench"
  manifest "$S"
  (cd "$OUT/stage_analysis" && tar -chf - pi-resnet-v4-analysis | $GZ > "$OUT/software/pi-resnet-v4-analysis.tar.gz")
  (cd "$OUT/software" && sha256sum pi-resnet-v4-analysis.tar.gz > pi-resnet-v4-analysis.tar.gz.sha256)
  (cd "$OUT/stage_analysis" && find -L pi-resnet-v4-analysis -type f | sort > "$OUT/software/pi-resnet-v4-analysis.filelist.txt")
  ;;
source)
  mkdir -p "$OUT/software"
  sha=$(git -C "$REPO" rev-parse --short=12 HEAD)
  git -C "$REPO" archive --format=tar.gz --prefix="lensing_classification-$sha/" -o "$OUT/software/lensing_classification-src.tar.gz" HEAD
  (cd "$OUT/software" && sha256sum lensing_classification-src.tar.gz > lensing_classification-src.tar.gz.sha256)
  echo "$sha" > "$OUT/software/lensing_classification-src.commit.txt"
  ;;
catalogs)
  mkdir -p "$OUT/dataset"
  pack() {  # pack ROOT DIR NAME: one tar per catalog directory
    [ -s "$OUT/dataset/$3.tar" ] || tar -C "$BASE/$1" -chf "$OUT/dataset/$3.tar" "$2"
  }
  pack data_v3_ET3 SIS_data_0222      v4_ET_development_lensed
  pack data_v3_ET3 Unlensed_data_0222 v4_ET_development_unlensed
  pack data_v3_ET2 SIS_data_0228      v4_ET_evaluation_lensed
  pack data_v3_ET2 Unlensed_data_0228 v4_ET_evaluation_unlensed
  pack data_v3_ET2 NFW_data_0228      v4_ET_evaluation_NFW
  pack data_v3_ET2m NFW_data_0228     v4_ET_evaluation_NFW_snr_matched
  pack data_v3_O4 SIS_data_0222       v4_O4_development_lensed
  pack data_v3_O4 Unlensed_data_0222  v4_O4_development_unlensed
  pack data_v3_O4 SIS_data_0228       v4_O4_evaluation_lensed
  pack data_v3_O4 Unlensed_data_0228  v4_O4_evaluation_unlensed
  cp "$BASE/data_v3_ET3/generation_meta_v3.json" "$OUT/dataset/v4_ET_development_generation_meta_v3.json"
  cp "$BASE/data_v3_ET2/generation_meta_v3.json" "$OUT/dataset/v4_ET_evaluation_generation_meta_v3.json"
  cp "$BASE/data_v3_O4/generation_meta_v3.json" "$OUT/dataset/v4_O4_generation_meta_v3.json"
  for cfg in ET O4; do cp "$BASE/ler_$cfg/ler_data_$cfg/ler_params.json" "$OUT/dataset/v4_ler_params_$cfg.json"; done
  (cd "$OUT/dataset" && sha256sum *.tar *.json > SHA256SUMS)
  ;;
*) echo "usage: $0 analysis|source|catalogs"; exit 2 ;;
esac
ls -la "$OUT"/*/ 2>/dev/null
