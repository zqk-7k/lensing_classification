#!/usr/bin/env python3
"""Collect the small result files of a v3 analysis into one directory that can be kept under version
control, and write the per-pair scores of the lensed pairs.

  export_results.py --base /root/autodl-tmp/apjs_rev --cfg ET3 --out results_uu/ET3
  export_results.py --base /root/autodl-tmp/apjs_rev --cfg O4  --out results_uu/O4

Copied (absolute paths inside the files are made relative to --base or to the repository):
  all-pairs analyses        <tag>.json, <tag>_roc.csv, <tag>_roc_intervals.csv, <tag>_allpairs_*.metadata.json
  manifest analyses         collected_<set>.json, threshold_bootstrap_<set>.{json,txt}, ..._roc.csv,
                            pair_manifest_audit_<set>.json                       (<set>: uu_cal)
  training                  training/<run>_{history.csv,summary.json,config.json}
  ET3 only                  the same for the elliptical-NFW sets, in <out>_NFW (unscaled) and <out>_NFWm
                            (amplitudes scaled to the S/N of the galaxy pairs)

Written here:
  <tag>_lensed_scores.csv   one row per lensed pair of both partitions: catalog index, source block, logit
                            and the time-delay log ratio ln[p_L(dt) / p_U(dt)] of analyze_all_pairs.py. The
                            efficiencies recomputed from this file at the thresholds of <tag>.json and
                            <tag>_tdc.json must equal the ones stored there (checked).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


REPO = Path(__file__).resolve().parents[3]


def relativize(text: str, base: Path) -> str:
    return text.replace(str(base) + "/", "").replace(str(REPO) + "/", "")


def copy_text(src: Path, dst: Path, base: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(relativize(src.read_text(), base))


def td_log_ratio(root: Path, fam: str):
    """ln[p_L(dt) / p_U(dt)] exactly as in analyze_all_pairs.py --time-delay."""
    p22 = pd.read_csv(root / f"{fam}_data_0222/pair_meta.csv")
    p28 = pd.read_csv(root / f"{fam}_data_0228/pair_meta.csv"); u28 = pd.read_csv(root / "Unlensed_data_0228/event_meta.csv")
    t_all = np.r_[p28.geocent_time, p28.geocent_time + p28.delay_s, u28.geocent_time]
    T = float(t_all.max() - t_all.min())
    kde = gaussian_kde(np.log(np.abs(p22.delay_s.to_numpy())))
    grid = np.linspace(0.0, np.log(T), 40001)
    log_kde = np.log(kde(grid))
    dt = np.clip(np.abs(p28.delay_s.to_numpy()), 1.0, T * (1 - 1e-9))
    ln = np.log(dt)
    return (np.interp(ln, grid, log_kde) - ln - np.log(2.0 * (T - dt) / T ** 2)).astype(np.float32), T


def lensed_scores(npz: Path, root: Path, fam: str, manifests: Path, out: Path, analysis: Path, analysis_td: Path | None):
    z = np.load(npz)
    td = None
    if analysis_td is not None and analysis_td.exists():
        td, _ = td_log_ratio(root, fam)
    rows = []
    for part in ("calibration", "evaluation"):
        man = pd.read_csv(manifests / f"0228_{fam.lower()}_{part}_pairs.csv.gz")
        man = man[man.label == 1]
        block = dict(zip(man.left_source_id.astype(int), man.source_block_id.astype(int)))
        ids = z[f"{part}_lensed_ids"].astype(int)
        d = pd.DataFrame({"partition": part, "catalog_index": ids, "source_block_id": [block[int(i)] for i in ids],
                          "logit": z[f"{part}_pos"].astype(np.float32)})
        if td is not None:
            d["td_log_ratio"] = td[ids]
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    ev = d[d.partition == "evaluation"]
    for path, col in ((analysis, None), (analysis_td, "td_log_ratio")):
        if path is None or not path.exists():
            continue
        stat = ev.logit.to_numpy() if col is None else (ev.logit.to_numpy() + ev[col].to_numpy()).astype(np.float32)
        for f, o in json.loads(path.read_text())["operating_points"].items():
            eff = float((stat >= np.float32(o["threshold_logit"])).mean())
            assert abs(eff - o["efficiency"]) < 1e-12, (path.name, f, eff, o["efficiency"])
    d.to_csv(out, index=False, float_format="%.9g")   # nine digits: float32 values are read back exactly
    return len(d)


def export_allpairs(src: Path, dst: Path, base: Path, root: Path, fam: str, manifests: Path, td: bool):
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.json")) + sorted(src.glob("*_roc.csv")) + sorted(src.glob("*_roc_intervals.csv")):
        if f.name.endswith("_detrw_roc.csv"):      # written by an earlier version of the analysis; unweighted, not used
            continue
        copy_text(f, dst / f.name, base)
    for npz in sorted(src.glob(f"*_allpairs_0228_{fam.lower()}.npz")):
        tag = npz.name.split("_allpairs_")[0]
        if not (src / f"{tag}.json").exists():
            continue
        n = lensed_scores(npz, root, fam, manifests, dst / f"{tag}_lensed_scores.csv", src / f"{tag}.json",
                          src / f"{tag}_tdc.json" if td else None)
        print(f"  {tag}: {n} lensed pairs", flush=True)


def sign_correction_effect(work: Path, dst: Path):
    """Efficiencies before and after the correction of the type-II sign (PROTOCOL_V3.md, Addendum 16), for the
    networks that had been scored on the uncorrected catalogs; the thresholds must be the same."""
    old_dir, out = work / "before_sign_fix" / "allpairs", {}
    for old in sorted(old_dir.glob("*.json")) if old_dir.is_dir() else []:
        new = work / "allpairs" / old.name
        if "detrw" in old.name or "jit" in old.name or not new.exists():
            continue
        a, b = json.loads(old.read_text()), json.loads(new.read_text())
        if "operating_points" not in a or "operating_points" not in b or Path(a["scores"]).name != Path(b["scores"]).name:
            continue
        if a.get("statistic") != b.get("statistic"):
            continue
        row = {}
        for f, o in a["operating_points"].items():
            n = b["operating_points"][f]
            same_thr = abs(o["threshold_logit"] - n["threshold_logit"]) < 1e-4
            row[f] = {"efficiency_before": o["efficiency"], "efficiency_after": n["efficiency"],
                      "threshold_unchanged": bool(same_thr), "achieved_fpp_before": o["achieved_fpp"], "achieved_fpp_after": n["achieved_fpp"]}
        out[old.stem] = row
    if out:
        (dst / "sign_correction_effect.json").write_text(json.dumps(out, indent=1))
        print("  sign correction:", {t: [round(100 * (r[f]["efficiency_after"] - r[f]["efficiency_before"]), 2) for f in r] for t, r in out.items()}, flush=True)


def export_manifest_sets(work: Path, dst: Path, base: Path, sets, manifest_dirs):
    for s in sets:
        for name in (f"collected_{s}.json", f"threshold_bootstrap_{s}.json", f"threshold_bootstrap_{s}.txt",
                     f"threshold_bootstrap_{s}_roc.csv"):
            if (work / name).exists():
                copy_text(work / name, dst / name, base)
        audit = manifest_dirs.get(s)
        if audit is not None and (audit / "pair_manifest_audit.json").exists():
            copy_text(audit / "pair_manifest_audit.json", dst / f"pair_manifest_audit_{s}.json", base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cfg", required=True, choices=("ET3", "O4"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, out = Path(a.base), Path(a.out)
    if a.cfg == "ET3":
        root, work, wman = base / "data_v3_ET2", base / "work_v3_ET3", base / "work_v3_ET2"
    else:
        root, work, wman = base / "data_v3_O4", base / "work_v3_O4", base / "work_v3_O4"
    print(a.cfg, "galaxy lenses", flush=True)
    export_allpairs(work / "allpairs", out, base, root, "SIS", wman / "manifests", td=True)
    sign_correction_effect(work, out)
    if (root / "SIS_data_0228" / "type2_sign_correction.json").exists():
        copy_text(root / "SIS_data_0228" / "type2_sign_correction.json", out / "type2_sign_correction.json", base)
    export_manifest_sets(work, out, base, ("uu_cal",), {"uu_cal": wman / "manifests_uu_cal"})
    for run in sorted((work / "runs").glob("*_seed*")):
        for name in ("history.csv", "summary.json", "config.json"):
            if (run / name).exists() and (run / "summary.json").exists():
                copy_text(run / name, out / "training" / f"{run.name}_{name}", base)
    if a.cfg == "ET3":
        for s, sub, droot, man0 in (("nfw", "_NFW", base / "data_v3_ET2", wman / "manifests_nfw"),
                                    ("nfwm", "_NFWm", base / "data_v3_ET2m", work / "manifests_nfwm")):
            dst = out.parent / (out.name + sub)
            print(a.cfg, s, flush=True)
            export_allpairs(work / f"allpairs_{s}", dst, base, droot, "NFW", man0, td=False)
            for meta in sorted((droot / "NFW_data_0228").glob("generation_meta_nfw*.json")):      # how the set was built
                copy_text(meta, dst / meta.name, base)
            if (droot / "NFW_data_0228" / "type2_sign_correction.json").exists():
                copy_text(droot / "NFW_data_0228" / "type2_sign_correction.json", dst / "type2_sign_correction.json", base)
            export_manifest_sets(work, dst, base, (f"{s}_uu_cal",), {f"{s}_uu_cal": work / f"manifests_{s}_uu_cal"})
    for f in out.parent.glob(out.name + "*/**/*"):
        if f.is_file() and f.suffix in (".json", ".csv", ".txt", ".md"):
            assert str(base) not in f.read_text() and str(REPO) not in f.read_text(), f"absolute path left in {f}"
    print("exported to", out)


if __name__ == "__main__":
    main()
