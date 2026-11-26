#!/usr/bin/env python3
"""Efficiency of every scored model on the elliptical-NFW set and on the galaxy set in the same bins of
the fainter image's network S/N, from the frozen analyses on the unlensed-pair manifests (not part of
Addendum 7; computed after its scores). Each analysis uses its own registered thresholds (calibration
quantiles of the same 100 000 unlensed pairs)."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

EDGES = [0, 15, 20, 30, 45, 70, 110, 1e9]
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
work = Path(a.work)
# model -> (comparison directory, slot)
WHERE = {"pi": ("pi_vs_cqt", "pi_resnet", "pi_score"), "cqt": ("pi_vs_cqt", "cqt_deit", "cqt_deit_score"),
         "early": ("pi_vs_early", "cqt_deit", "cqt_deit_score"), "v2info": ("pi_vs_v2info", "cqt_deit", "cqt_deit_score"),
         "pi_s43": ("pi_s43_vs_cqt", "pi_resnet", "pi_score")}
out = {"snr_bin_edges": EDGES[:-1] + ["inf"], "target_fpp": "0.001", "models": {}}
for model, (cmp_dir, slot, col) in WHERE.items():
    res = {}
    for name, (sub, fam) in {"galaxy": ("compare_uu", "sis"), "NFW": ("compare_nfw_uu", "nfw")}.items():
        core = work / sub / cmp_dir / "core"
        if not (core / "core_results.json").exists():
            continue
        thr = json.loads((core / "core_results.json").read_text())["results"][fam]["thresholds"][slot]
        u = pd.read_csv(core / f"unified_predictions_0228_{fam}.csv.gz")
        ev = u[(u.calibration_or_evaluation == "evaluation") & (u.label == 1)]
        rows = {"all": np.ones(len(ev), bool)}
        rows.update({f"S/N {EDGES[i]}-{EDGES[i + 1] if EDGES[i + 1] < 1e8 else 'inf'}": ((ev.rho_min >= EDGES[i]) & (ev.rho_min < EDGES[i + 1])).to_numpy()
                     for i in range(len(EDGES) - 1)})
        res[name] = {label: {"pairs": int(sel.sum()),
                             **{f: (float((ev[col].to_numpy()[sel] >= t).mean()) if sel.any() else None) for f, t in thr.items()}}
                     for label, sel in rows.items()}
    out["models"][model] = res
Path(a.out).write_text(json.dumps(out, indent=1))
for model, res in out["models"].items():
    if len(res) < 2:
        print(model, "missing", [k for k in ("galaxy", "NFW") if k not in res]); continue
    print(f"{model}: efficiency % at P_f = 1e-3 (pairs)   galaxy | NFW")
    for label in res["NFW"]:
        g, n = res["galaxy"][label], res["NFW"][label]
        f = lambda r: "    -      " if r["0.001"] is None else f"{100 * r['0.001']:5.1f} ({r['pairs']:4d})"
        print(f"   {label:13s} {f(g)} | {f(n)}")
