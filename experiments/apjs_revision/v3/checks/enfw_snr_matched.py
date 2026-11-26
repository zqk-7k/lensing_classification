#!/usr/bin/env python3
"""Efficiency of a PI-type model on the elliptical-NFW set and on the galaxy set in the same bins of the
fainter image's network S/N, at the same thresholds (not part of Addendum 7; computed after its scores).

Both analyses use the same unlensed events and therefore the same calibration background, so their
thresholds coincide (checked here). The NFW pairs are several times louder than the galaxy pairs, and
efficiency is governed by the fainter image's S/N, so the two sets are compared bin by bin; the NFW
pairs are also split by the types of their two images.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

EDGES = [0, 15, 20, 30, 45, 70, 110, 1e9]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--work", required=True); ap.add_argument("--tag", default="pi")
ap.add_argument("--out", required=True)
a = ap.parse_args()
root, work = Path(a.root), Path(a.work)
sets = {"galaxy": ("SIS", work / "allpairs" / f"{a.tag}_allpairs_0228_sis.npz", work / "allpairs" / f"{a.tag}.json"),
        "NFW": ("NFW", work / "allpairs_nfw" / f"{a.tag}_allpairs_0228_nfw.npz", work / "allpairs_nfw" / f"{a.tag}.json")}
thr = {k: {f: o["threshold_logit"] for f, o in json.loads(p[2].read_text())["operating_points"].items()} for k, p in sets.items()}
assert thr["galaxy"] == thr["NFW"], "thresholds differ between the two analyses"
out = {"model": a.tag, "thresholds_logit": thr["NFW"], "snr_bin_edges": EDGES[:-1] + ["inf"], "sets": {}}
names = {1: "I", 2: "II", 3: "III"}
for name, (fam, npz, _) in sets.items():
    z = np.load(npz)
    meta = pd.read_csv(root / f"{fam}_data_0228" / "pair_meta.csv")
    ids = z["evaluation_lensed_ids"]; pos = z["evaluation_pos"]
    m = meta.iloc[ids]
    faint = np.minimum(m.snr_net_1.to_numpy(), m.snr_net_2.to_numpy())
    ptype = np.array(["-".join(sorted([names[int(x)], names[int(y)]])) for x, y in zip(m.type_1, m.type_2)])
    rows = {"all": np.ones(len(pos), bool)}
    rows.update({f"S/N {EDGES[i]}-{EDGES[i + 1] if EDGES[i + 1] < 1e8 else 'inf'}": (faint >= EDGES[i]) & (faint < EDGES[i + 1]) for i in range(len(EDGES) - 1)})
    rows.update({f"types {t}": ptype == t for t in sorted(set(ptype))})
    res = {}
    for label, sel in rows.items():
        n = int(sel.sum())
        res[label] = {"pairs": n, "median_fainter_snr": float(np.median(faint[sel])) if n else None,
                      **{f: {"efficiency": float((pos[sel] >= t).mean()) if n else None, "wilson95": wilson(int((pos[sel] >= t).sum()), n)}
                         for f, t in thr["NFW"].items()}}
    out["sets"][name] = res
Path(a.out).write_text(json.dumps(out, indent=1))
for label in out["sets"]["NFW"]:
    line = f"{label:14s}"
    for name in ("galaxy", "NFW"):
        r = out["sets"][name].get(label)
        line += f" | {name}: " + ("-" if r is None or r["pairs"] == 0 else f"n {r['pairs']:5d} " + " ".join(f"{f}: {100 * r[f]['efficiency']:5.1f}" for f in thr["NFW"]))
    print(line)
