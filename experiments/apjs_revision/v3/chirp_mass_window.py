#!/usr/bin/env python3
"""Thresholds among pairs of unlensed events of similar chirp mass (PROTOCOL_V3.md, Addendum 20).

Descriptive. The pairs of unlensed events that pass the thresholds of a PI-type network are pairs of nearly equal
detector-frame chirp mass, and the two images of a lensed source have the same detector-frame chirp mass. This
script asks what the network adds for a search that already compares only events of similar chirp mass: for
windows |ln(Mc_i / Mc_j)| < w (catalog values, that is, chirp masses known exactly), the threshold for a target
false-positive probability is the "higher" quantile of the scores of the calibration pairs inside the window,
and the efficiency is the fraction of all final-evaluation lensed pairs at or above it.

    chirp_mass_window.py --scores <tag>_allpairs_0228_<fam>.npz --root DATA_ROOT --output PREFIX [--time-delay]

Output: PREFIX_mchirp_window.csv, one row per window and target.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

WINDOWS = (0.02, 0.05, 0.1, 0.2, np.inf)
TARGETS = (1e-2, 1e-3)


def wilson(k: int, n: int, zq: float = 1.959964):
    p = k / n
    c = 1 + zq ** 2 / n
    h = zq * np.sqrt(p * (1 - p) / n + zq ** 2 / (4 * n ** 2))
    return (p + zq ** 2 / (2 * n) - h) / c, (p + zq ** 2 / (2 * n) + h) / c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--family", default="SIS")
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-delay", action="store_true", help="add the time-delay term (span of the searched catalog), as analyze_all_pairs.py does")
    a = ap.parse_args()
    z = np.load(a.scores)
    um = pd.read_csv(a.root / "Unlensed_data_0228/event_meta.csv")
    assert (um.catalog_index.to_numpy() == np.arange(len(um))).all()
    lnmc_all = 0.6 * np.log(um.mass_1.to_numpy() * um.mass_2.to_numpy()) - 0.2 * np.log(um.mass_1.to_numpy() + um.mass_2.to_numpy())

    td = None
    if a.time_delay:
        p22 = pd.read_csv(a.root / f"{a.family}_data_0222/pair_meta.csv")
        p28 = pd.read_csv(a.root / f"{a.family}_data_0228/pair_meta.csv")
        t_all = np.r_[p28.geocent_time, p28.geocent_time + p28.delay_s, um.geocent_time]
        T = float(t_all.max() - t_all.min())
        kde = gaussian_kde(np.log(np.abs(p22.delay_s.to_numpy())))
        grid = np.linspace(0.0, np.log(T), 40001)
        log_kde = np.log(kde(grid))

        def td(dt):
            dt = np.clip(np.abs(dt), 1.0, T * (1 - 1e-9))
            ln = np.log(dt)
            return np.interp(ln, grid, log_kde) - ln - np.log(2.0 * (T - dt) / T ** 2)

    part = {}
    for name in ("calibration", "evaluation"):
        ids = z[f"{name}_unlensed_ids"]
        i, j = np.triu_indices(len(ids), 1)
        uu = z[f"{name}_uu"].astype(np.float64)
        pos = z[f"{name}_pos"].astype(np.float64)
        if td is not None:
            t = um.geocent_time.to_numpy()[ids]
            uu = uu + td(t[i] - t[j])
            pos = pos + td(p28.delay_s.to_numpy()[z[f"{name}_lensed_ids"]])
        part[name] = dict(uu=uu, pos=pos, dln=np.abs(lnmc_all[ids][i] - lnmc_all[ids][j]))
    cal, ev = part["calibration"], part["evaluation"]
    rows = []
    for w in WINDOWS:
        in_cal, in_ev = cal["dln"] < w, ev["dln"] < w
        s_cal, s_ev = cal["uu"][in_cal], ev["uu"][in_ev]
        for f in TARGETS:
            thr = float(np.quantile(s_cal, 1 - f, method="higher"))
            k = int((ev["pos"] >= thr).sum())
            lo, hi = wilson(k, len(ev["pos"]))
            rows.append({"statistic": "logit_td" if a.time_delay else "logit", "window": w, "target_fpp": f,
                         "calibration_pairs_in_window": int(in_cal.sum()), "fraction_of_calibration_pairs": float(in_cal.mean()),
                         "evaluation_pairs_in_window": int(in_ev.sum()), "fraction_of_evaluation_pairs": float(in_ev.mean()),
                         "threshold": thr, "calibration_pairs_above": int((s_cal >= thr).sum()),
                         "achieved_fpp_in_window": float((s_ev >= thr).mean()),
                         "evaluation_lensed_pairs": int(len(ev["pos"])), "detected": k, "efficiency": k / len(ev["pos"]),
                         "efficiency_wilson_low": lo, "efficiency_wilson_high": hi})
    d = pd.DataFrame(rows)
    out = Path(f"{a.output}_mchirp_window.csv")
    d.to_csv(out, index=False, float_format="%.6g")
    print(d[["statistic", "window", "target_fpp", "fraction_of_calibration_pairs", "calibration_pairs_above", "achieved_fpp_in_window", "efficiency"]].to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
