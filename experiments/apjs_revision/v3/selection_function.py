#!/usr/bin/env python3
"""Lensing selection function of a PI-type model: the efficiency at fixed false-positive probabilities
as a function of the properties of the lensed pair (PROTOCOL_V3.md, Addendum 13). Descriptive.

Input (all in --results): <tag>_lensed_scores.csv of export_results.py, the thresholds of <tag>.json and,
when present, <tag>_tdc.json (statistic with the time delay); and the pair_meta.csv of the evaluation
catalog. Only the final-evaluation partition is used for the efficiencies; bin edges are quantiles of
the calibration partition (open outer bins), so they are not chosen on the pairs that are counted.

Output <tag>_selection.csv, one row per bin, statistic and false-positive probability:
  one-dimensional  rho_min, rho_max (network S/N of the fainter and of the louder image, from the low-
                   frequency limit of the data), mtot_det, mchirp_det (detector frame), mass_ratio,
                   delay_days, sidereal_offset (distance of the delay from a whole number of sidereal
                   days, in days, for delays above one day), image_types, n_images, has_type_III
  two-dimensional  rho_min x mtot_det, rho_min x delay_days, m1_det x m2_det;
                   rho_min x sidereal_offset (quartiles of rho_min; offset below 0.05, 0.05 to 0.3, above
                   0.3 days) and rho_half x sidereal_offset (the two halves of rho_min; the bins of the
                   one-dimensional table), both for delays above one day (PROTOCOL_V3.md, Addendum 17)
Intervals are Wilson 95 % intervals at the fixed threshold: lensed pairs come from different systems
and are independent given the threshold. They do not contain the threshold uncertainty, which is
common to all bins.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIDEREAL_DAY_S = 86164.0905
TARGETS = ("0.01", "0.001")
ONE_D = {"rho_min": 8, "rho_max": 8, "mtot_det": 8, "mchirp_det": 8, "mass_ratio": 6, "delay_days": 8}
SIDEREAL_EDGES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
SIDEREAL_CLASSES = [0.0, 0.05, 0.3, 0.5]
M_GRID = [0.0, 20.0, 30.0, 45.0, 65.0, 100.0, 150.0, np.inf]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def quantile_edges(values, count):
    inner = np.quantile(values, np.linspace(0, 1, count + 1)[1:-1])
    return np.unique(np.r_[-np.inf, inner, np.inf])


def add_properties(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["rho_min"] = np.minimum(d.snr_net_1, d.snr_net_2)
    d["rho_max"] = np.maximum(d.snr_net_1, d.snr_net_2)
    d["mtot_det"] = d.mass_1 + d.mass_2
    d["mchirp_det"] = (d.mass_1 * d.mass_2) ** 0.6 / (d.mass_1 + d.mass_2) ** 0.2
    d["mass_ratio"] = d.mass_2 / d.mass_1
    d["delay_days"] = np.abs(d.delay_s) / 86400.0
    phase = (np.abs(d.delay_s) / SIDEREAL_DAY_S) % 1.0
    d["sidereal_offset"] = np.where(np.abs(d.delay_s) > SIDEREAL_DAY_S, np.minimum(phase, 1.0 - phase), np.nan)
    types = {1: "I", 2: "II", 3: "III"}
    d["image_types"] = [types[int(a)] + "-" + types[int(b)] for a, b in zip(d.type_1, d.type_2)]
    d["has_type_III"] = np.where((d.type_1 == 3) | (d.type_2 == 3), "yes", "no")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pair-meta", required=True)
    a = ap.parse_args()
    res = Path(a.results)
    s = pd.read_csv(res / f"{a.tag}_lensed_scores.csv")
    meta = pd.read_csv(a.pair_meta).set_index("catalog_index")
    d = add_properties(s.join(meta, on="catalog_index"))
    cal, ev = d[d.partition == "calibration"], d[d.partition == "evaluation"].copy()
    stats = {"logit": (json.loads((res / f"{a.tag}.json").read_text()), ev.logit.to_numpy(np.float32))}
    if (res / f"{a.tag}_tdc.json").exists() and "td_log_ratio" in ev:
        stats["logit_td"] = (json.loads((res / f"{a.tag}_tdc.json").read_text()),
                             ev.logit.to_numpy(np.float32) + ev.td_log_ratio.to_numpy(np.float32))
    det = {}
    for name, (js, value) in stats.items():
        for f in TARGETS:
            o = js["operating_points"][f]
            det[(name, f)] = value >= np.float32(o["threshold_logit"])
            assert abs(det[(name, f)].mean() - o["efficiency"]) < 1e-12, (name, f)
    rows = []

    def emit(kind, var, mask, lo, hi, lo2=np.nan, hi2=np.nan, label=""):
        n = int(mask.sum())
        for (name, f), flag in det.items():
            k = int(flag[mask].sum())
            c0, c1 = wilson(k, n)
            rows.append({"kind": kind, "variable": var, "label": label, "x_lo": lo, "x_hi": hi, "y_lo": lo2, "y_hi": hi2,
                         "x_median": float(np.median(ev[var.split(" x ")[0].replace("rho_half", "rho_min")].to_numpy()[mask])) if n and kind != "category" else np.nan,
                         "statistic": name, "target_fpp": float(f), "n": n, "detected": k,
                         "efficiency": k / n if n else np.nan, "ci_low": c0, "ci_high": c1})

    for var, count in ONE_D.items():
        e = quantile_edges(cal[var].to_numpy(), count)
        b = np.digitize(ev[var].to_numpy(), e[1:-1])
        for c in range(len(e) - 1):
            emit("1d", var, b == c, e[c], e[c + 1])
    so = ev.sidereal_offset.to_numpy()
    for lo, hi in zip(SIDEREAL_EDGES[:-1], SIDEREAL_EDGES[1:]):
        emit("1d", "sidereal_offset", (so >= lo) & (so < hi if hi < 0.5 else so <= hi), lo, hi)
    for var in ("image_types", "n_images", "has_type_III"):
        for value in sorted(ev[var].unique()):
            emit("category", var, (ev[var] == value).to_numpy(), np.nan, np.nan,
                 label=str(value) if isinstance(value, str) else str(int(value)))
    e1 = quantile_edges(cal.rho_min.to_numpy(), 4)
    b1 = np.digitize(ev.rho_min.to_numpy(), e1[1:-1])
    for var2, count in (("mtot_det", 6), ("delay_days", 6)):
        e2 = quantile_edges(cal[var2].to_numpy(), count)
        b2 = np.digitize(ev[var2].to_numpy(), e2[1:-1])
        for c1 in range(len(e1) - 1):
            for c2 in range(len(e2) - 1):
                emit("2d", f"rho_min x {var2}", (b1 == c1) & (b2 == c2), e1[c1], e1[c1 + 1], e2[c2], e2[c2 + 1])
    # delays above one sidereal day: distance from a whole number of sidereal days, at a given S/N
    long_delay = np.isfinite(so)
    for var, e_rho, e_sid in (("rho_min x sidereal_offset", e1, SIDEREAL_CLASSES),
                              ("rho_half x sidereal_offset", quantile_edges(cal.rho_min.to_numpy(), 2), SIDEREAL_EDGES)):
        br = np.digitize(ev.rho_min.to_numpy(), e_rho[1:-1])
        for c1 in range(len(e_rho) - 1):
            for lo, hi in zip(e_sid[:-1], e_sid[1:]):
                m = long_delay & (br == c1) & (so >= lo) & (so < hi if hi < 0.5 else so <= hi)
                emit("2d", var, m, e_rho[c1], e_rho[c1 + 1], lo, hi)
    g = np.array(M_GRID)
    bm1, bm2 = np.digitize(ev.mass_1.to_numpy(), g[1:-1]), np.digitize(ev.mass_2.to_numpy(), g[1:-1])
    for c1 in range(len(g) - 1):
        for c2 in range(c1 + 1):
            m = (bm1 == c1) & (bm2 == c2)
            if m.any():
                emit("2d", "mass_1 x mass_2", m, g[c1], g[c1 + 1], g[c2], g[c2 + 1])
    out = pd.DataFrame(rows)
    for (kind, var, name, f), grp in out.groupby(["kind", "variable", "statistic", "target_fpp"]):
        if "sidereal_offset" not in var:
            assert grp.n.sum() == len(ev), (kind, var, grp.n.sum(), len(ev))
    path = res / f"{a.tag}_selection.csv"
    out.to_csv(path, index=False, float_format="%.6g")
    names = list(stats)
    for (var, lo, hi, label, n), grp in out[(out.kind != "2d") & (out.target_fpp == 0.001)].groupby(
            ["variable", "x_lo", "x_hi", "label", "n"], sort=False, dropna=False):
        e = grp.set_index("statistic").efficiency
        print(f"{var:16s} {label or f'{lo:9.4g} {hi:9.4g}':>20s} n={n:5d}  " + "  ".join(f"{k} {100 * e[k]:5.1f}" for k in names))
    print("wrote", path)


if __name__ == "__main__":
    main()
