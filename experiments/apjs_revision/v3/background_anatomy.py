#!/usr/bin/env python3
"""Which pairs of unlensed events pass the thresholds of a PI-type model (PROTOCOL_V3.md, Addendum 13).

Descriptive, not part of the registered comparisons. Input: the all-pairs scores of score_all_pairs.py
and the analysis of analyze_all_pairs.py (for the thresholds). For the unlensed pairs of the
final-evaluation partition this writes the number of pairs and the number at or above each threshold

  mass_similarity   in bins of |ln(Mc_i / Mc_j)|, the difference of the detector-frame chirp masses
  mass_grid         on a grid of the detector-frame total masses of the two events (lighter, heavier)
  snr_grid          on a grid of the network S/N of the two events (fainter, louder)

to <output>_background_anatomy.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DLNMC_EDGES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, np.inf]
MTOT_EDGES = [0.0, 40.0, 60.0, 80.0, 110.0, 150.0, 190.0, 250.0, np.inf]
SNR_QUANTILES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--analysis", required=True, help="<tag>.json of analyze_all_pairs.py (statistic: logit)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True, help="output prefix")
    a = ap.parse_args()
    z = np.load(a.scores)
    ops = json.loads(Path(a.analysis).read_text())
    assert ops["statistic"] == "logit"
    thr = {f: np.float32(o["threshold_logit"]) for f, o in ops["operating_points"].items()}
    um = pd.read_csv(Path(a.root) / "Unlensed_data_0228/event_meta.csv")
    assert (um.catalog_index.to_numpy() == np.arange(len(um))).all()
    ids = z["evaluation_unlensed_ids"]
    uu = z["evaluation_uu"].astype(np.float32)
    i, j = np.triu_indices(len(ids), 1)
    m1, m2 = um.mass_1.to_numpy()[ids], um.mass_2.to_numpy()[ids]
    lnmc = 0.6 * np.log(m1 * m2) - 0.2 * np.log(m1 + m2)
    mtot = m1 + m2
    snr = um.snr_net.to_numpy()[ids]
    above = {f: uu >= t for f, t in thr.items()}
    for f, o in ops["operating_points"].items():   # same pairs, same thresholds as the analysis
        assert int(above[f].sum()) == o["evaluation_pairs_above"], (f, int(above[f].sum()), o["evaluation_pairs_above"])
    rows = []

    def table(kind, key, n_cells, label):
        n = np.bincount(key, minlength=n_cells)
        k = {f: np.bincount(key[above[f]], minlength=n_cells) for f in thr}
        for c in range(n_cells):
            if n[c]:
                rows.append({"table": kind, **label(c), "pairs": int(n[c]), **{f"above_{f}": int(k[f][c]) for f in thr}})

    e = np.array(DLNMC_EDGES)
    key = np.digitize(np.abs(lnmc[i] - lnmc[j]), e[1:-1])
    table("mass_similarity", key, len(e) - 1, lambda c: {"x_lo": e[c], "x_hi": e[c + 1], "y_lo": np.nan, "y_hi": np.nan})
    e2 = np.array(MTOT_EDGES); nb = len(e2) - 1
    b = np.digitize(mtot, e2[1:-1])
    lo, hi = np.minimum(b[i], b[j]), np.maximum(b[i], b[j])
    table("mass_grid", lo * nb + hi, nb * nb, lambda c: {"x_lo": e2[c // nb], "x_hi": e2[c // nb + 1], "y_lo": e2[c % nb], "y_hi": e2[c % nb + 1]})
    e3 = np.quantile(snr, SNR_QUANTILES); e3[0], e3[-1] = 0.0, np.inf; ns = len(e3) - 1
    s = np.digitize(snr, e3[1:-1])
    lo, hi = np.minimum(s[i], s[j]), np.maximum(s[i], s[j])
    table("snr_grid", lo * ns + hi, ns * ns, lambda c: {"x_lo": e3[c // ns], "x_hi": e3[c // ns + 1], "y_lo": e3[c % ns], "y_hi": e3[c % ns + 1]})
    d = pd.DataFrame(rows)
    for kind, g in d.groupby("table"):
        assert g.pairs.sum() == len(uu), kind
    out = Path(f"{a.output}_background_anatomy.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False, float_format="%.6g")
    g = d[d.table == "mass_similarity"]
    print(g.assign(**{f"fpp_{f}": g[f"above_{f}"] / g.pairs for f in thr})[["x_lo", "x_hi", "pairs"] + [f"fpp_{f}" for f in thr]].to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
