#!/usr/bin/env python3
"""Efficiency intervals that include the uncertainty of the thresholds, for models scored on pair
manifests (PROTOCOL_V3.md, Addendum 12).

The frozen analysis (analyze_0228_core.py) sets each threshold once on the calibration background and
bootstraps the evaluation partition only, so its intervals are conditional on the threshold. Here the
source blocks of the calibration partition are resampled as well, independently of the evaluation
blocks: in every replicate the threshold of each model is the quantile of its resampled calibration
background, and the efficiency is that of the resampled evaluation lensed pairs at that threshold.
All models share the same replicates, so paired differences can be formed.

With no resampling the thresholds and efficiencies are those of the frozen analysis (same quantile
rule: the k-th largest calibration background score, k = P_f times the number of pairs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_FPPS = (1e-2, 1e-3, 1e-4)
ROC_GRID = [float(f) for f in np.logspace(-4, -1, 31)]   # ROC points written with intervals


def interval(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


class Model:
    def __init__(self, path: Path, nb: int):
        d = pd.read_csv(path, usecols=["pair_id", "label", "source_block_id", "calibration_or_evaluation", "logit"])
        cal, ev = d[d.calibration_or_evaluation == "calibration"], d[d.calibration_or_evaluation == "evaluation"]
        bg = cal[cal.label == 0].sort_values("logit", ascending=False, kind="stable")
        self.cal_score, self.cal_block = bg.logit.to_numpy(), bg.source_block_id.to_numpy(int)
        self.cal_n = np.bincount(self.cal_block, minlength=nb).astype(float)
        pos = ev[ev.label == 1].sort_values("logit", ascending=False, kind="stable")
        self.pos_desc = pos.logit.to_numpy()
        self.pos_ids = pos.pair_id.to_numpy()
        cum = np.zeros((len(pos) + 1, nb))
        cum[np.arange(1, len(pos) + 1), pos.source_block_id.to_numpy(int)] = 1.0
        self.cum = np.cumsum(cum, axis=0)  # row k: number of the k highest-scoring lensed pairs per block
        self.pos_n = self.cum[-1]
        self.n_bg_eval = int((ev.label == 0).sum())

    def thresholds(self, mult, f):  # mult (R, nb) block multiplicities of the calibration partition
        out = np.empty(len(mult))
        for r, m in enumerate(mult):
            c = np.cumsum(m[self.cal_block])
            out[r] = self.cal_score[min(int(np.searchsorted(c, f * float(m @ self.cal_n), "left")), len(c) - 1)]
        return out

    def detected(self, thr):  # (R,) thresholds -> (R, nb) detected lensed pairs per block
        return self.cum[np.searchsorted(-self.pos_desc, -thr, "right")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--models", required=True, help="comma-separated tags, e.g. pi,early,cqt")
    ap.add_argument("--pairs", default="", help="comma-separated A:B for the differences A - B")
    ap.add_argument("--family", default="sis")
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--replicates", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nb = a.blocks
    tags = [t for t in a.models.split(",") if t]
    M = {t: Model(Path(a.pred_dir) / f"{t}_predictions_0228_{a.family}.csv.gz", nb) for t in tags}
    first = M[tags[0]]
    for t in tags[1:]:
        assert (M[t].pos_n == first.pos_n).all() and (M[t].cal_n == first.cal_n).all(), "models were not scored on the same pairs"
    rng = np.random.RandomState(a.seed)
    ev_mult = np.stack([np.bincount(d, minlength=nb) for d in rng.randint(0, nb, size=(a.replicates, nb))]).astype(float)
    cal_mult = np.stack([np.bincount(d, minlength=nb) for d in rng.randint(0, nb, size=(a.replicates, nb))]).astype(float)
    ones = np.ones((1, nb))
    res = {"replicates": a.replicates, "seed": a.seed, "models": {}, "pairs": {}}
    eff = {}
    for t, m in M.items():
        res["models"][t] = {"calibration_background_pairs": int(m.cal_n.sum()), "evaluation_lensed_pairs": int(m.pos_n.sum())}
        for f in TARGET_FPPS:
            thr0 = m.thresholds(ones, f)
            point = float(m.detected(thr0).sum() / m.pos_n.sum())
            frozen = (ev_mult * m.detected(thr0)).sum(1) / (ev_mult @ m.pos_n)
            thr = m.thresholds(cal_mult, f)
            total = (ev_mult * m.detected(thr)).sum(1) / (ev_mult @ m.pos_n)
            eff[(t, f)] = (point, frozen, total)
            res["models"][t][f"{f:g}"] = {"threshold_logit": float(thr0[0]), "calibration_pairs_above": int((m.cal_score >= thr0[0]).sum()),
                                          "efficiency": point, "efficiency_ci": interval(frozen),
                                          "efficiency_ci_with_threshold": interval(total), "threshold_ci": interval(thr)}
    for p in [q for q in a.pairs.split(",") if q]:
        x, y = p.split(":")
        res["pairs"][f"{x}-{y}"] = {f"{f:g}": {"difference": eff[(x, f)][0] - eff[(y, f)][0],
                                               "ci": interval(eff[(x, f)][1] - eff[(y, f)][1]),
                                               "ci_with_threshold": interval(eff[(x, f)][2] - eff[(y, f)][2])} for f in TARGET_FPPS}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n_roc = min(a.replicates, 2000)
    roc = []
    for t, m in M.items():
        for f in ROC_GRID:
            thr0 = m.thresholds(ones, f)
            thr = m.thresholds(cal_mult[:n_roc], f)
            total = (ev_mult[:n_roc] * m.detected(thr)).sum(1) / (ev_mult[:n_roc] @ m.pos_n)
            lo, hi = interval(total)
            roc.append({"model": t, "target_fpp": f, "threshold_logit": float(thr0[0]),
                        "calibration_pairs_above": int((m.cal_score >= thr0[0]).sum()),
                        "efficiency": float(m.detected(thr0).sum() / m.pos_n.sum()), "efficiency_lo": lo, "efficiency_hi": hi})
    pd.DataFrame(roc).to_csv(str(a.out).replace(".json", "_roc.csv"), index=False)
    res["roc_intervals"] = {"file": Path(str(a.out).replace(".json", "_roc.csv")).name, "replicates": n_roc}
    Path(a.out).write_text(json.dumps(res, indent=1))
    pc = lambda v: f"{100 * v:.1f}"
    for t in tags:
        print(t, " | ".join(f"{f:g}: {pc(res['models'][t][f'{f:g}']['efficiency'])} [{pc(res['models'][t][f'{f:g}']['efficiency_ci'][0])}, "
                            f"{pc(res['models'][t][f'{f:g}']['efficiency_ci'][1])}] -> [{pc(res['models'][t][f'{f:g}']['efficiency_ci_with_threshold'][0])}, "
                            f"{pc(res['models'][t][f'{f:g}']['efficiency_ci_with_threshold'][1])}]" for f in TARGET_FPPS))
    for k, v in res["pairs"].items():
        print(k, " | ".join(f"{f}: {100 * o['difference']:+.1f} [{100 * o['ci'][0]:+.1f}, {100 * o['ci'][1]:+.1f}] -> "
                            f"[{100 * o['ci_with_threshold'][0]:+.1f}, {100 * o['ci_with_threshold'][1]:+.1f}]" for f, o in v.items()))


if __name__ == "__main__":
    main()
