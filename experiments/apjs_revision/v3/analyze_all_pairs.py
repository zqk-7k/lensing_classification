#!/usr/bin/env python3
"""Operating points of a PI-type model against the background of all unlensed pairs
(PROTOCOL_V3.md, Addendum 6). Input: the output of score_all_pairs.py.

Thresholds are quantiles of the calibration unlensed-pair logits ("higher" rule, detection is
logit >= threshold, as in the frozen analysis). Reported on the evaluation partition: efficiency of the
lensed pairs with a bootstrap over their ten source blocks; achieved false-positive probability over
all unlensed pairs with a bootstrap over ten blocks of unlensed events (a resampled block brings all
pairs among and between the resampled blocks); the false-positive probability of unrelated
lensed-lensed and lensed-unlensed pairs at the same thresholds.

With --time-delay the statistic is logit + ln[p_L(dt) / p_U(dt)] with the definitions of
combine_td.py --span-from 0228 (p_L tabulated on a grid in ln dt and interpolated).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

TARGET_FPPS = (1e-2, 1e-3, 1e-4, 1e-5)
TARGET_EFFS = (0.5, 0.8, 0.9, 0.95, 0.99)


def interval(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="<tag>_allpairs_0228_<fam>.npz")
    ap.add_argument("--root", required=True)
    ap.add_argument("--family", default="SIS")
    ap.add_argument("--registered-manifests", required=True, help="source blocks of the positives")
    ap.add_argument("--uu-manifests", required=True, help="unlensed_blocks.npz of build_uu_manifests.py")
    ap.add_argument("--output", required=True, help="output prefix")
    ap.add_argument("--time-delay", action="store_true")
    ap.add_argument("--bootstrap-replicates", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    z = np.load(a.scores)
    root, fam = Path(a.root), a.family
    rng = np.random.RandomState(a.seed)

    td = None
    if a.time_delay:
        p22 = pd.read_csv(root / f"{fam}_data_0222/pair_meta.csv")
        p28 = pd.read_csv(root / f"{fam}_data_0228/pair_meta.csv"); u28 = pd.read_csv(root / "Unlensed_data_0228/event_meta.csv")
        t_all = np.r_[p28.geocent_time, p28.geocent_time + p28.delay_s, u28.geocent_time]
        T = float(t_all.max() - t_all.min())
        kde = gaussian_kde(np.log(np.abs(p22.delay_s.to_numpy())))
        grid = np.linspace(0.0, np.log(T), 40001)
        log_kde = np.log(kde(grid))
        t_img = np.c_[p28.geocent_time.to_numpy(), (p28.geocent_time + p28.delay_s).to_numpy()]
        t_unl = u28.geocent_time.to_numpy()

        def td(dt):
            dt = np.clip(np.abs(dt), 1.0, T * (1 - 1e-9))
            ln = np.log(dt)
            return (np.interp(ln, grid, log_kde) - ln - np.log(2.0 * (T - dt) / T ** 2)).astype(np.float32)

    def scores(part):
        lens, unl = z[f"{part}_lensed_ids"], z[f"{part}_unlensed_ids"]
        n, m = len(lens), len(unl)
        pos, uu, ll, lu = (z[f"{part}_{k}"].astype(np.float32) for k in ("pos", "uu", "ll", "lu"))
        if td is not None:
            pos = pos + td(t_img[lens, 1] - t_img[lens, 0])
            i, j = np.triu_indices(m, 1)
            uu = uu + td(t_unl[unl[i]] - t_unl[unl[j]])
            t_l = np.r_[t_img[lens, 0], t_img[lens, 1]]
            i, j = np.triu_indices(2 * n, 1)
            ll = ll + td(t_l[i] - t_l[j])
            lu = lu + td(t_l[:, None] - t_unl[unl][None, :])
        return dict(lens=lens, unl=unl, pos=pos, uu=uu, ll=ll[np.isfinite(ll)], lu=lu.ravel())

    cal, ev = scores("calibration"), scores("evaluation")
    thresholds = {f: float(np.quantile(cal["uu"], 1 - f, method="higher")) for f in TARGET_FPPS}

    # blocks: positives from the registered manifest, unlensed events from the unlensed-pair manifest
    man = pd.read_csv(Path(a.registered_manifests) / f"0228_{fam.lower()}_evaluation_pairs.csv.gz")
    man = man[man.label == 1]
    pos_block = dict(zip(man.left_source_id.astype(int), man.source_block_id.astype(int)))
    pb = np.array([pos_block[int(s)] for s in ev["lens"]])
    ub_file = np.load(Path(a.uu_manifests) / "unlensed_blocks.npz")
    unl_block = dict(zip(ub_file["unlensed_evaluation_event_ids"].tolist(), ub_file["unlensed_evaluation_block_ids"].tolist()))
    ub = np.array([unl_block[int(e)] for e in ev["unl"]])
    nb = int(max(pb.max(), ub.max())) + 1
    i, j = np.triu_indices(len(ev["unl"]), 1)
    cell = np.minimum(ub[i], ub[j]) * nb + np.maximum(ub[i], ub[j])
    n_cell = np.bincount(cell, minlength=nb * nb).reshape(nb, nb).astype(float)
    del i, j

    def u_boot(exceed_cell, weights):  # (B, nb) block multiplicities -> FPP per replicate
        num = np.einsum("rb,bc,rc->r", weights, np.triu(exceed_cell, 1), weights) + (weights ** 2) @ np.diag(exceed_cell)
        den = np.einsum("rb,bc,rc->r", weights, np.triu(n_cell, 1), weights) + (weights ** 2) @ np.diag(n_cell)
        return num / den

    draws = rng.randint(0, nb, size=(a.bootstrap_replicates, nb))
    weights = np.stack([np.bincount(d, minlength=nb) for d in draws]).astype(float)
    pos_n = np.bincount(pb, minlength=nb).astype(float)
    ops = {}
    for f, thr in thresholds.items():
        det = ev["pos"] >= thr
        det_b = np.bincount(pb, weights=det, minlength=nb)
        eff_boot = (weights @ det_b) / (weights @ pos_n)
        exc = ev["uu"] >= thr
        exc_cell = np.bincount(cell, weights=exc, minlength=nb * nb).reshape(nb, nb)
        ops[f"{f:g}"] = {
            "threshold_logit": thr, "calibration_pairs_above": int((cal["uu"] >= thr).sum()),
            "efficiency": float(det.mean()), "efficiency_ci": interval(eff_boot),
            "achieved_fpp": float(exc.mean()), "evaluation_pairs_above": int(exc.sum()),
            "fpp_ci": interval(u_boot(exc_cell, weights)),
            "fpp_lensed_lensed": float((ev["ll"] >= thr).mean()), "fpp_lensed_unlensed": float((ev["lu"] >= thr).mean())}
    # thresholds that keep a fixed fraction of the calibration lensed pairs
    keep = {}
    for e in TARGET_EFFS:
        thr = float(np.quantile(cal["pos"], 1 - e, method="lower"))
        keep[f"{e:g}"] = {"threshold_logit": thr, "efficiency": float((ev["pos"] >= thr).mean()),
                          "fpp": float((ev["uu"] >= thr).mean()),
                          "fpp_lensed_lensed": float((ev["ll"] >= thr).mean()), "fpp_lensed_unlensed": float((ev["lu"] >= thr).mean())}
    # ROC on the evaluation partition (thresholds from the calibration background quantiles)
    bg_sorted = np.sort(ev["uu"]); pos_sorted = np.sort(ev["pos"])
    roc = []
    for f in np.logspace(-6, 0, 61):
        k = int(np.ceil((len(cal["uu"]) - 1) * (1 - f)))
        thr = float(np.partition(cal["uu"], k)[k]) if f < 1 else -np.inf
        roc.append({"target_fpp": f, "threshold_logit": thr,
                    "achieved_fpp": float(1 - np.searchsorted(bg_sorted, thr, "left") / len(bg_sorted)),
                    "efficiency": float(1 - np.searchsorted(pos_sorted, thr, "left") / len(pos_sorted))})
    below = np.searchsorted(bg_sorted, ev["pos"], "left"); ties = np.searchsorted(bg_sorted, ev["pos"], "right") - below
    auc = float((below + 0.5 * ties).mean() / len(bg_sorted))
    out = {"scores": a.scores, "statistic": "logit + time-delay log ratio (T from the searched catalog)" if a.time_delay else "logit",
           "counts": {"calibration_unlensed_pairs": int(len(cal["uu"])), "evaluation_unlensed_pairs": int(len(ev["uu"])),
                      "evaluation_lensed_pairs": int(len(ev["pos"])), "evaluation_lensed_lensed_pairs": int(len(ev["ll"])),
                      "evaluation_lensed_unlensed_pairs": int(len(ev["lu"]))},
           "auc_vs_unlensed_pairs": auc, "operating_points": ops, "fixed_efficiency": keep,
           "bootstrap_replicates": a.bootstrap_replicates, "seed": a.seed}
    prefix = Path(a.output); prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(roc).to_csv(f"{prefix}_roc.csv", index=False)
    print(json.dumps({k: out[k] for k in ("statistic", "counts", "auc_vs_unlensed_pairs")}, indent=1))
    for f, o in ops.items():
        print(f"P_f {f}: eff {100 * o['efficiency']:.1f} [{100 * o['efficiency_ci'][0]:.1f}, {100 * o['efficiency_ci'][1]:.1f}]  "
              f"achieved {o['achieved_fpp']:.3g} [{o['fpp_ci'][0]:.3g}, {o['fpp_ci'][1]:.3g}]  "
              f"LL {o['fpp_lensed_lensed']:.3g}  LU {o['fpp_lensed_unlensed']:.3g}  (cal pairs above: {o['calibration_pairs_above']})")
    for e, o in keep.items():
        print(f"keep {e}: eff {100 * o['efficiency']:.1f}  FPP(UU) {o['fpp']:.3g}")


if __name__ == "__main__":
    main()
