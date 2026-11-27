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

With --detection-reweight every event is weighted by p_det(injected S/N) / p_det(ler S/N), where
p_det(rho) = P[noncentral chi-square(2 per detector, rho^2) > 8^2] is the detection probability of the
catalogs (ler/gwsnr) and both S/N are network optimal S/N from 20 Hz: ler's (IMRPhenomD, no spins), on
which the catalogs were selected, and that of the injected waveform (IMRPhenomXPHM with the redrawn
spins). A pair carries the product of its two events' weights. The weighted catalog is the one a
selection on the injected waveform would have produced; thresholds, efficiencies and false-positive
probabilities are recomputed with these weights.

With --detection-reweight --reweight-snr low the numerator uses the S/N of the injected waveform from the
low-frequency limit of the data instead of from 20 Hz (PROTOCOL_V3.md, Addendum 17): the weighted catalog
is an estimate of the one a selection on the whole band would have produced. The estimate cannot contain
events that the selection from 20 Hz never admits; the effective numbers of events are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, ncx2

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
    ap.add_argument("--detection-reweight", action="store_true")
    ap.add_argument("--reweight-snr", choices=("20", "low"), default="20",
                    help="numerator of the weights: injected S/N from 20 Hz (default) or from the low-frequency limit of the data")
    ap.add_argument("--snr-threshold", type=float, default=8.0)
    ap.add_argument("--bootstrap-replicates", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    z = np.load(a.scores)
    root, fam = Path(a.root), a.family
    rng = np.random.RandomState(a.seed)

    w_img = w_unl_all = None
    if a.detection_reweight:
        pm = pd.read_csv(root / f"{fam}_data_0228/pair_meta.csv"); um = pd.read_csv(root / "Unlensed_data_0228/event_meta.csv")
        assert (pm.catalog_index.to_numpy() == np.arange(len(pm))).all() and (um.catalog_index.to_numpy() == np.arange(len(um))).all()
        n_det = sum(c.startswith("snr_") and c[4:] not in ("net", "net20", "best_det", "win_A", "win_B", "net_ler") for c in um.columns)
        pdet = lambda rho: ncx2.sf(a.snr_threshold ** 2, 2 * n_det, np.asarray(rho, float) ** 2)
        num = "snr_net20" if a.reweight_snr == "20" else "snr_net"
        w_img = np.c_[pdet(pm[f"{num}_1"]) / pdet(pm.snr_net_ler_1), pdet(pm[f"{num}_2"]) / pdet(pm.snr_net_ler_2)]
        w_unl_all = pdet(um[num]) / pdet(um.snr_net_ler)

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
        out = dict(lens=lens, unl=unl, pos=pos, uu=uu, ll=ll[np.isfinite(ll)], lu=lu.ravel())
        if w_img is not None:
            i, j = np.triu_indices(m, 1)
            out["w_pos"] = w_img[lens, 0] * w_img[lens, 1]
            out["w_unl"] = w_unl_all[unl]
            out["w_uu"] = (out["w_unl"][i] * out["w_unl"][j]).astype(np.float64)
        return out

    def wquantile_high(x, w, tail):  # smallest threshold with weighted fraction of x >= threshold at least `tail`
        order = np.argsort(-x, kind="stable")
        c = np.cumsum(w[order]) / w.sum()
        return float(x[order[min(np.searchsorted(c, tail, "left"), len(x) - 1)]])

    def wmean(flag, w):
        return float(flag.mean()) if w is None else float((flag * w).sum() / w.sum())

    cal, ev = scores("calibration"), scores("evaluation")
    RW = a.detection_reweight
    if RW:
        thresholds = {f: wquantile_high(cal["uu"], cal["w_uu"], f) for f in TARGET_FPPS}
    else:
        thresholds = {f: float(np.quantile(cal["uu"], 1 - f, method="higher")) for f in TARGET_FPPS}
    wp, wu = (ev["w_pos"], ev["w_uu"]) if RW else (None, None)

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
    n_cell = np.bincount(cell, weights=wu, minlength=nb * nb).reshape(nb, nb).astype(float)
    del i, j

    def u_boot(exceed_cell, weights):  # (B, nb) block multiplicities -> FPP per replicate
        num = np.einsum("rb,bc,rc->r", weights, np.triu(exceed_cell, 1), weights) + (weights ** 2) @ np.diag(exceed_cell)
        den = np.einsum("rb,bc,rc->r", weights, np.triu(n_cell, 1), weights) + (weights ** 2) @ np.diag(n_cell)
        return num / den

    draws = rng.randint(0, nb, size=(a.bootstrap_replicates, nb))
    weights = np.stack([np.bincount(d, minlength=nb) for d in draws]).astype(float)
    pos_n = np.bincount(pb, weights=wp, minlength=nb).astype(float)

    # Addendum 12: intervals that include the uncertainty of the thresholds. The blocks of the calibration
    # unlensed events are resampled independently of the evaluation blocks; in every replicate the thresholds
    # are the weighted quantiles of the resampled calibration pairs (a pair of blocks b, c carries the product
    # of their multiplicities, as in u_boot) and the efficiency is that of the resampled evaluation lensed
    # pairs at those thresholds.
    cal_block = dict(zip(ub_file["unlensed_calibration_event_ids"].tolist(), ub_file["unlensed_calibration_block_ids"].tolist()))
    cb = np.array([cal_block[int(e)] for e in cal["unl"]])
    assert cb.max() < nb
    i, j = np.triu_indices(len(cal["unl"]), 1)
    cal_cell = (np.minimum(cb[i], cb[j]) * nb + np.maximum(cb[i], cb[j])).astype(np.int16)
    del i, j
    w_cal = cal["w_uu"] if RW else None
    n_cal_cell = np.bincount(cal_cell, weights=w_cal, minlength=nb * nb).astype(float)
    ROC_GRID = [float(f) for f in np.logspace(-5, -1, 41)]          # ROC points that get an interval
    n_tail = min(len(cal["uu"]), max(10000, int(6 * max(TARGET_FPPS) * len(cal["uu"]))))
    tail = np.argpartition(-cal["uu"], n_tail - 1)[:n_tail]
    tail = tail[np.argsort(-cal["uu"][tail], kind="stable")]
    tail_score, tail_cell = cal["uu"][tail], cal_cell[tail]
    tail_w = np.ones(n_tail) if w_cal is None else w_cal[tail]
    del tail, cal_cell
    cal_draws = np.random.RandomState(a.seed + 1).randint(0, nb, size=(a.bootstrap_replicates, nb))
    thr_boot = {f: np.empty(a.bootstrap_replicates) for f in TARGET_FPPS}
    tri = np.triu(np.ones((nb, nb)))
    tail_cell = tail_cell.astype(np.intp)
    c = np.empty(n_tail)
    for r in range(a.bootstrap_replicates):
        m = np.bincount(cal_draws[r], minlength=nb).astype(float)
        pair_w = (np.outer(m, m) * tri).ravel()        # cell (b, c) with b <= c: m_b m_c
        np.take(pair_w, tail_cell, out=c)
        np.multiply(c, tail_w, out=c)
        np.cumsum(c, out=c)
        total = float(n_cal_cell @ pair_w)
        for f in TARGET_FPPS:
            k = int(np.searchsorted(c, f * total, "left"))
            assert k < n_tail, "calibration tail too short for the resampled threshold"
            thr_boot[f][r] = tail_score[k]
    order = np.argsort(-ev["pos"], kind="stable")
    pos_desc, pos_block_desc = ev["pos"][order], pb[order]
    pos_w_desc = np.ones(len(order)) if wp is None else wp[order]
    block_cum = np.zeros((len(order) + 1, nb))
    block_cum[np.arange(1, len(order) + 1), pos_block_desc] = pos_w_desc
    block_cum = np.cumsum(block_cum, axis=0)            # row k: weight of the k highest-scoring pairs, per block

    def total_interval(f, thr=None, w_ev=None):  # efficiency with resampled thresholds and resampled evaluation blocks
        thr = thr_boot[f] if thr is None else thr
        w_ev = weights if w_ev is None else w_ev
        k = np.searchsorted(-pos_desc, -thr, "right")      # pairs with score >= threshold
        return interval((w_ev * block_cum[k]).sum(1) / (w_ev @ pos_n))

    # the same for a grid of false-positive probabilities (ROC with intervals), with fewer replicates and a
    # longer calibration tail
    n_roc = min(a.bootstrap_replicates, 2000)
    n_tail2 = min(len(cal["uu"]), int(4 * max(ROC_GRID) * len(cal["uu"])))
    i, j = np.triu_indices(len(cal["unl"]), 1)
    tail2 = np.argpartition(-cal["uu"], n_tail2 - 1)[:n_tail2]
    tail2 = tail2[np.argsort(-cal["uu"][tail2], kind="stable")]
    t2_score = cal["uu"][tail2]
    t2_cell = (np.minimum(cb[i[tail2]], cb[j[tail2]]) * nb + np.maximum(cb[i[tail2]], cb[j[tail2]])).astype(np.intp)
    t2_w = np.ones(n_tail2) if w_cal is None else w_cal[tail2]
    del i, j, tail2
    roc_thr = np.empty((len(ROC_GRID), n_roc))
    c2 = np.empty(n_tail2)
    for r in range(n_roc):
        m = np.bincount(cal_draws[r], minlength=nb).astype(float)
        pair_w = (np.outer(m, m) * tri).ravel()
        np.take(pair_w, t2_cell, out=c2); np.multiply(c2, t2_w, out=c2); np.cumsum(c2, out=c2)
        k = np.searchsorted(c2, np.asarray(ROC_GRID) * float(n_cal_cell @ pair_w), "left")
        assert k.max() < n_tail2, "calibration tail too short for the ROC grid"
        roc_thr[:, r] = t2_score[k]
    c2_unit = np.cumsum(t2_w)
    roc_band = []
    for g, f in enumerate(ROC_GRID):
        thr0 = float(t2_score[min(int(np.searchsorted(c2_unit, f * float(n_cal_cell.sum()), "left")), n_tail2 - 1)])
        lo, hi = total_interval(f, roc_thr[g], weights[:n_roc])
        roc_band.append({"target_fpp": f, "threshold_logit": thr0, "efficiency": wmean(ev["pos"] >= thr0, wp),
                         "efficiency_lo": lo, "efficiency_hi": hi})
    del t2_score, t2_cell, t2_w, c2

    ops = {}
    for f, thr in thresholds.items():
        det = ev["pos"] >= thr
        det_b = np.bincount(pb, weights=det if wp is None else det * wp, minlength=nb)
        eff_boot = (weights @ det_b) / (weights @ pos_n)
        exc = ev["uu"] >= thr
        exc_cell = np.bincount(cell, weights=exc if wu is None else exc * wu, minlength=nb * nb).reshape(nb, nb)
        ops[f"{f:g}"] = {
            "threshold_logit": thr, "calibration_pairs_above": int((cal["uu"] >= thr).sum()),
            "efficiency": wmean(det, wp), "efficiency_ci": interval(eff_boot),
            "efficiency_ci_with_threshold": total_interval(f), "threshold_ci": interval(thr_boot[f]),
            "achieved_fpp": wmean(exc, wu), "evaluation_pairs_above": int(exc.sum()),
            "fpp_ci": interval(u_boot(exc_cell, weights)),
            "fpp_lensed_lensed": float((ev["ll"] >= thr).mean()), "fpp_lensed_unlensed": float((ev["lu"] >= thr).mean())}
    # thresholds that keep a fixed fraction of the calibration lensed pairs
    keep = {}
    for e in TARGET_EFFS:
        thr = wquantile_high(cal["pos"], cal["w_pos"], e) if RW else float(np.quantile(cal["pos"], 1 - e, method="lower"))
        keep[f"{e:g}"] = {"threshold_logit": thr, "efficiency": wmean(ev["pos"] >= thr, wp),
                          "fpp": wmean(ev["uu"] >= thr, wu),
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
           "bootstrap_replicates": a.bootstrap_replicates, "seed": a.seed,
           "roc_intervals": {"file": f"{Path(a.output).name}_roc_intervals.csv", "replicates": n_roc,
                             "note": "efficiency at 41 target false-positive probabilities with 95 % intervals that include the threshold uncertainty"}}
    if RW:
        ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
        ratio_u = (um.snr_net20 / um.snr_net_ler).to_numpy(); ratio_l = np.r_[pm.snr_net20_1 / pm.snr_net_ler_1, pm.snr_net20_2 / pm.snr_net_ler_2]
        out["detection_reweight"] = {
            "detectors": int(n_det), "snr_threshold": a.snr_threshold,
            "numerator_snr": "injected waveform from 20 Hz" if a.reweight_snr == "20" else "injected waveform from the low-frequency limit of the data",
            "note": "fpp_lensed_lensed, fpp_lensed_unlensed and the AUC are not reweighted; no ROC file is written",
            "injected_over_ler_snr_unlensed_5_50_95": [float(v) for v in np.quantile(ratio_u, [0.05, 0.5, 0.95])],
            "injected_over_ler_snr_lensed_images_5_50_95": [float(v) for v in np.quantile(ratio_l, [0.05, 0.5, 0.95])],
            "mean_weight_unlensed_events": float(w_unl_all.mean()), "mean_weight_lensed_pairs": float((w_img[:, 0] * w_img[:, 1]).mean()),
            "evaluation_lensed_pairs": int(len(wp)), "effective_evaluation_lensed_pairs": ess(wp),
            "evaluation_unlensed_events": int(len(ev["w_unl"])), "effective_evaluation_unlensed_events": ess(ev["w_unl"]),
            "weight_quantiles_lensed_pairs_1_50_99": [float(v) for v in np.quantile(wp, [0.01, 0.5, 0.99])],
            "weight_quantiles_unlensed_events_1_50_99": [float(v) for v in np.quantile(ev["w_unl"], [0.01, 0.5, 0.99])]}
    prefix = Path(a.output); prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}.json").write_text(json.dumps(out, indent=1))
    if not RW:  # the ROC below is unweighted; a reweighted run does not write it
        pd.DataFrame(roc).to_csv(f"{prefix}_roc.csv", index=False)
    pd.DataFrame(roc_band).to_csv(f"{prefix}_roc_intervals.csv", index=False)
    print(json.dumps({k: out[k] for k in ("statistic", "counts", "auc_vs_unlensed_pairs", "detection_reweight") if k in out}, indent=1))
    for f, o in ops.items():
        print(f"P_f {f}: eff {100 * o['efficiency']:.1f} [{100 * o['efficiency_ci'][0]:.1f}, {100 * o['efficiency_ci'][1]:.1f}]  "
              f"with threshold uncertainty [{100 * o['efficiency_ci_with_threshold'][0]:.1f}, {100 * o['efficiency_ci_with_threshold'][1]:.1f}]  "
              f"achieved {o['achieved_fpp']:.3g} [{o['fpp_ci'][0]:.3g}, {o['fpp_ci'][1]:.3g}]  "
              f"LL {o['fpp_lensed_lensed']:.3g}  LU {o['fpp_lensed_unlensed']:.3g}  (cal pairs above: {o['calibration_pairs_above']})")
    for e, o in keep.items():
        print(f"keep {e}: eff {100 * o['efficiency']:.1f}  FPP(UU) {o['fpp']:.3g}")


if __name__ == "__main__":
    main()
