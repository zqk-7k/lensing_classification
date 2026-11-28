#!/usr/bin/env python3
"""Recomputes thresholds, efficiencies and achieved false-positive probabilities from the stored all-pairs scores.

A check of analyze_all_pairs.py that shares no code with it: the calibration scores are sorted, the threshold for a
target P_f is taken as the k-th largest score with k = floor(P_f * N), and the pairs at or above it are counted.
analyze_all_pairs.py uses the "higher" quantile at 1 - P_f, which is the (k+1)-th largest score, so the two thresholds
are neighbouring calibration scores and the efficiencies may differ by the lensed pairs that lie between them.

    recompute_operating_points.py WORK_DIR [WORK_DIR ...] --tags pi,pi_s43,pi_s44,pi_s45 --output FILE.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", nargs="+", type=Path)
    ap.add_argument("--tags", default="pi,pi_s43,pi_s44,pi_s45")
    ap.add_argument("--family", default="sis")
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    out, worst = {}, 0.0
    for work in a.work:
        for tag in a.tags.split(","):
            scores = work / "allpairs" / f"{tag}_allpairs_0228_{a.family}.npz"
            if not scores.exists():
                continue
            z = np.load(scores)
            reference = json.loads((work / "allpairs" / f"{tag}.json").read_text())["operating_points"]
            reference = {float(k): v for k, v in reference.items()}
            ids = {k: z[k] for k in ("calibration_lensed_ids", "calibration_unlensed_ids", "evaluation_lensed_ids", "evaluation_unlensed_ids")}
            assert not set(ids["calibration_lensed_ids"].tolist()) & set(ids["evaluation_lensed_ids"].tolist())
            assert not set(ids["calibration_unlensed_ids"].tolist()) & set(ids["evaluation_unlensed_ids"].tolist())
            cal = np.sort(z["calibration_uu"].astype(np.float64))[::-1]
            ev, pos = z["evaluation_uu"].astype(np.float64), z["evaluation_pos"].astype(np.float64)
            n_cal, n_ev = len(ids["calibration_unlensed_ids"]), len(ids["evaluation_unlensed_ids"])
            assert len(cal) == n_cal * (n_cal - 1) // 2 and len(ev) == n_ev * (n_ev - 1) // 2 and len(pos) == len(ids["evaluation_lensed_ids"])
            rows = {}
            for f in TARGETS:
                k = int(np.floor(f * len(cal)))
                threshold = float(cal[k - 1])
                ref = reference[min(reference, key=lambda x: abs(np.log10(x) - np.log10(f)))]
                row = {"threshold": threshold, "calibration_pairs_at_or_above": int((cal >= threshold).sum()),
                       "efficiency": float((pos >= threshold).mean()), "achieved_fpp": float((ev >= threshold).mean()),
                       "analysis_threshold": ref["threshold_logit"], "analysis_efficiency": ref["efficiency"], "analysis_achieved_fpp": ref["achieved_fpp"],
                       "lensed_pairs_between_the_thresholds": int(((pos >= ref["threshold_logit"]) & (pos < threshold)).sum())}
                row["efficiency_difference_points"] = 100 * (row["analysis_efficiency"] - row["efficiency"])
                # the only admissible difference: lensed pairs between two neighbouring calibration scores
                assert abs(row["efficiency_difference_points"] - 100 * row["lensed_pairs_between_the_thresholds"] / len(pos)) < 1e-9
                assert ref["threshold_logit"] <= threshold and int((cal >= ref["threshold_logit"]).sum()) - row["calibration_pairs_at_or_above"] <= 1 + int((cal == ref["threshold_logit"]).sum())
                worst = max(worst, abs(row["efficiency_difference_points"]))
                rows[f"{f:g}"] = row
            out[f"{work.name}/{tag}"] = {"calibration_pairs": int(len(cal)), "evaluation_pairs": int(len(ev)), "evaluation_lensed_pairs": int(len(pos)), "operating_points": rows}
            print(f"{work.name}/{tag}: " + "  ".join(f"{f}: {100 * r['efficiency']:.2f} ({100 * r['analysis_efficiency']:.2f})" for f, r in rows.items()))
    out["largest_efficiency_difference_points"] = worst
    a.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"largest difference of an efficiency: {worst:.3f} percentage points -> {a.output}")


if __name__ == "__main__":
    main()
