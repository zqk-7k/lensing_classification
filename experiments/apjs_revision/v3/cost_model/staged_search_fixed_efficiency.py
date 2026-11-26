#!/usr/bin/env python3
"""Compute of three staged searches at a fixed overall efficiency.

  A  PO2.0 -> joint PE               every event needs a posterior, every pair the overlap statistic
  B  PI-ResNet -> joint PE           no posterior before the joint analysis
  C  PI-ResNet -> PO2.0 -> joint PE  PI-ResNet decides which pairs reach the overlap statistic

The requirement is stated relative to A: the search must keep at least a fraction x of the lensed
pairs that PO2.0 alone recovers at its published operating point (efficiency e_B at false-positive
probability p_B). For C this fixes the PI-ResNet threshold: it is the one that keeps a fraction x of
the lensed pairs, and the fraction p_P(x) of unrelated pairs it passes is read from the measured
operating points against unlensed pairs (analyze_all_pairs.py, "fixed_efficiency"). Passing more pairs
costs more and passing fewer misses the requirement, so there is no other free choice in C. The
overall efficiency of C lies between x * e_B (the two stages miss independent pairs) and
min(x, e_B) (they miss the same pairs); x is chosen so that the lower bound meets the requirement.
For B the PI-ResNet statistic with the time delay must itself reach x * e_B, which fixes its
false-positive probability from its ROC.

Per year of N events (N (N - 1) / 2 pairs), in CPU-seconds:
  A:  N c_pe + n_pair c_B + p_B n_pair C_J
  B:  N c_event + n_pair c_head + p_P' n_pair C_J
  C:  N c_event + n_pair c_head + f_ev N c_pe + p_P n_pair c_B + p_P p_B n_pair C_J
      f_ev = 1 - (1 - p_P)^(N - 1): events that keep at least one partner still need a posterior.
The last term of C takes the false-positive probabilities of the two stages as independent.

Only the standard library is used. Inputs: cost_model_inputs.json and the all-pairs results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
YEAR = 365.25 * 86400.0


def interp_fpp_at_eff(roc_path: Path, eff: float) -> float:
    """False-positive probability at which the ROC reaches `eff` (log-linear interpolation)."""
    rows = [(float(r["achieved_fpp"]), float(r["efficiency"])) for r in csv.DictReader(roc_path.open())]
    rows = sorted(r for r in rows if r[0] > 0)
    for (f0, e0), (f1, e1) in zip(rows, rows[1:]):
        if e0 <= eff <= e1 and e1 > e0:
            t = (eff - e0) / (e1 - e0)
            return math.exp(math.log(f0) + t * (math.log(f1) - math.log(f0)))
    raise ValueError(f"efficiency {eff} outside the ROC of {roc_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parent / "results_uu"))
    ap.add_argument("--out", default=str(HERE / "staged_search_fixed_efficiency.csv"))
    a = ap.parse_args()
    inp = json.loads((HERE / "cost_model_inputs.json").read_text())
    ov = inp["overlap"]
    e_B, p_B, c_pe, C_J = ov["eff"], ov["fap"], ov["pe_per_event_s"], inp["C_PE_ref_s"]
    cost = inp["PI"]["ET_v3"]["cost"]
    c_event, c_head = cost["event_encoding_cpu_s"], cost["pair_head_cpu_s"]
    rows = []
    for cfg, cat in (("O4", "O4-like year (~200 BBH)"), ("O4", "O5-like year (~1000 BBH)"), ("ET", "ET year (~1e5 BBH)")):
        N = inp["catalogues"][cat]
        n_pair = N * (N - 1) / 2
        for seed_tag in ("pi", "pi_s43"):
            net = json.loads((Path(a.results) / cfg / f"{seed_tag}.json").read_text())["fixed_efficiency"]
            roc_td = Path(a.results) / cfg / f"{seed_tag}_tdc_roc.csv"
            for c_B in (1.0, 10.0, 60.0):
                A = N * c_pe + n_pair * c_B + p_B * n_pair * C_J
                for x in ("0.9", "0.95", "0.99"):
                    k = net[x]
                    p_P, kept = k["fpp"], k["efficiency"]
                    f_ev = 1.0 - (1.0 - p_P) ** (N - 1)
                    C = N * c_event + n_pair * c_head + f_ev * N * c_pe + p_P * n_pair * c_B + p_P * p_B * n_pair * C_J
                    target = float(x) * e_B
                    try:
                        p_td = interp_fpp_at_eff(roc_td, target)
                        B = N * c_event + n_pair * c_head + p_td * n_pair * C_J
                    except ValueError:
                        p_td, B = float("nan"), float("nan")
                    rows.append({
                        "catalog": cat, "events": N, "pi_resnet_model": seed_tag, "po2_cost_per_pair_s": c_B,
                        "kept_fraction_required": float(x), "overall_efficiency_required": round(target, 4),
                        "A_po2_jpe_cpu_years": A / YEAR,
                        "B_pi_td_fpp": p_td, "B_pairs_to_jpe": p_td * n_pair, "B_pi_jpe_cpu_years": B / YEAR,
                        "C_pi_fpp": p_P, "C_pi_kept_measured": kept, "C_events_needing_pe_fraction": f_ev,
                        "C_pairs_to_po2": p_P * n_pair, "C_pairs_to_jpe": p_P * p_B * n_pair,
                        "C_pi_po2_jpe_cpu_years": C / YEAR, "A_over_C": A / C,
                        "C_overall_efficiency_low": kept * e_B, "C_overall_efficiency_high": min(kept, e_B)})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"PO2.0: efficiency {e_B} at {p_B:g}; PE {c_pe:g} s per event; joint PE {C_J:g} s per pair; "
          f"PI-ResNet {c_event:g} s per event + {c_head:g} s per pair (one CPU thread)\n")
    hdr = f"{'catalog':26s} {'seed':7s} {'c_B':>4s} {'keep':>5s} {'A [CPU-yr]':>11s} {'B [CPU-yr]':>11s} {'C [CPU-yr]':>11s} {'A/C':>6s} {'p_P':>8s} {'to PO2':>9s} {'to JPE (C)':>10s} {'eff C':>13s}"
    print(hdr)
    for r in rows:
        print(f"{r['catalog']:26s} {r['pi_resnet_model']:7s} {r['po2_cost_per_pair_s']:4.0f} {r['kept_fraction_required']:5.2f} "
              f"{r['A_po2_jpe_cpu_years']:11.3g} {r['B_pi_jpe_cpu_years']:11.3g} {r['C_pi_po2_jpe_cpu_years']:11.3g} {r['A_over_C']:6.1f} "
              f"{r['C_pi_fpp']:8.3g} {r['C_pairs_to_po2']:9.3g} {r['C_pairs_to_jpe']:10.3g} "
              f"{r['C_overall_efficiency_low']:.3f}-{r['C_overall_efficiency_high']:.3f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
