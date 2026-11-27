#!/usr/bin/env python3
"""Compute of three staged searches at a fixed overall efficiency.

  A  PO2.0 -> joint PE               every event needs a posterior, every pair the overlap statistic
  B  PI-ResNet -> joint PE           no posterior before the joint analysis
  C  PI-ResNet -> PO2.0 -> joint PE  PI-ResNet decides which pairs reach the overlap statistic

Requirement, stated relative to A: the search keeps at least a fraction x of the lensed pairs that
PO2.0 alone recovers at its published operating point (efficiency e_B at false-positive probability
p_B), i.e. an overall efficiency of at least x e_B.

C. PI-ResNet keeps a fraction k of all lensed pairs and passes a fraction p_P(k) of the unrelated
pairs, read from its measured ROC against unlensed pairs. The fraction of lensed pairs that pass both
stages lies between max(0, k + e_B - 1), when PI-ResNet loses only pairs that PO2.0 would have
recovered, and min(k, e_B); it is k e_B when the two stages miss pairs independently. Two choices of
k are therefore tabulated:
  independent   k = x                 meets the requirement if the misses are independent
  guaranteed    k = 1 - e_B (1 - x)   meets it whatever the correlation of the misses
Passing more pairs costs more and passing fewer misses the requirement, so k is the only free choice.

B. The PI-ResNet statistic with the time delay must itself reach x e_B, which fixes its
false-positive probability p_P' from its ROC.

Per year of N events (n_pair = N (N - 1) / 2 pairs), in CPU-seconds:
  A:  N c_pe + n_pair c_B + p_B n_pair C_J
  B:  N c_event + n_pair c_head + p_P' n_pair C_J
  C:  N c_event + n_pair c_head + f_ev N c_pe + p_P n_pair c_B + p_J n_pair C_J
      f_ev = 1 - (1 - p_P)^(N - 1): an event that keeps at least one partner still needs a posterior.
      p_J, the fraction of unrelated pairs that pass both stages, lies between p_P p_B (independent
      false positives) and min(p_P, p_B) (every false positive of the rarer stage also passes the
      other). Both ends are tabulated.

Also tabulated (PROTOCOL_V3.md, Addendum 17): search C with the time delay included in the first stage
(p_P read from the ROC of the statistic with the time delay, columns Ctd_*); the three parts of the cost
of A (single-event PE, PO2.0, joint PE); and A and C with single-event PE more expensive by the factor
"pe_cost_sensitivity_factor" of the inputs (columns *_pe_high), since C saves none of that part.

Only the standard library is used. Inputs: the block "staged_search" of cost_model_inputs.json (values
from the literature, each with its source) and the all-pairs results (ROC files) of the networks.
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
    ap.add_argument("--et-dir", default="ET", help="sub-directory of --results with the ET all-pairs results")
    ap.add_argument("--o4-dir", default="O4")
    ap.add_argument("--tags", default="pi,pi_s43,pi_s44,pi_s45", help="PI-ResNet runs to tabulate (missing ones are skipped)")
    ap.add_argument("--out", default=str(HERE / "staged_search_fixed_efficiency.csv"))
    a = ap.parse_args()
    inp = json.loads((HERE / "cost_model_inputs.json").read_text())
    ss = inp["staged_search"]
    e_B, p_B, c_pe, C_J = ss["po2_efficiency"], ss["po2_fpp"], ss["pe_per_event_s"], ss["joint_pe_per_pair_s"]
    c_event, c_head = ss["pi_resnet_event_cpu_s"], ss["pi_resnet_pair_cpu_s"]
    pe_factor = float(ss["pe_cost_sensitivity_factor"])
    rows = []
    for sub, cat in ((a.o4_dir, "O4-like year"), (a.o4_dir, "O5-like year"), (a.et_dir, "ET year")):
        N = ss["events_per_year"][cat]
        n_pair = N * (N - 1) / 2
        for tag in a.tags.split(","):
            roc, roc_td = Path(a.results) / sub / f"{tag}_roc.csv", Path(a.results) / sub / f"{tag}_tdc_roc.csv"
            if not roc.exists():
                continue
            for c_B in ss["po2_cost_per_pair_s"]:
                A = N * c_pe + n_pair * c_B + p_B * n_pair * C_J
                A_parts = {"A_pe_cpu_years": N * c_pe / YEAR, "A_po2_cpu_years": n_pair * c_B / YEAR,
                           "A_joint_pe_cpu_years": p_B * n_pair * C_J / YEAR}
                A_high = A + (pe_factor - 1.0) * N * c_pe
                for x in ss["kept_fractions"]:
                    target = x * e_B
                    try:
                        p_td = interp_fpp_at_eff(roc_td, target)
                        B = N * c_event + n_pair * c_head + p_td * n_pair * C_J
                    except (ValueError, FileNotFoundError):
                        p_td, B = float("nan"), float("nan")
                    for rule, k in (("independent", x), ("guaranteed", 1.0 - e_B * (1.0 - x))):
                        p_P = interp_fpp_at_eff(roc, k)
                        f_ev = 1.0 - (1.0 - p_P) ** (N - 1)
                        base = N * c_event + n_pair * c_head + f_ev * N * c_pe + p_P * n_pair * c_B
                        C_ind = base + p_P * p_B * n_pair * C_J
                        C_cor = base + min(p_P, p_B) * n_pair * C_J
                        high = (pe_factor - 1.0) * f_ev * N * c_pe          # the same search with more expensive single-event PE
                        try:                                                # first stage with the time delay
                            p_Pt = interp_fpp_at_eff(roc_td, k)
                            f_evt = 1.0 - (1.0 - p_Pt) ** (N - 1)
                            base_t = N * c_event + n_pair * c_head + f_evt * N * c_pe + p_Pt * n_pair * c_B
                            Ct_ind, Ct_cor = base_t + p_Pt * p_B * n_pair * C_J, base_t + min(p_Pt, p_B) * n_pair * C_J
                        except (ValueError, FileNotFoundError):
                            p_Pt = f_evt = Ct_ind = Ct_cor = float("nan")
                        rows.append({
                            "catalog": cat, "events": N, "pi_resnet_run": tag, "po2_cost_per_pair_s": c_B,
                            "x_fraction_of_po2_pairs_required": x, "overall_efficiency_required": round(target, 4),
                            "kept_fraction_rule": rule, "pi_resnet_kept_fraction_k": round(k, 4),
                            "pi_resnet_fpp_at_k": p_P,
                            "overall_efficiency_C_min": max(0.0, k + e_B - 1.0), "overall_efficiency_C_independent": k * e_B,
                            "overall_efficiency_C_max": min(k, e_B),
                            "A_cpu_years": A / YEAR, **A_parts,
                            "B_pi_td_fpp": p_td, "B_pairs_to_joint_pe": p_td * n_pair, "B_cpu_years": B / YEAR,
                            "C_events_needing_pe_fraction": f_ev, "C_pairs_to_po2": p_P * n_pair,
                            "C_cpu_years_independent_fp": C_ind / YEAR, "C_cpu_years_correlated_fp": C_cor / YEAR,
                            "A_over_C_independent_fp": A / C_ind, "A_over_C_correlated_fp": A / C_cor,
                            "C_po2_cpu_years": p_P * n_pair * c_B / YEAR,
                            "C_joint_pe_cpu_years_independent_fp": p_P * p_B * n_pair * C_J / YEAR,
                            "C_joint_pe_cpu_years_correlated_fp": min(p_P, p_B) * n_pair * C_J / YEAR,
                            "pi_resnet_td_fpp_at_k": p_Pt, "Ctd_events_needing_pe_fraction": f_evt,
                            "Ctd_cpu_years_independent_fp": Ct_ind / YEAR, "Ctd_cpu_years_correlated_fp": Ct_cor / YEAR,
                            "A_over_Ctd_independent_fp": A / Ct_ind, "A_over_Ctd_correlated_fp": A / Ct_cor,
                            "pe_cost_sensitivity_factor": pe_factor,
                            "A_cpu_years_pe_high": A_high / YEAR,
                            "A_over_C_independent_fp_pe_high": A_high / (C_ind + high), "A_over_C_correlated_fp_pe_high": A_high / (C_cor + high),
                            "single_event_pe_cpu_years": N * c_pe / YEAR})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"PO2.0: efficiency {e_B} at {p_B:g}; PE {c_pe:g} s per event; joint PE {C_J:g} s per pair; "
          f"PI-ResNet {c_event:g} s per event + {c_head:g} s per pair (one CPU thread)\n")
    print(f"{'catalog':13s} {'run':7s} {'c_B':>5s} {'x':>5s} {'rule':11s} {'k':>6s} {'p_P':>8s} {'A':>9s} {'B':>9s} "
          f"{'C ind':>8s} {'C cor':>8s} {'A/C ind':>8s} {'A/C cor':>8s} {'eff C min-ind-max':>19s}")
    for r in rows:
        print(f"{r['catalog']:13s} {r['pi_resnet_run']:7s} {r['po2_cost_per_pair_s']:5g} {r['x_fraction_of_po2_pairs_required']:5.2f} "
              f"{r['kept_fraction_rule']:11s} {r['pi_resnet_kept_fraction_k']:6.4f} {r['pi_resnet_fpp_at_k']:8.3g} "
              f"{r['A_cpu_years']:9.3g} {r['B_cpu_years']:9.3g} {r['C_cpu_years_independent_fp']:8.3g} {r['C_cpu_years_correlated_fp']:8.3g} "
              f"{r['A_over_C_independent_fp']:8.1f} {r['A_over_C_correlated_fp']:8.1f} "
              f"{r['overall_efficiency_C_min']:.3f}-{r['overall_efficiency_C_independent']:.3f}-{r['overall_efficiency_C_max']:.3f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
