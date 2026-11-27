#!/usr/bin/env python3
"""Summary numbers of the v3 catalogs, computed from their metadata tables.

  population_summary.py --base /root/autodl-tmp/apjs_rev --out results_uu/population_summary.json

Reads, under --base, for ET the development catalog of data_v3_ET3 and the evaluation catalog of
data_v3_ET2, for O4 both catalogs of data_v3_O4, and the two elliptical-NFW sets (data_v3_ET2: as
generated; data_v3_ET2m: amplitudes scaled to the S/N of the galaxy pairs). Only pair_meta.csv,
event_meta.csv, generation_meta_v3.json and, for the detection rates, ler's ler_params.json are read.

S/N columns: snr_net is the network optimal S/N of the injected waveform from the low-frequency limit
of the data, snr_net20 the same from 20 Hz, snr_net_ler the S/N on which ler/gwsnr decided detection
(IMRPhenomD without spins, from 20 Hz), snr_win_A the S/N of the part of the signal inside the stream-A
window (2 s) that the networks receive.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ncx2

Q3 = (0.10, 0.50, 0.90)
Q5 = (0.05, 0.50, 0.95)
MSUN_S = 4.925490947e-6   # G Msun / c^3 in seconds


def chirp_time(m1, m2, f):
    """Leading-order time to coalescence from frequency f, for detector-frame masses in solar masses."""
    mc = (np.asarray(m1) * np.asarray(m2)) ** 0.6 / (np.asarray(m1) + np.asarray(m2)) ** 0.2 * MSUN_S
    return 5.0 / 256.0 * (np.pi * f) ** (-8.0 / 3.0) * mc ** (-5.0 / 3.0)


def q(x, qs=Q3):
    return [float(v) for v in np.quantile(np.asarray(x, float), qs)]


def lensed_block(pm: pd.DataFrame, fmin: float) -> dict:
    lo, hi = np.minimum(pm.snr_net_1, pm.snr_net_2), np.maximum(pm.snr_net_1, pm.snr_net_2)
    delay = np.abs(pm.delay_s) / 86400.0
    out = {
        "systems": int(len(pm)),
        "snr_image1_10_50_90": q(pm.snr_net_1), "snr_image2_10_50_90": q(pm.snr_net_2),
        "snr_fainter_10_50_90": q(lo), "snr_louder_10_50_90": q(hi),
        "image1_is_louder_fraction": float((pm.snr_net_1 > pm.snr_net_2).mean()),
        "abs_magnification_image1_10_50_90": q(np.abs(pm.mu_1)), "abs_magnification_image2_10_50_90": q(np.abs(pm.mu_2)),
        "delay_days_5_50_95": q(delay, Q5), "delay_days_10_50_90": q(delay), "delay_days_min_max": [float(delay.min()), float(delay.max())],
        "delay_below_1_day_fraction": float((delay < 1).mean()), "delay_above_30_days_fraction": float((delay > 30).mean()),
        "source_redshift_5_50_95": q(pm.zs, Q5),
        "total_mass_detector_frame_5_50_95": q(pm.mass_1 + pm.mass_2, Q5),
        "total_mass_detector_frame_above_500_fraction": float(((pm.mass_1 + pm.mass_2) > 500).mean()),
        "image_types": {f"{int(a)}-{int(b)}": int(n) for (a, b), n in pm.groupby(["type_1", "type_2"]).size().items()},
        "n_images": {str(int(k)): int(v) for k, v in pm.n_images.value_counts().sort_index().items()},
        "optimal_snr20_below_8_fraction_image1": float((pm.snr_net20_1 < 8).mean()),
        "optimal_snr20_below_8_fraction_image2": float((pm.snr_net20_2 < 8).mean()),
        "start_frequency_raised_fraction": float(((pm.f_start_1 > fmin + 1e-6) | (pm.f_start_2 > fmin + 1e-6)).mean()),
        "start_frequency_max_hz": float(max(pm.f_start_1.max(), pm.f_start_2.max())),
        "pairs_with_exactly_one_type_II_image_fraction": float(((pm.type_1 == 2) ^ (pm.type_2 == 2)).mean()),
    }
    if "n_detected_images" in pm:
        out["n_detected_images"] = {str(int(k)): int(v) for k, v in pm.n_detected_images.value_counts().sort_index().items()}
        out["mean_detected_images"] = float(pm.n_detected_images.mean())
        out["more_than_two_detected_images_fraction"] = float((pm.n_detected_images > 2).mean())
    if "snr_win_A_1" in pm:
        out["stream_A_snr2_fraction_5_50_95"] = q(np.r_[(pm.snr_win_A_1 / pm.snr_net_1) ** 2, (pm.snr_win_A_2 / pm.snr_net_2) ** 2], Q5)
    if "snr_net_ler_1" in pm:
        r = np.r_[pm.snr_net20_1 / pm.snr_net_ler_1, pm.snr_net20_2 / pm.snr_net_ler_2]
        out["injected_over_detection_snr_5_50_95"] = q(r, Q5)
    if "sigma" in pm:
        out["lens_5_95"] = {k: q(pm[c], (0.05, 0.95)) for k, c in (("z_lens", "zl"), ("sigma_v_km_s", "sigma"), ("axis_ratio", "q"),
                                                                   ("slope", "gamma"), ("shear_1", "gamma1"), ("shear_2", "gamma2"))}
    if "m200" in pm:
        out["halo"] = {"m200_msun_5_50_95": q(pm.m200, Q5), "c200_5_50_95": q(pm.c200, Q5), "axis_ratio_5_50_95": q(pm.q, Q5),
                       "z_lens_5_50_95": q(pm.zl, Q5),
                       "pairs_with_a_type_III_image_fraction": float(((pm.type_1 == 3) | (pm.type_2 == 3)).mean())}
    if "amplitude_factor" in pm:
        out["amplitude_factor_10_50_90"] = q(pm.amplitude_factor)
    return out


def unlensed_block(um: pd.DataFrame, fmin: float) -> dict:
    below20 = 1.0 - (um.snr_net20 / um.snr_net) ** 2
    t20, tmin = chirp_time(um.mass_1, um.mass_2, 20.0), chirp_time(um.mass_1, um.mass_2, fmin)
    extra = {}
    if "snr_win_A" in um:
        extra["stream_A_snr2_fraction_5_50_95"] = q((um.snr_win_A / um.snr_net) ** 2, Q5)
    return extra | {
        "duration_from_20hz_s_50_95_max": [float(np.median(t20)), float(np.quantile(t20, 0.95)), float(t20.max())],
        "duration_from_20hz_above_2s_fraction": float((t20 > 2.0).mean()),
        "duration_from_fmin_s_50_95_max": [float(np.median(tmin)), float(np.quantile(tmin, 0.95)), float(tmin.max())],
        "duration_from_fmin_above_2s_fraction": float((tmin > 2.0).mean()),
        "events": int(len(um)),
        "snr_10_50_90": q(um.snr_net), "snr_from_20hz_10_50_90": q(um.snr_net20),
        "snr_squared_fraction_below_20hz_5_50_95": q(below20, Q5),
        "optimal_snr20_below_8_fraction": float((um.snr_net20 < 8).mean()),
        "injected_over_detection_snr_5_50_95": q(um.snr_net20 / um.snr_net_ler, Q5),
        "source_redshift_5_50_95": q(um.zs, Q5),
        "total_mass_detector_frame_5_50_95": q(um.mass_1 + um.mass_2, Q5),
        "total_mass_detector_frame_above_500_fraction": float(((um.mass_1 + um.mass_2) > 500).mean()),
        "start_frequency_raised_fraction": float((um.f_start > fmin + 1e-6).mean()),
        "start_frequency_max_hz": float(um.f_start.max()),
        "spin_magnitude_median": float(np.median(np.r_[um.a_1, um.a_2])),
        "tilt_median_deg": float(np.degrees(np.median(np.r_[um.tilt_1, um.tilt_2]))),
    }


def span_days(pm, um):
    t = np.r_[pm.geocent_time, pm.geocent_time + pm.delay_s, um.geocent_time]
    return float((t.max() - t.min()) / 86400.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = Path(a.base)
    out = {"detection_probability_at_optimal_snr": {
        str(r): float(ncx2.sf(8.0 ** 2, 6, r ** 2)) for r in (6, 7, 8, 9)}}
    for cfg, dev, ev in (("ET", "data_v3_ET3", "data_v3_ET2"), ("O4", "data_v3_O4", "data_v3_O4")):
        gm = json.loads((base / dev / "generation_meta_v3.json").read_text())
        fmin = float(gm["fmin_hz"])
        block = {"fmin_hz": fmin, "detectors": gm["detectors"]}
        for role, root, sub in (("development", dev, "0222"), ("evaluation", ev, "0228")):
            pm = pd.read_csv(base / root / f"SIS_data_{sub}/pair_meta.csv")
            um = pd.read_csv(base / root / f"Unlensed_data_{sub}/event_meta.csv")
            block[role] = {"lensed": lensed_block(pm, fmin), "unlensed": unlensed_block(um, fmin), "catalog_span_days": span_days(pm, um)}
        ps = gm["pair_stats"]
        drawn = sum(v["systems_in_json"] for v in ps.values() if isinstance(v, dict))
        overlap = sum(v["excluded_overlapping_delay"] for v in ps.values() if isinstance(v, dict))
        heavy = int(ps["excluded_heavy_detector_frame"])
        kept = block["development"]["lensed"]["systems"] + block["evaluation"]["lensed"]["systems"]
        assert drawn - overlap - heavy == kept, (cfg, drawn, overlap, heavy, kept)
        block["cuts"] = {"lensed_systems_drawn": drawn, "excluded_delay_below_128_s": overlap,
                         "excluded_delay_below_128_s_fraction": overlap / drawn,
                         "excluded_total_mass_above_800": heavy, "excluded_total_mass_above_800_fraction_of_remaining": heavy / (drawn - overlap)}
        # unlensed events removed by the same mass limit: events drawn (length of the ler files, or the largest index kept) minus events kept
        um_all = pd.concat([pd.read_csv(base / root / f"Unlensed_data_{sub}/event_meta.csv") for root, sub in ((dev, "0222"), (ev, "0228"))])
        n_drawn, exact = 0, True
        for name, grp in um_all.groupby("ler_file"):
            f = base / f"ler_{cfg}/ler_data_{cfg}" / name
            if f.exists():
                n_drawn += len(json.loads(f.read_text())["zs"])
            else:
                n_drawn += int(grp.ler_index.max()) + 1; exact = False
        block["cuts"] |= {"unlensed_events_drawn": int(n_drawn), "unlensed_events_drawn_from_ler_files": exact,
                          "unlensed_excluded_total_mass_above_800": int(n_drawn - len(um_all)),
                          "unlensed_excluded_total_mass_above_800_fraction": float((n_drawn - len(um_all)) / n_drawn)}
        block["total_mass_detector_frame_above_500_fraction_max"] = max(
            block[r][k]["total_mass_detector_frame_above_500_fraction"] for r in ("development", "evaluation") for k in ("lensed", "unlensed"))
        par = base / f"ler_{cfg}/ler_data_{cfg}/ler_params.json"      # the rates ler computed in its selection runs
        if par.exists():
            r = json.loads(par.read_text())
            u, l = float(r["detectable_unlensed_rate_per_year"]), float(r["detectable_lensed_rate_per_year"])
            block["ler_rates"] = {"detectable_unlensed_per_year": u, "detectable_lensed_systems_per_year": l, "lensed_over_unlensed": l / u}
            # fraction of the detected events that are lensed images: every lensed system contributes its detected images
            nbar = float(np.mean([block[r]["lensed"]["mean_detected_images"] for r in ("development", "evaluation")]))
            block["ler_rates"]["detected_images_per_lensed_system"] = nbar
            block["ler_rates"]["lensed_image_fraction_of_detected_events"] = l * nbar / (u + l * nbar)
            m = re.search(r"'R0': ([0-9.eE+-]+)", str(r.get("gw_functions_params", "")))
            if m:
                block["ler_rates"]["local_merger_rate_density_per_gpc3_yr"] = float(m.group(1)) * 1e9
        out[cfg] = block
    for name, root in (("ET_NFW", "data_v3_ET2"), ("ET_NFW_snr_matched", "data_v3_ET2m")):
        p = base / root / "NFW_data_0228/pair_meta.csv"
        if p.exists():
            out[name] = {"lensed": lensed_block(pd.read_csv(p), 5.0)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for cfg in ("ET", "O4"):
        e = out[cfg]["evaluation"]
        print(cfg, "evaluation: lensed", e["lensed"]["systems"], "unlensed", e["unlensed"]["events"],
              "| fainter", np.round(e["lensed"]["snr_fainter_10_50_90"], 2), "louder", np.round(e["lensed"]["snr_louder_10_50_90"], 2),
              "unlensed", np.round(e["unlensed"]["snr_10_50_90"], 2), "| span", round(e["catalog_span_days"], 1), "d")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
