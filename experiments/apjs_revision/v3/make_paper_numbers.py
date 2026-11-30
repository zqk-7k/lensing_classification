#!/usr/bin/env python3
"""Every number and table of the manuscript, from the exported result files.

  make_paper_numbers.py --results results_uu --out <dir> [--summary results_uu/README.md] [--strict]

Writes into <dir>:
  numbers.tex    one line \\setval{key}{value} per number; the manuscript uses \\val{key}
  numbers.json   the same values with the file and field each one was read from (the ledger)
  table_*.tex    the bodies of the tables
--summary writes the main results as Markdown tables from the same values; --strict stops when a network
or a table cell that the manuscript needs is missing.

Nothing is computed here beyond formatting, means and ranges over the training seeds, and ratios of
tabulated quantities; every value is traced to a result file in numbers.json. A missing input file
leaves its keys undefined (the manuscript then fails to compile where they are used).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
FPP = {"2": "0.01", "3": "0.001", "4": "0.0001", "5": "1e-05"}
TAGS = {"pi": "pi", "pi_s43": "pi43", "pi_s44": "pi44", "pi_s45": "pi45", "pi3A": "piA", "v2info": "red",
        "pi_sp": "pisp", "pi_un": "piun", "pi_x2": "pix2", "pi_jit": "pijit", "pi_jit1": "pijitone", "early": "early", "early_s43": "early43", "early_s44": "early44",
        "early_s45": "early45", "pi3A_s43": "piA43", "pi3A_s44": "piA44", "pi3A_s45": "piA45", "cqt": "cqt", "cqt_s43": "cqt43", "pi_mean": "pimean"}
# networks trained more than once: the trainings of each, in the order of their seeds (42, 43, 44, 45)
GROUPS = {"pi": ["pi", "pi_s43", "pi_s44", "pi_s45"], "piA": ["pi3A", "pi3A_s43", "pi3A_s44", "pi3A_s45"],
          "early": ["early", "early_s43", "early_s44", "early_s45"], "cqt": ["cqt", "cqt_s43"], "red": ["v2info"]}
SEEDS = ["pi", "pi_s43", "pi_s44", "pi_s45"]
SETS = {"ET": ("ET3", "uu_cal"), "O4": ("O4", "uu_cal"), "NFW": ("ET3_NFW", "nfw_uu_cal"), "NFWm": ("ET3_NFWm", "nfwm_uu_cal"),
        "ETfirst": ("ET", "uu")}   # ETfirst: the ET networks trained on the first development catalog (data_v3_ET), kept for the record

VALUES: dict[str, dict] = {}
GROUP_SD: dict = {}
STAGED_CSV: Path | None = None      # --staged-csv: a table of the cost model other than the one in the repository


def put(key, value, source, note=""):
    assert key not in VALUES, f"duplicate key {key}"
    VALUES[key] = {"value": str(value), "source": source, "note": note}


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def ci(c, digits=1):
    return f"[{100 * c[0]:.{digits}f}, {100 * c[1]:.{digits}f}]"


def signed(x, digits=1):
    return f"{100 * x:+.{digits}f}".replace("-", "$-$").replace("+", "$+$")


def signed_ci(c, digits=1):
    f = lambda v: f"{100 * v:+.{digits}f}".replace("-", "$-$").replace("+", "$+$")
    return f"[{f(c[0])}, {f(c[1])}]"


def sci(x, digits=1):
    """1.03e-3 -> 1.0\\times10^{-3} (math mode)."""
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


def sig(x, n=2):
    return f"{float(f'{x:.{n}g}'):g}"


def sig3(x):
    """Three significant digits without exponent: 12.7, 98.0, 257, 0.00523."""
    x = float(x)
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 0.1:
        return f"{x:.2f}"
    return f"{float(f'{x:.2g}'):g}"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ------------------------------------------------------------------ all-pairs analyses
def allpairs(res: Path):
    for name, (sub, _) in SETS.items():
        d = res / sub
        for tag, short in TAGS.items():
            for td, suffix in (("", ""), ("td", "_tdc")):
                js = load(d / f"{tag}{suffix}.json")
                if js is None:
                    continue
                src = f"{sub}/{tag}{suffix}.json"
                k = f"{name}.{short}.{td}"
                put(k + "auc", f"{js['auc_vs_unlensed_pairs']:.4f}", src, "auc_vs_unlensed_pairs")
                for n, f in FPP.items():
                    o = js["operating_points"][f]
                    put(f"{k}eff{n}", pct(o["efficiency"]), src, f"operating_points[{f}].efficiency")
                    if "efficiency_ci_with_threshold" in o:        # absent in analyses made before Addendum 12
                        put(f"{k}ci{n}", ci(o["efficiency_ci_with_threshold"]), src, f"operating_points[{f}].efficiency_ci_with_threshold")
                    put(f"{k}fpp{n}", sci(o["achieved_fpp"]), src, f"operating_points[{f}].achieved_fpp")
                    put(f"{k}fppci{n}", f"[{sci(o['fpp_ci'][0])},\\,{sci(o['fpp_ci'][1])}]", src, f"operating_points[{f}].fpp_ci")
                    put(f"{k}fppLL{n}", sci(o["fpp_lensed_lensed"]), src, f"operating_points[{f}].fpp_lensed_lensed")
                    put(f"{k}fppLU{n}", sci(o["fpp_lensed_unlensed"]), src, f"operating_points[{f}].fpp_lensed_unlensed")
                    put(f"{k}fppLLratio{n}", sig(o["fpp_lensed_lensed"] / float(f), 2), src, f"operating_points[{f}].fpp_lensed_lensed / {f}")
                    put(f"{k}fppLUratio{n}", sig(o["fpp_lensed_unlensed"] / float(f), 2), src, f"operating_points[{f}].fpp_lensed_unlensed / {f}")
                    put(f"{k}ncal{n}", thousands(o["calibration_pairs_above"]), src, f"operating_points[{f}].calibration_pairs_above")
                if tag == "pi" and not td:
                    c = js["counts"]
                    for kk, field in (("ncalpairs", "calibration_unlensed_pairs"), ("nevalpairs", "evaluation_unlensed_pairs"),
                                      ("nlensed", "evaluation_lensed_pairs")):
                        put(f"{name}.{kk}", thousands(c[field]), src, f"counts.{field}")
                    meta = load(d / f"pi_allpairs_0228_{'nfw' if name.startswith('NFW') else 'sis'}.metadata.json")
                    if meta is not None:
                        msrc = f"{sub}/pi_allpairs_0228_*.metadata.json"
                        for kk, field in (("ncallensed", "calibration_lensed_ids"), ("ncalunl", "calibration_unlensed_ids"), ("nevalunl", "evaluation_unlensed_ids")):
                            put(f"{name}.{kk}", thousands(meta["counts"][field]), msrc, f"counts.{field}")
        for td, suffix in (("", ""), ("td", "_tdc")):       # mean and range over the training seeds
            runs = [(t, load(d / f"{t}{suffix}.json")) for t in SEEDS]
            runs = [(t, j) for t, j in runs if j is not None]
            if len(runs) < 2:
                continue
            src = ", ".join(f"{sub}/{t}{suffix}.json" for t, _ in runs)
            put(f"{name}.seeds.{td}n", len(runs), src, "number of training seeds available")
            for n, f in FPP.items():
                e = [j["operating_points"][f]["efficiency"] for _, j in runs]
                put(f"{name}.seeds.{td}mean{n}", pct(sum(e) / len(e)), src, f"mean over seeds of operating_points[{f}].efficiency")
                put(f"{name}.seeds.{td}min{n}", pct(min(e)), src, "minimum over seeds")
                put(f"{name}.seeds.{td}max{n}", pct(max(e)), src, "maximum over seeds")
                if min(e) > 0:
                    put(f"{name}.seeds.{td}ratio{n}", sig(max(e) / min(e), 2), src, "maximum over seeds / minimum over seeds")
                ach = [j["operating_points"][f]["achieved_fpp"] for _, j in runs]
                put(f"{name}.seeds.{td}fppmin{n}", sci(min(ach)), src, "minimum over seeds of operating_points[..].achieved_fpp")
                put(f"{name}.seeds.{td}fppmax{n}", sci(max(ach)), src, "maximum over seeds of operating_points[..].achieved_fpp")
                others = [j["operating_points"][f]["efficiency"] for t, j in runs if t != "pi"]
                put(f"{name}.seeds.{td}othersmin{n}", pct(min(others)), src, "minimum over the seeds other than 42")
                put(f"{name}.seeds.{td}othersmax{n}", pct(max(others)), src, "maximum over the seeds other than 42")
            a = [j["auc_vs_unlensed_pairs"] for _, j in runs]
            put(f"{name}.seeds.{td}aucmin", f"{min(a):.4f}", src, "minimum AUC over seeds")
            put(f"{name}.seeds.{td}aucmax", f"{max(a):.4f}", src, "maximum AUC over seeds")
        for group in ("piA",):                              # the same for the stream-A-only network
            for td, suffix in (("", ""), ("td", "_tdc")):
                runs = [(t, load(d / f"{t}{suffix}.json")) for t in GROUPS[group]]
                runs = [(t, j) for t, j in runs if j is not None]
                if not runs:
                    continue
                src = ", ".join(f"{sub}/{t}{suffix}.json" for t, _ in runs)
                put(f"{name}.as.{group}.{td}n", len(runs), src, "number of trainings available")
                for n, f in FPP.items():
                    e = [j["operating_points"][f]["efficiency"] for _, j in runs]
                    put(f"{name}.as.{group}.{td}mean{n}", pct(sum(e) / len(e)), src, f"mean over the trainings of operating_points[{f}].efficiency")
                    put(f"{name}.as.{group}.{td}min{n}", pct(min(e)), src, "minimum over the trainings")
                    put(f"{name}.as.{group}.{td}max{n}", pct(max(e)), src, "maximum over the trainings")
        for td, suffix in (("", ""), ("td", "_tdc")):       # detection reweighting
            js = load(d / f"pi{suffix}_detrw.json")
            if js is None:
                continue
            src = f"{sub}/pi{suffix}_detrw.json"
            for n, f in FPP.items():
                put(f"{name}.pirw.{td}eff{n}", pct(js["operating_points"][f]["efficiency"]), src, f"operating_points[{f}].efficiency (reweighted)")
            if not td:
                r = js["detection_reweight"]
                put(f"{name}.pirw.ess", thousands(round(r['effective_evaluation_lensed_pairs'])), src, "effective_evaluation_lensed_pairs")
                put(f"{name}.pirw.essunl", f"{r['effective_evaluation_unlensed_events']:.0f}", src, "effective_evaluation_unlensed_events")
        for td, suffix in (("", ""), ("td", "_tdc")):       # reweighting to a selection on the S/N from the low-frequency limit (Addendum 17)
            js = load(d / f"pi{suffix}_detrw5.json")
            if js is None:
                continue
            src = f"{sub}/pi{suffix}_detrw5.json"
            for n, f in FPP.items():
                put(f"{name}.pirw5.{td}eff{n}", pct(js["operating_points"][f]["efficiency"]), src, f"operating_points[{f}].efficiency (reweighted)")
            if not td:
                r = js["detection_reweight"]
                put(f"{name}.pirw5.ess", thousands(round(r['effective_evaluation_lensed_pairs'])), src, "effective_evaluation_lensed_pairs")
                put(f"{name}.pirw5.essunl", thousands(round(r['effective_evaluation_unlensed_events'])), src, "effective_evaluation_unlensed_events")
                put(f"{name}.pirw5.meanwunl", f"{r['mean_weight_unlensed_events']:.2f}", src, "mean_weight_unlensed_events")


# ------------------------------------------------------------------ manifest analyses
def manifests(res: Path):
    for name, (sub, mset) in SETS.items():
        d = res / sub
        boot, col = load(d / f"threshold_bootstrap_{mset}.json"), load(d / f"collected_{mset}.json")
        if boot is None:
            continue
        src = f"{sub}/threshold_bootstrap_{mset}.json"
        for model, o in boot["models"].items():
            base, td = (model[:-4], "td") if model.endswith("_tdc") else (model, "")
            if base not in TAGS:
                continue
            k = f"{name}.m.{TAGS[base]}.{td}"
            for n, f in FPP.items():
                if f not in o:
                    continue
                put(f"{k}eff{n}", pct(o[f]["efficiency"]), src, f"models.{model}[{f}].efficiency")
                put(f"{k}ci{n}", ci(o[f]["efficiency_ci_with_threshold"]), src, f"models.{model}[{f}].efficiency_ci_with_threshold")
            if col is not None and model in col["models"]:
                put(f"{k}auc", f"{col['models'][model]['auc']:.4f}", f"{sub}/collected_{mset}.json", f"models.{model}.auc")
            if model == "pi":
                put(f"{name}.m.ncalpairs", thousands(o["calibration_background_pairs"]), src, "models.pi.calibration_background_pairs")
        for group, tags in GROUPS.items():                   # mean and range over the trainings of each network, on the common set
            for td, sfx in (("", ""), ("td", "_tdc")):
                have = [t for t in tags if t + sfx in boot["models"]]
                if not have:
                    continue
                gsrc = src + ": models " + ", ".join(t + sfx for t in have)
                put(f"{name}.ms.{group}.{td}n", len(have), gsrc, "number of trainings available")
                for n, f in FPP.items():
                    e = [boot["models"][t + sfx][f]["efficiency"] for t in have if f in boot["models"][t + sfx]]
                    if len(e) != len(have):
                        continue
                    put(f"{name}.ms.{group}.{td}mean{n}", pct(sum(e) / len(e)), gsrc, f"mean over the trainings of [{f}].efficiency")
                    put(f"{name}.ms.{group}.{td}min{n}", pct(min(e)), gsrc, "minimum over the trainings")
                    put(f"{name}.ms.{group}.{td}max{n}", pct(max(e)), gsrc, "maximum over the trainings")
                    if len(e) >= 2:
                        sd = statistics.stdev([100 * x for x in e])
                        GROUP_SD[(name, group, td, n)] = (sd, len(e))
                        put(f"{name}.ms.{group}.{td}sd{n}", f"{sd:.1f}", gsrc, "sample standard deviation over the trainings, percentage points")
        for a_, b_ in (("pi", "early"), ("pi", "piA"), ("pi", "cqt"), ("pi", "red")):     # difference of the means of two networks
            for td in ("", "td"):
                for n in FPP:
                    ka, kb = f"{name}.ms.{a_}.{td}mean{n}", f"{name}.ms.{b_}.{td}mean{n}"
                    if ka in VALUES and kb in VALUES:
                        put(f"{name}.ms.{a_}-{b_}.{td}{n}", f"{float(VALUES[ka]['value']) - float(VALUES[kb]['value']):.1f}", src,
                            f"difference of the two means over trainings ({ka}, {kb})")
                    ga, gb = GROUP_SD.get((name, a_, td, n)), GROUP_SD.get((name, b_, td, n))
                    if ga and gb:
                        put(f"{name}.ms.{a_}-{b_}.{td}se{n}", f"{math.sqrt(ga[0] ** 2 / ga[1] + gb[0] ** 2 / gb[1]):.1f}", src,
                            "standard error of the difference of the two means, from the scatter of the trainings of each network")
        for other in ("early", "cqt", "pi3A", "v2info"):      # smallest difference over the PI-ResNet seeds
            for n, f in FPP.items():
                vals = [boot["pairs"][f"{t}-{other}"][f]["difference"] for t in SEEDS if f"{t}-{other}" in boot["pairs"] and f in boot["pairs"][f"{t}-{other}"]]
                if len(vals) >= 2:
                    put(f"{name}.d.minseed-{TAGS[other]}.{n}", signed(min(vals)), src, f"minimum over {len(vals)} seeds of pairs.<seed>-{other}[{f}].difference")
                    put(f"{name}.d.maxseed-{TAGS[other]}.{n}", signed(max(vals)), src, f"maximum over {len(vals)} seeds of pairs.<seed>-{other}[{f}].difference")
        for pair, o in boot["pairs"].items():
            a, b = pair.split("-")
            ta, tda = (a[:-4], "td") if a.endswith("_tdc") else (a, "")
            tb, tdb = (b[:-4], "td") if b.endswith("_tdc") else (b, "")
            if ta not in TAGS or tb not in TAGS:
                continue
            k = f"{name}.d.{TAGS[ta]}{tda}-{TAGS[tb]}{tdb}."
            for n, f in FPP.items():
                if f not in o:
                    continue
                put(f"{k}{n}", signed(o[f]["difference"]), src, f"pairs.{pair}[{f}].difference")
                put(f"{k}ci{n}", signed_ci(o[f]["ci_with_threshold"]), src, f"pairs.{pair}[{f}].ci_with_threshold")


# ------------------------------------------------------------------ catalogs
def population(res: Path):
    p = load(res / "population_summary.json")
    if p is None:
        return
    src = "population_summary.json"
    for r, v in p["detection_probability_at_optimal_snr"].items():
        put(f"pop.pdet{r}", f"{100 * v:.0f}", src, f"detection_probability_at_optimal_snr[{r}]")
    for cfg in ("ET", "O4"):
        c = p[cfg]
        for role, short in (("development", "dev"), ("evaluation", "eval")):
            L, U = c[role]["lensed"], c[role]["unlensed"]
            k = f"pop.{cfg}.{short}."
            s = f"{cfg}.{role}"
            put(k + "nlensed", thousands(L["systems"]), src, s + ".lensed.systems")
            put(k + "nunlensed", thousands(U["events"]), src, s + ".unlensed.events")
            for q, i in (("10", 0), ("50", 1), ("90", 2)):
                put(f"{k}snrfaint{q}", f"{L['snr_fainter_10_50_90'][i]:.1f}", src, s + ".lensed.snr_fainter_10_50_90")
                put(f"{k}snrloud{q}", f"{L['snr_louder_10_50_90'][i]:.1f}", src, s + ".lensed.snr_louder_10_50_90")
                put(f"{k}snrunl{q}", f"{U['snr_10_50_90'][i]:.1f}", src, s + ".unlensed.snr_10_50_90")
                put(f"{k}delay{q}", sig3(L["delay_days_10_50_90"][i]), src, s + ".lensed.delay_days_10_50_90")
            put(k + "span", f"{c[role]['catalog_span_days']:.0f}", src, s + ".catalog_span_days")
            put(k + "img1louder", f"{100 * L['image1_is_louder_fraction']:.0f}", src, s + ".lensed.image1_is_louder_fraction")
            put(k + "below8img1", pct(L["optimal_snr20_below_8_fraction_image1"]), src, s + ".lensed.optimal_snr20_below_8_fraction_image1")
            put(k + "below8img2", pct(L["optimal_snr20_below_8_fraction_image2"]), src, s + ".lensed.optimal_snr20_below_8_fraction_image2")
            put(k + "below8unl", pct(U["optimal_snr20_below_8_fraction"]), src, s + ".unlensed.optimal_snr20_below_8_fraction")
            put(k + "fstartunl", pct(U["start_frequency_raised_fraction"]), src, s + ".unlensed.start_frequency_raised_fraction")
            put(k + "fstartlensed", pct(L["start_frequency_raised_fraction"]), src, s + ".lensed.start_frequency_raised_fraction")
            put(k + "fstartmax", f"{max(U['start_frequency_max_hz'], L['start_frequency_max_hz']):.1f}", src, s + ": largest start_frequency_max_hz")
            for q, i in (("05", 0), ("50", 1), ("95", 2)):
                put(f"{k}ratiounl{q}", f"{U['injected_over_detection_snr_5_50_95'][i]:.2f}", src, s + ".unlensed.injected_over_detection_snr_5_50_95")
                put(f"{k}below20{q}", f"{100 * U['snr_squared_fraction_below_20hz_5_50_95'][i]:.0f}", src, s + ".unlensed.snr_squared_fraction_below_20hz_5_50_95")
            put(k + "snr20unl50", f"{U['snr_from_20hz_10_50_90'][1]:.1f}", src, s + ".unlensed.snr_from_20hz_10_50_90[1]")
            put(k + "spinmedian", f"{U['spin_magnitude_median']:.2f}", src, s + ".unlensed.spin_magnitude_median")
            put(k + "tiltmedian", f"{U['tilt_median_deg']:.0f}", src, s + ".unlensed.tilt_median_deg")
            put(k + "above500", pct(max(L["total_mass_detector_frame_above_500_fraction"], U["total_mass_detector_frame_above_500_fraction"])),
                src, s + ": larger of the two total_mass_detector_frame_above_500_fraction")
            n = L["n_images"]
            tot = sum(n.values())
            for m in ("2", "3", "4"):
                put(f"{k}nimg{m}", f"{100 * n.get(m, 0) / tot:.0f}", src, s + f".lensed.n_images[{m}] / systems")
            put(k + "mu1", f"{L['abs_magnification_image1_10_50_90'][1]:.1f}", src, s + ".lensed.abs_magnification_image1_10_50_90[1]")
            put(k + "mu2", f"{L['abs_magnification_image2_10_50_90'][1]:.1f}", src, s + ".lensed.abs_magnification_image2_10_50_90[1]")
            put(k + "delaybelow1d", f"{100 * L['delay_below_1_day_fraction']:.0f}", src, s + ".lensed.delay_below_1_day_fraction")
            put(k + "ndetgt2", f"{100 * L['more_than_two_detected_images_fraction']:.0f}", src, s + ".lensed.more_than_two_detected_images_fraction")
            put(k + "onetypeII", f"{100 * L['pairs_with_exactly_one_type_II_image_fraction']:.0f}", src, s + ".lensed.pairs_with_exactly_one_type_II_image_fraction")
            for q, i in (("05", 0), ("50", 1), ("95", 2)):
                put(f"{k}streamA{q}", f"{100 * L['stream_A_snr2_fraction_5_50_95'][i]:.0f}" if L['stream_A_snr2_fraction_5_50_95'][i] < 0.995 else f"{100 * L['stream_A_snr2_fraction_5_50_95'][i]:.1f}",
                    src, s + ".lensed.stream_A_snr2_fraction_5_50_95")
                put(f"{k}streamAunl{q}", f"{100 * U['stream_A_snr2_fraction_5_50_95'][i]:.0f}" if U['stream_A_snr2_fraction_5_50_95'][i] < 0.995 else f"{100 * U['stream_A_snr2_fraction_5_50_95'][i]:.1f}",
                    src, s + ".unlensed.stream_A_snr2_fraction_5_50_95")
            d20 = U["duration_from_20hz_s_50_95_max"]
            put(k + "dur20med", sig(d20[0], 2), src, s + ".unlensed.duration_from_20hz_s_50_95_max[0]")
            put(k + "dur2095", sig(d20[1], 2), src, s + ".unlensed.duration_from_20hz_s_50_95_max[1]")
            put(k + "dur20max", f"{d20[2]:.0f}", src, s + ".unlensed.duration_from_20hz_s_50_95_max[2]")
            put(k + "dur20above2", f"{100 * U['duration_from_20hz_above_2s_fraction']:.0f}", src, s + ".unlensed.duration_from_20hz_above_2s_fraction")
            put(k + "durlowmed", f"{U['duration_from_fmin_s_50_95_max'][0]:.0f}", src, s + ".unlensed.duration_from_fmin_s_50_95_max[0]")
            put(k + "durlowabove2", f"{100 * U['duration_from_fmin_above_2s_fraction']:.0f}", src, s + ".unlensed.duration_from_fmin_above_2s_fraction")
            if "lens_5_95" in L:
                fmt = {"z_lens": "{:.2f}", "sigma_v_km_s": "{:.0f}", "axis_ratio": "{:.2f}", "slope": "{:.2f}", "shear_1": "{:.2f}", "shear_2": "{:.2f}"}
                for name, (lo, hi) in L["lens_5_95"].items():
                    put(f"{k}lens.{name.replace('_', '')}lo", fmt[name].format(lo), src, s + f".lensed.lens_5_95.{name}[0]")
                    put(f"{k}lens.{name.replace('_', '')}hi", fmt[name].format(hi), src, s + f".lensed.lens_5_95.{name}[1]")
        cu = c["cuts"]
        small = lambda x: f"{x:.1f}" if x >= 10 else sig(x, 2)
        put(f"pop.{cfg}.cut128", small(100 * cu["excluded_delay_below_128_s_fraction"]), src, f"{cfg}.cuts.excluded_delay_below_128_s_fraction")
        put(f"pop.{cfg}.cut800", small(100 * cu["excluded_total_mass_above_800_fraction_of_remaining"]), src,
            f"{cfg}.cuts.excluded_total_mass_above_800_fraction_of_remaining")
        put(f"pop.{cfg}.cut800unl", small(100 * cu["unlensed_excluded_total_mass_above_800_fraction"]), src,
            f"{cfg}.cuts.unlensed_excluded_total_mass_above_800_fraction")
        put(f"pop.{cfg}.above500max", small(100 * c["total_mass_detector_frame_above_500_fraction_max"]), src,
            f"{cfg}.total_mass_detector_frame_above_500_fraction_max")
        if "ler_rates" in c:
            lr = c["ler_rates"]
            put(f"pop.{cfg}.lensedfraction", sci(lr["lensed_over_unlensed"]), src, f"{cfg}.ler_rates.lensed_over_unlensed")
            put(f"pop.{cfg}.rateunl", sci(lr["detectable_unlensed_per_year"]), src, f"{cfg}.ler_rates.detectable_unlensed_per_year")
            put(f"pop.{cfg}.imagespersystem", f"{lr['detected_images_per_lensed_system']:.1f}", src, f"{cfg}.ler_rates.detected_images_per_lensed_system")
            put(f"pop.{cfg}.imagefraction", sci(lr["lensed_image_fraction_of_detected_events"]), src, f"{cfg}.ler_rates.lensed_image_fraction_of_detected_events")
            if "local_merger_rate_density_per_gpc3_yr" in lr and "pop.R0" not in VALUES:
                put("pop.R0", f"{lr['local_merger_rate_density_per_gpc3_yr']:g}", src, f"{cfg}.ler_rates.local_merger_rate_density_per_gpc3_yr")
        put(f"pop.{cfg}.drawn", thousands(cu["lensed_systems_drawn"]), src, f"{cfg}.cuts.lensed_systems_drawn")
    if all(f"pop.{cfg}.above500max" in VALUES for cfg in ("ET", "O4")):
        put("pop.above500max", small(max(100 * p[cfg]["total_mass_detector_frame_above_500_fraction_max"] for cfg in ("ET", "O4"))), src,
            "largest total_mass_detector_frame_above_500_fraction_max of the two configurations")
    for name, short in (("ET_NFW", "NFW"), ("ET_NFW_snr_matched", "NFWm")):
        if name not in p:
            continue
        L = p[name]["lensed"]
        k = f"pop.{short}."
        put(k + "n", thousands(L["systems"]), src, name + ".lensed.systems")
        for q, i in (("10", 0), ("50", 1), ("90", 2)):
            put(f"{k}snrfaint{q}", sig3(L['snr_fainter_10_50_90'][i]) if L['snr_fainter_10_50_90'][i] >= 100 else f"{L['snr_fainter_10_50_90'][i]:.1f}",
                src, name + ".lensed.snr_fainter_10_50_90")
            put(f"{k}snrloud{q}", sig3(L['snr_louder_10_50_90'][i]) if L['snr_louder_10_50_90'][i] >= 100 else f"{L['snr_louder_10_50_90'][i]:.1f}",
                src, name + ".lensed.snr_louder_10_50_90")
            put(f"{k}delay{q}", sig3(L["delay_days_10_50_90"][i]), src, name + ".lensed.delay_days_10_50_90")
        put(k + "mu1", f"{L['abs_magnification_image1_10_50_90'][1]:.0f}", src, name + ".lensed.abs_magnification_image1_10_50_90[1]")
        put(k + "mu2", f"{L['abs_magnification_image2_10_50_90'][1]:.0f}", src, name + ".lensed.abs_magnification_image2_10_50_90[1]")
        n = L["n_images"]
        for m in ("3", "5"):
            put(f"{k}nimg{m}", f"{100 * n.get(m, 0) / sum(n.values()):.0f}", src, name + f".lensed.n_images[{m}] / systems")
        put(k + "typeIII", pct(L["halo"]["pairs_with_a_type_III_image_fraction"]), src, name + ".lensed.halo.pairs_with_a_type_III_image_fraction")
        if "halo" in L and short == "NFW":
            put("pop.NFW.m200med", sci(L["halo"]["m200_msun_5_50_95"][1]), src, name + ".lensed.halo.m200_msun_5_50_95[1]")
        gm = load(res / "ET3_NFW" / "generation_meta_nfw_v3.json") if short == "NFW" else None
        if gm is not None:
            gsrc = "ET3_NFW/generation_meta_nfw_v3.json"
            rej = gm["lens_draws_rejected_by_cut"]
            total = sum(rej.values()) + gm["n_accepted"]
            put("pop.NFW.draws", thousands(total), gsrc, "sum of lens_draws_rejected_by_cut + n_accepted")
            put("pop.NFW.rejfraction", f"{100 * sum(rej.values()) / total:.0f}", gsrc, "sum of lens_draws_rejected_by_cut / draws, percent")
            for kk, field in (("rejtheta", "einstein_radius_below_min"), ("rejcrit", "critical_curves_not_resolved"), ("rejshort", "delay_below_min"),
                              ("rejlong", "delay_above_max"), ("rejsnr", "snr_below_threshold")):
                put(f"pop.NFW.{kk}", thousands(rej[field]), gsrc, f"lens_draws_rejected_by_cut.{field}")
            put("pop.NFW.maxtries", gm["max_tries"], gsrc, "max_tries")
            put("pop.NFW.nsources", thousands(gm["n_sources"]), gsrc, "n_sources")
        if short == "NFW" and "ET" in p:
            put("pop.NFW.snrratio", f"{L['snr_fainter_10_50_90'][1] / p['ET']['evaluation']['lensed']['snr_fainter_10_50_90'][1]:.0f}", src,
                "ET_NFW.lensed.snr_fainter_10_50_90[1] / ET.evaluation.lensed.snr_fainter_10_50_90[1]")
        if "amplitude_factor_10_50_90" in L:
            for q, i in (("10", 0), ("50", 1), ("90", 2)):
                put(f"{k}factor{q}", f"{L['amplitude_factor_10_50_90'][i]:.2f}", src, name + ".lensed.amplitude_factor_10_50_90")


def sign_correction(res: Path):
    """Efficiencies before and after the correction of the type-II sign (export_results.py, Addendum 16)."""
    changes, networks = [], set()
    for name in ("ET", "O4"):
        sub = SETS[name][0]
        j = load(res / sub / "sign_correction_effect.json")
        if j is None:
            continue
        src = f"{sub}/sign_correction_effect.json"
        for tag, rows in j.items():
            td = "td" if tag.endswith("_tdc") else ""
            base = tag[:-4] if td else tag
            if base not in TAGS:
                continue
            for n, f in FPP.items():
                if f not in rows:
                    continue
                assert rows[f]["threshold_unchanged"], (name, tag, f)
                b, a = rows[f]["efficiency_before"], rows[f]["efficiency_after"]
                changes.append(100 * (a - b))
                networks.add((name, base))
                if n == "3":
                    put(f"sign.{name}.{TAGS[base]}.{td}before3", pct(b), src, f"{tag}[{f}].efficiency_before")
                    put(f"sign.{name}.{TAGS[base]}.{td}after3", pct(a), src, f"{tag}[{f}].efficiency_after")
    if changes:
        put("sign.maxabs", f"{max(abs(c) for c in changes):.1f}", "ET3/ and O4/sign_correction_effect.json",
            "largest |efficiency_after - efficiency_before| over the networks and operating points, percentage points")
        put("sign.n", len(changes), "ET3/ and O4/sign_correction_effect.json", "number of comparisons")
        put("sign.nnets", len(networks), "ET3/ and O4/sign_correction_effect.json", "number of networks compared")
        put("sign.nnetsO4", sum(1 for n_, _ in networks if n_ == "O4"), "O4/sign_correction_effect.json", "number of O4 networks compared")
        put("sign.mean", f"{sum(changes) / len(changes):+.1f}".replace("-", "$-$").replace("+", "$+$"), "ET3/ and O4/sign_correction_effect.json",
            "mean of efficiency_after - efficiency_before, percentage points")


def first_networks(res: Path):
    """Efficiency of the first ET networks (results_uu/ET: trained before the development catalog was regenerated,
    scored on the evaluation catalog before the sign correction); compared with sign.ET.*.before3 of the retrained ones."""
    for tag, short in (("pi", "pi"), ("pi_s43", "pi43")):
        j = load(res / "ET" / f"{tag}.json")
        if j is not None:
            put(f"first.ET.{short}.eff3", pct(j["operating_points"]["0.001"]["efficiency"]), f"ET/{tag}.json", "operating_points[0.001].efficiency")


def checks(res: Path):
    """Earth-rotation check (checks/antenna_rotation_check.py); quantiles are 5 %, 50 %, 95 %, 99 %, max."""
    for cfg in ("ET", "O4"):
        j = load(res / "checks" / f"antenna_rotation_{cfg}.json")
        if j is None:
            continue
        src = f"checks/antenna_rotation_{cfg}.json"
        put(f"rot.{cfg}.n", thousands(j["events"]), src, "events")
        if cfg == "ET":
            put("rot.ET.snrmax", f"{100 * j['abs_snr_ratio_minus_1'][4]:.2f}", src, "abs_snr_ratio_minus_1[4] (maximum), percent")
            put("rot.ET.snrmed", f"{100 * j['abs_snr_ratio_minus_1'][1]:.2f}", src, "abs_snr_ratio_minus_1[1] (median), percent")
        else:
            put("rot.O4.snrmax", sci(100 * j["abs_snr_ratio_minus_1"][4], 0), src, "abs_snr_ratio_minus_1[4] (maximum), percent")
        put(f"rot.{cfg}.mismatchmax", sci(j["mismatch"][4], 0), src, "mismatch[4] (maximum)")


# ------------------------------------------------------------------ selection function, background, training, staged search
def selection(res: Path):
    for name, (sub, _) in SETS.items():
        p = res / sub / "pi_selection.csv"
        if not p.exists():
            continue
        rows = [r for r in csv.DictReader(p.open()) if r["target_fpp"] == "0.001"]
        src = f"{sub}/pi_selection.csv"
        for var, short in (("rho_min", "snr"), ("delay_days", "delay"), ("mtot_det", "mtot"), ("sidereal_offset", "sid")):
            for stat, td in (("logit", ""), ("logit_td", "td")):
                g = [r for r in rows if r["kind"] == "1d" and r["variable"] == var and r["statistic"] == stat]
                for i, r in enumerate(g):
                    k = f"{name}.sel.{short}{td}.{i + 1}."
                    put(k + "eff", f"{100 * float(r['efficiency']):.0f}", src, f"{var}, {stat}, bin {i + 1} of {len(g)}: efficiency")
                    if not td:
                        for edge in ("x_lo", "x_hi"):
                            v = float(r[edge])
                            put(k + edge[2:], "" if v in (float("inf"), float("-inf")) else sig(v, 2), src, f"{var} bin {i + 1}: {edge}")
        for var, short in (("n_images", "nimg"), ("image_types", "types")):
            for stat, td in (("logit", ""), ("logit_td", "td")):
                for r in rows:
                    if r["kind"] == "category" and r["variable"] == var and r["statistic"] == stat:
                        put(f"{name}.sel.{short}{td}.{r['label']}", f"{100 * float(r['efficiency']):.0f}", src, f"{var} = {r['label']}, {stat}: efficiency")
        for stat, td in (("logit", ""), ("logit_td", "td")):       # delays near and far from a whole number of sidereal days
            g = [r for r in rows if r["kind"] == "1d" and r["variable"] == "sidereal_offset" and r["statistic"] == stat]
            for label, keep in (("near", lambda r: float(r["x_hi"]) <= 0.05 + 1e-9), ("far", lambda r: float(r["x_lo"]) >= 0.3 - 1e-9)):
                sel = [r for r in g if keep(r)]
                if sel:
                    put(f"{name}.sel.sid{td}.{label}", f"{100 * sum(int(r['detected']) for r in sel) / sum(int(r['n']) for r in sel):.0f}", src,
                        f"sidereal_offset, {stat}, bins with offset {'<= 0.05' if label == 'near' else '>= 0.3'} d: detected / n")
        ci_ = lambda r: f"[{100 * float(r['ci_low']):.0f}, {100 * float(r['ci_high']):.0f}]"
        g = [r for r in rows if r["variable"] == "rho_min x sidereal_offset" and r["statistic"] == "logit"]   # Addendum 17
        for i, x in enumerate(sorted({float(r["x_lo"]) for r in g})):
            for r in g:
                if float(r["x_lo"]) == x and float(r["y_lo"]) in (0.0, 0.3):
                    label = "near" if float(r["y_lo"]) == 0.0 else "far"
                    put(f"{name}.sel.sidq.{i + 1}.{label}", f"{100 * float(r['efficiency']):.0f}", src,
                        f"rho_min quartile {i + 1} x sidereal_offset {r['y_lo']} to {r['y_hi']} d: efficiency")
                    put(f"{name}.sel.sidq.{i + 1}.{label}ci", ci_(r), src, "the same: Wilson 95 % interval")
                    put(f"{name}.sel.sidq.{i + 1}.{label}n", r["n"], src, "the same: number of pairs")
        for r in rows:
            if r["kind"] == "category" and r["variable"] == "has_type_III" and r["statistic"] == "logit":
                put(f"{name}.sel.typeIII.{r['label']}", f"{100 * float(r['efficiency']):.0f}", src, f"has_type_III = {r['label']}: efficiency")
                put(f"{name}.sel.typeIII.{r['label']}ci", ci_(r), src, "the same: Wilson 95 % interval")
                put(f"{name}.sel.typeIII.{r['label']}n", r["n"], src, "the same: number of pairs")
        for var2, short2, edge2 in (("mtot_det", "snrmass", "massedge"), ("delay_days", "snrdelay", "delayedge")):
            g = [r for r in rows if r["variable"] == f"rho_min x {var2}" and r["statistic"] == "logit"]
            xs, ys = sorted({float(r["x_lo"]) for r in g}), sorted({float(r["y_lo"]) for r in g})
            for r in g:
                i, j = xs.index(float(r["x_lo"])) + 1, ys.index(float(r["y_lo"])) + 1
                put(f"{name}.sel.{short2}.{i}.{j}", f"{100 * float(r['efficiency']):.0f}", src,
                    f"rho_min bin {i} of {len(xs)} x {var2} bin {j} of {len(ys)}: efficiency")
                if i == 1:
                    for edge in ("y_lo", "y_hi"):
                        v = float(r[edge])
                        put(f"{name}.sel.{edge2}.{j}.{edge[2:]}", "" if v in (float("inf"), float("-inf")) else sig(v, 2) if v < 10 else f"{v:.0f}",
                            src, f"{var2} bin {j}: {edge}")
                if j == 1 and var2 == "mtot_det":
                    for edge in ("x_lo", "x_hi"):
                        v = float(r[edge])
                        put(f"{name}.sel.snredge.{i}.{edge[2:]}", "" if v in (float("inf"), float("-inf")) else f"{v:.0f}", src, f"rho_min bin {i}: {edge}")


def background(res: Path):
    for name in ("ET", "O4"):
        sub = SETS[name][0]
        p = res / sub / "pi_background_anatomy.csv"
        if not p.exists():
            continue
        every = list(csv.DictReader(p.open()))
        rows = [r for r in every if r["table"] == "mass_similarity"]
        src = f"{sub}/pi_background_anatomy.csv"
        grid = [r for r in every if r["table"] == "mass_grid"]
        diag = [r for r in grid if r["x_lo"] == r["y_lo"]]
        put(f"{name}.bg.diag.sharefp", f"{100 * sum(int(r['above_0.001']) for r in diag) / sum(int(r['above_0.001']) for r in grid):.0f}", src,
            "mass_grid: share of the pairs above_0.001 whose two events lie in the same total-mass bin")
        put(f"{name}.bg.diag.sharepairs", f"{100 * sum(int(r['pairs']) for r in diag) / sum(int(r['pairs']) for r in grid):.0f}", src,
            "mass_grid: share of all pairs whose two events lie in the same total-mass bin")
        for j, r in enumerate(diag):
            put(f"{name}.bg.diag.{j + 1}.fpp3", sig(100 * int(r["above_0.001"]) / int(r["pairs"]), 2), src,
                f"mass_grid, both events with total mass {r['x_lo']} to {r['x_hi']}: above_0.001 / pairs, percent")
        sg = [r for r in every if r["table"] == "snr_grid"]
        lo, hi = min(float(r["x_lo"]) for r in sg), max(float(r["x_lo"]) for r in sg)
        for label, edge in (("low", lo), ("high", hi)):
            r = [r for r in sg if float(r["x_lo"]) == edge and float(r["y_lo"]) == edge][0]
            put(f"{name}.bg.snr.{label}", sig(100 * int(r["above_0.001"]) / int(r["pairs"]), 2), src,
                f"snr_grid, both events in the {label}est fifth of S/N: above_0.001 / pairs, percent")
        for i, r in enumerate(rows):
            for n, f in (("2", "0.01"), ("3", "0.001")):
                frac = int(r[f"above_{f}"]) / int(r["pairs"])
                put(f"{name}.bg.{i + 1}.frac{n}", sig(100 * frac, 2) if frac > 0 else "0", src,
                    f"mass_similarity bin {i + 1} ({r['x_lo']} to {r['x_hi']}): above_{f} / pairs, percent")
        tot = sum(int(r["pairs"]) for r in rows)
        r0 = rows[0]
        put(f"{name}.bg.1.ratio3", f"{int(r0['above_0.001']) / int(r0['pairs']) / 0.001:.0f}", src,
            "mass_similarity bin 1: (above_0.001 / pairs) / 0.001")
        for n, f in (("2", "0.01"), ("3", "0.001")):
            above = sum(int(r[f"above_{f}"]) for r in rows)
            cum = 0
            for i, r in enumerate(rows):        # share of the passing pairs with |dlnMc| below the upper edge of bin i
                cum += int(r[f"above_{f}"])
                put(f"{name}.bg.{i + 1}.share{n}", f"{100 * cum / above:.0f}", src, f"mass_similarity bins 1..{i + 1}: cumulative share of the pairs above_{f}")
            cumn = 0
            if n == "2":
                for i, r in enumerate(rows):
                    cumn += int(r["pairs"])
                    put(f"{name}.bg.{i + 1}.pairshare", sig(100 * cumn / tot, 2), src, f"mass_similarity bins 1..{i + 1}: cumulative share of all pairs")


def chirp_mass_window(res: Path):
    """Thresholds among pairs of unlensed events of similar chirp mass (chirp_mass_window.py, Addendum 20)."""
    names = {"0.02": "02", "0.05": "05", "0.1": "10", "0.2": "20"}
    for name in ("ET", "O4"):
        sub = SETS[name][0]
        for td, sfx in (("", ""), ("td", "_tdc")):
            per = {}
            for tag in SEEDS + ["pi_mean"]:
                p = res / sub / f"{tag}{sfx}_mchirp_window.csv"
                if not p.exists():
                    continue
                src = f"{sub}/{tag}{sfx}_mchirp_window.csv"
                for r in csv.DictReader(p.open()):
                    n = {"0.01": "2", "0.001": "3"}[f"{float(r['target_fpp']):g}"]
                    if r["window"] == "inf":
                        # no restriction: must reproduce the analysis of all pairs
                        ref = VALUES.get(f"{name}.{TAGS[tag]}.{td}eff{n}")
                        assert ref is None or ref["value"] == pct(float(r["efficiency"])), (name, tag, td, n, ref, r["efficiency"])
                        continue
                    w = names[f"{float(r['window']):g}"]
                    k = f"{name}.mcw.{w}."
                    put(f"{k}{TAGS[tag]}.{td}eff{n}", pct(float(r["efficiency"])), src, f"window {r['window']}, target {r['target_fpp']}: efficiency")
                    if tag == "pi":
                        put(f"{k}{td}fpp{n}", sci(float(r["achieved_fpp_in_window"])), src, "achieved_fpp_in_window (final-evaluation pairs inside the window)")
                        put(f"{k}{td}ncal{n}", thousands(int(r["calibration_pairs_above"])), src, "calibration_pairs_above")
                        if not td and n == "3":
                            put(f"{k}share", f"{100 * float(r['fraction_of_calibration_pairs']):.1f}", src, "fraction_of_calibration_pairs, percent")
                            put(f"{k}ncalpairs", thousands(int(r["calibration_pairs_in_window"])), src, "calibration_pairs_in_window")
                    if tag in SEEDS:
                        per.setdefault((w, n), []).append(float(r["efficiency"]))
            for (w, n), e in per.items():
                if len(e) == len(SEEDS):
                    src = f"{sub}/<tag>{sfx}_mchirp_window.csv, tags " + ", ".join(SEEDS)
                    put(f"{name}.mcw.{w}.{td}mean{n}", pct(sum(e) / len(e)), src, "mean over the four trainings of the efficiency")
                    put(f"{name}.mcw.{w}.{td}min{n}", pct(min(e)), src, "minimum over the four trainings")
                    put(f"{name}.mcw.{w}.{td}max{n}", pct(max(e)), src, "maximum over the four trainings")


def means_of_trainings(res: Path):
    """Means of the logits of the trainings of a network on the common set of pairs (Addendum 21)."""
    short = {"pi_mean": "pi", "early_mean": "early", "pi3A_mean": "piA"}
    for name in ("ET", "O4"):
        sub = SETS[name][0]
        boot = load(res / sub / "threshold_bootstrap_uu_cal_means.json")
        if boot is None:
            continue
        src = f"{sub}/threshold_bootstrap_uu_cal_means.json"
        for model, o in boot["models"].items():
            base, td = (model[:-4], "td") if model.endswith("_tdc") else (model, "")
            k = f"{name}.mm.{short[base]}.{td}"
            for n, f in FPP.items():
                if f in o:
                    put(f"{k}eff{n}", pct(o[f]["efficiency"]), src, f"models.{model}[{f}].efficiency")
                    put(f"{k}ci{n}", ci(o[f]["efficiency_ci_with_threshold"]), src, f"models.{model}[{f}].efficiency_ci_with_threshold")
        for pair, o in boot["pairs"].items():
            a, b = pair.split("-")
            ba, td = (a[:-4], "td") if a.endswith("_tdc") else (a, "")
            bb = b[:-4] if b.endswith("_tdc") else b
            k = f"{name}.mm.{short[ba]}-{short[bb]}.{td}"
            for n, f in FPP.items():
                if f in o:
                    put(f"{k}{n}", signed(o[f]["difference"]), src, f"pairs.{pair}[{f}].difference")
                    put(f"{k}ci{n}", signed_ci(o[f]["ci_with_threshold"]), src, f"pairs.{pair}[{f}].ci_with_threshold")


def mass_conditional(res: Path):
    """Thresholds set per range of total mass (background_anatomy.py, Addendum 17)."""
    for name in ("ET", "O4"):
        sub = SETS[name][0]
        p = res / sub / "pi_mass_conditional.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(p.open()))
        src = f"{sub}/pi_mass_conditional.csv"
        put(f"{name}.mc.n", len(rows), src, "number of ranges of total mass")
        put(f"{name}.mc.calpairs", thousands(min(int(r["calibration_pairs"]) for r in rows)), src, "smallest calibration_pairs of a range")
        glob, cond, fpp, enough = [], [], [], []
        for i, r in enumerate(rows):
            n = int(r["evaluation_lensed_pairs"])
            k = f"{name}.mc.{i + 1}."
            for edge in ("mtot_lo", "mtot_hi"):
                x = float(r[edge])
                put(k + edge[5:], "" if x in (0.0, float("inf")) else f"{x:.0f}", src, edge)
            put(k + "nlensed", thousands(n), src, "evaluation_lensed_pairs")
            g, c = int(r["lensed_above_global_0.001"]) / n, int(r["lensed_above_0.001"]) / n
            f = int(r["evaluation_pairs_above_global_0.001"]) / int(r["evaluation_pairs"])
            put(k + "effglob3", f"{100 * g:.0f}", src, "lensed_above_global_0.001 / evaluation_lensed_pairs")
            put(k + "effcond3", f"{100 * c:.0f}", src, "lensed_above_0.001 / evaluation_lensed_pairs")
            put(k + "fppglob3", sci(f), src, "evaluation_pairs_above_global_0.001 / evaluation_pairs")
            put(k + "fppcond3", sci(int(r["evaluation_pairs_above_0.001"]) / int(r["evaluation_pairs"])), src, "evaluation_pairs_above_0.001 / evaluation_pairs")
            if n >= 100:            # ranges with enough lensed pairs for the summary below
                glob.append(g); cond.append(c)
            fpp.append(f)
        put(f"{name}.mc.effglobmin3", f"{100 * min(glob):.0f}", src, "smallest efficiency at the threshold of the whole background, ranges with at least 100 lensed pairs")
        put(f"{name}.mc.effglobmax3", f"{100 * max(glob):.0f}", src, "largest of the same")
        put(f"{name}.mc.effcondmin3", f"{100 * min(cond):.0f}", src, "smallest efficiency at the threshold of the range, ranges with at least 100 lensed pairs")
        put(f"{name}.mc.effcondmax3", f"{100 * max(cond):.0f}", src, "largest of the same")
        put(f"{name}.mc.fppratiomin3", sig(min(fpp) / 1e-3, 2), src, "smallest (evaluation_pairs_above_global_0.001 / evaluation_pairs) / 1e-3")
        put(f"{name}.mc.fppratiomax3", sig(max(fpp) / 1e-3, 2), src, "largest of the same")
        tot_l, tot_c = sum(int(r["evaluation_lensed_pairs"]) for r in rows), sum(int(r["lensed_above_0.001"]) for r in rows)
        put(f"{name}.mc.effcondall3", f"{100 * tot_c / tot_l:.0f}", src, "sum of lensed_above_0.001 / sum of evaluation_lensed_pairs")


def table_mass():
    """Efficiency by range of total mass at the threshold of the whole background and at the threshold of the range."""
    lines = []
    for name in ("ET", "O4"):
        if f"{name}.mc.n" not in VALUES:
            return None
        lines.append(f"\\multicolumn{{5}}{{c}}{{{name}}} \\\\")
        lines.append("\\hline")
        for i in range(1, int(v(f"{name}.mc.n")) + 1):
            k = f"{name}.mc.{i}."
            lo, hi = v(k + "lo"), v(k + "hi")
            rng = f"below {hi}" if not lo else f"above {lo}" if not hi else f"{lo}--{hi}"
            lines.append(f"{rng} & {v(k + 'nlensed')} & ${v(k + 'fppglob3')}$ & {v(k + 'effglob3')} & {v(k + 'effcond3')} \\\\")
        if name == "ET":
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


def table_mchirp():
    """Efficiency at P_f = 1e-3 among pairs of unlensed events whose chirp masses agree within a window (Addendum 20)."""
    if "ET.mcw.10.pi.eff3" not in VALUES or "O4.mcw.10.pi.eff3" not in VALUES:
        return None
    end = " \\\\"
    lines = []
    for td, head in (("", "Network alone"), ("td", "With the time delay")):
        lines.append(f"\\multicolumn{{7}}{{c}}{{{head}}}" + end)
        lines.append("\\hline")
        for w, label in (("02", "2\\%"), ("05", "5\\%"), ("10", "10\\%"), ("20", "20\\%")):
            cells = []
            for name in ("ET", "O4"):
                k = f"{name}.mcw.{w}."
                cells += [v(k + "share"), v(f"{k}pi.{td}eff3"), f"{v(f'{k}{td}mean3')} ({v(f'{k}{td}min3')}--{v(f'{k}{td}max3')})"]
            lines.append(f"{label} & " + " & ".join(cells) + end)
        cells = []
        for name in ("ET", "O4"):
            cells += ["100", v(f"{name}.pi.{td}eff3"), f"{v(f'{name}.seeds.{td}mean3')} ({v(f'{name}.seeds.{td}min3')}--{v(f'{name}.seeds.{td}max3')})"]
        lines.append("all pairs & " + " & ".join(cells) + end)
        if not td:
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


def table_means():
    """Single trainings (mean over the trainings) and the mean of the logits of the trainings, common set, P_f = 1e-3 (Addendum 21)."""
    if "ET.mm.pi.eff3" not in VALUES or "O4.mm.pi.eff3" not in VALUES:
        return None
    end = " \\\\"
    lines = []
    for td, head in (("", "Network alone"), ("td", "With the time delay")):
        lines.append(f"\\multicolumn{{7}}{{c}}{{{head}}}" + end)
        lines.append("\\hline")
        for label, short in (("PI-ResNet", "pi"), ("Early fusion", "early"), ("Stream A only", "piA")):
            cells = []
            for name in ("ET", "O4"):
                if f"{name}.mm.{short}.{td}eff3" in VALUES:
                    cells += [v(f"{name}.ms.{short}.{td}n"), v(f"{name}.ms.{short}.{td}mean3"), f"{v(f'{name}.mm.{short}.{td}eff3')} {v(f'{name}.mm.{short}.{td}ci3')}"]
                else:
                    n = v(f"{name}.ms.{short}.{td}n", "1")
                    single = v(f"{name}.ms.{short}.{td}mean3") if n != "1" else v(f"{name}.m.{short}.{td}eff3")
                    cells += [n, single, "\\nodata"]
            lines.append(f"{label} & " + " & ".join(cells) + end)
        for label, pr in (("PI-ResNet $-$ early fusion", "pi-early"), ("PI-ResNet $-$ stream A only", "pi-piA")):
            cells = []
            for name in ("ET", "O4"):
                if f"{name}.mm.{pr}.{td}3" in VALUES:
                    single = float(v(f"{name}.ms.{pr}.{td}3"))
                    cells += ["", f"${'+' if single >= 0 else '-'}${abs(single):.1f}", f"{v(f'{name}.mm.{pr}.{td}3')} {v(f'{name}.mm.{pr}.{td}ci3')}"]
                else:
                    cells += ["", "\\nodata", "\\nodata"]
            lines.append(f"{label} & " + " & ".join(cells) + end)
        if not td:
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


def training(res: Path):
    for name in ("ET", "O4"):
        sub = SETS[name][0]
        d = res / sub / "training"
        if not d.is_dir():
            continue
        for run in sorted(p.name[:-len("_history.csv")] for p in d.glob("*_history.csv")):
            variant, seed = run.rsplit("_seed", 1)
            tag = variant if seed == "42" else f"{variant}_s{seed}"
            if tag not in TAGS:
                continue
            h = list(csv.DictReader((d / f"{run}_history.csv").open()))
            best = max(h, key=lambda r: float(r["val_auc"]))
            k, src = f"{name}.train.{TAGS[tag]}.", f"{sub}/training/{run}_history.csv"
            put(k + "beststep", thousands(int(best["step"])), src, "step of the highest val_auc")
            put(k + "bestauc", f"{float(best['val_auc']):.4f}", src, "highest val_auc")
            put(k + "laststep", thousands(int(h[-1]["step"])), src, "last step")
            half = [r for r in h if int(r["step"]) * 2 == int(h[-1]["step"])]
            if half:
                put(k + "halfauc", f"{float(half[0]['val_auc']):.4f}", src, "val_auc at half the steps")
            put(k + "hours", f"{float(h[-1]['minutes']) / 60:.1f}", src, "minutes of the last step / 60")


def staged(res: Path):
    p = STAGED_CSV or HERE / "cost_model" / "staged_search_fixed_efficiency.csv"
    inp = json.loads((HERE / "cost_model" / "cost_model_inputs.json").read_text())["staged_search"]
    src0 = "cost_model/cost_model_inputs.json"
    put("cost.poeff", f"{100 * inp['po2_efficiency']:.0f}", src0, "staged_search.po2_efficiency")
    put("cost.pofpp", sci(inp["po2_fpp"], 0), src0, "staged_search.po2_fpp")
    for x in (0.90, 0.99):           # the overall efficiency that searches B and C must reach
        put(f"cost.xe{100 * x:.0f}", f"{100 * x * inp['po2_efficiency']:.1f}", src0, f"{x:g} x staged_search.po2_efficiency, percent")
    put("cost.pe", f"{inp['pe_per_event_s'] / 3600:g}", src0, "staged_search.pe_per_event_s / 3600")
    put("cost.jpe", f"{inp['joint_pe_per_pair_s'] / 3600:g}", src0, "staged_search.joint_pe_per_pair_s / 3600")
    put("cost.cevent", f"{inp['pi_resnet_event_cpu_s']:.3f}", src0, "staged_search.pi_resnet_event_cpu_s")
    put("cost.chead", sci(inp["pi_resnet_pair_cpu_s"]), src0, "staged_search.pi_resnet_pair_cpu_s")
    put("cost.pehighfactor", f"{inp['pe_cost_sensitivity_factor']:g}", src0, "staged_search.pe_cost_sensitivity_factor")
    put("cost.pehigh", f"{inp['pe_cost_sensitivity_factor'] * inp['pe_per_event_s'] / 3600:g}", src0, "pe_cost_sensitivity_factor x pe_per_event_s / 3600")
    # the measurements behind these two inputs, and the other timings quoted in the text
    cpu = json.loads((res / "bench" / "bench_cpu_1thread.json").read_text())
    gpu = json.loads((res / "bench" / "bench_gpu_fp32_RTX5000Ada.json").read_text())      # fp32, as the scores; the bf16 timings are kept next to it
    sc, sg = "bench/bench_cpu_1thread.json", "bench/bench_gpu_fp32_RTX5000Ada.json"
    assert gpu["precision"] == "fp32"
    assert cpu["threads"] == 1 and abs(cpu["pi_s_per_event_encoding"] / inp["pi_resnet_event_cpu_s"] - 1) < 1e-3 \
        and abs(cpu["pi_s_per_pair_head"] / inp["pi_resnet_pair_cpu_s"] - 1) < 1e-3, "cost-model inputs differ from the benchmark"
    n, pairs, year = 1e5, 1e5 * (1e5 - 1) / 2, 365.25 * 86400
    cat = lambda b: n * b["pi_s_per_event_encoding"] + pairs * b["pi_s_per_pair_head"]
    assert abs(cat(cpu) / cpu["pi_catalogue_s_N100000"] - 1) < 1e-9
    put("cost.gpu.cevent", sci(gpu["pi_s_per_event_encoding"]), sg, "pi_s_per_event_encoding")
    put("cost.gpu.chead", sci(gpu["pi_s_per_pair_head"]), sg, "pi_s_per_pair_head")
    put("cost.cat.cpudays", f"{cat(cpu) / 86400:.1f}", sc, "(1e5 pi_s_per_event_encoding + 1e5 (1e5 - 1) / 2 pi_s_per_pair_head) / 86400")
    put("cost.cat.gpuminutes", f"{cat(gpu) / 60:.0f}", sg, "the same sum / 60")
    put("cost.newevent", f"{cpu['pi_s_per_event_encoding'] + n * cpu['pi_s_per_pair_head']:.1f}", sc,
        "pi_s_per_event_encoding + 1e5 pi_s_per_pair_head, seconds")
    for tag in ("early", "cqt"):
        put(f"cost.{tag}.cpair", sig(cpu[f"{tag}_s_per_pair_full"], 2), sc, f"{tag}_s_per_pair_full, seconds for one order of a pair")
        put(f"cost.{tag}.cpuyears", f"{pairs * cpu[f'{tag}_s_per_pair_full'] / year:.0f}", sc,
            f"1e5 (1e5 - 1) / 2 {tag}_s_per_pair_full / (365.25 days), one order")
    for tag, key in (("pi", "pi"), ("early", "early"), ("cqt", "cqt")):
        assert cpu[f"{tag}_parameters"] == gpu[f"{tag}_parameters"]
        put(f"net.{key}.params", f"{cpu[f'{tag}_parameters'] / 1e6:.1f}", sc, f"{tag}_parameters / 1e6")
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    src = "cost_model/staged_search_fixed_efficiency.csv"
    cats = {"O4-like year": "O4", "O5-like year": "O5", "ET year": "ET"}
    def fmt(v):                                   # two significant figures, with trailing zeros
        x = float(v)
        if x >= 100:
            return f"{float(f'{x:.2g}'):,.0f}".replace(",", "{,}")
        if x <= 0:
            return "0"
        return f"{x:.{max(0, 1 - int(math.floor(math.log10(x))))}f}"
    ratio = lambda v: fmt(v)
    cell = lambda r: (cats[r["catalog"]], {"0.1": "a", "1.0": "b", "10.0": "c"}[r["po2_cost_per_pair_s"]],
                      {"0.9": "90", "0.95": "95", "0.99": "99"}[r["x_fraction_of_po2_pairs_required"]], r["kept_fraction_rule"][:3])
    groups = {}
    for r in rows:
        groups.setdefault(cell(r), []).append(r)
    put("cost.nseeds", len({r["pi_resnet_run"] for r in rows}), src, "number of PI-ResNet runs tabulated")
    for (c, cb, x, rule), g in groups.items():       # range over the training seeds
        k = f"cost.{c}.{cb}.{x}.{rule}."
        for field, name in (("A_over_C_independent_fp", "ACind"), ("A_over_C_correlated_fp", "ACcor")):
            vals = [float(r[field]) for r in g]
            put(k + name + "seedmin", ratio(min(vals)), src, f"minimum of {field} over the runs")
            put(k + name + "seedmax", ratio(max(vals)), src, f"maximum of {field} over the runs")
        vals = [100 * float(r["pi_resnet_fpp_at_k"]) for r in g]
        put(k + "pPseedmin", sig(min(vals), 2), src, "minimum of pi_resnet_fpp_at_k over the runs, percent")
        put(k + "pPseedmax", sig(max(vals), 2), src, "maximum of pi_resnet_fpp_at_k over the runs, percent")
    for r in rows:
        if r["pi_resnet_run"] != "pi":
            continue
        c, cb, x, rule = cell(r)
        k = f"cost.{c}.{cb}.{x}.{rule}."
        put(k + "A", fmt(r["A_cpu_years"]), src, "A_cpu_years")
        put(k + "B", fmt(r["B_cpu_years"]), src, "B_cpu_years")
        put(k + "Cind", fmt(r["C_cpu_years_independent_fp"]), src, "C_cpu_years_independent_fp")
        put(k + "Ccor", fmt(r["C_cpu_years_correlated_fp"]), src, "C_cpu_years_correlated_fp")
        put(k + "ACind", ratio(r["A_over_C_independent_fp"]), src, "A_over_C_independent_fp")
        put(k + "ACcor", ratio(r["A_over_C_correlated_fp"]), src, "A_over_C_correlated_fp")
        put(k + "k", f"{100 * float(r['pi_resnet_kept_fraction_k']):.1f}", src, "pi_resnet_kept_fraction_k")
        put(k + "pP", sig(100 * float(r["pi_resnet_fpp_at_k"]), 2), src, "pi_resnet_fpp_at_k, percent")
        put(k + "pB", sci(float(r["B_pi_td_fpp"]), 1), src, "B_pi_td_fpp")
        if "pi_resnet_td_fpp_at_k" in r:
            put(k + "pPtd", sig(100 * float(r["pi_resnet_td_fpp_at_k"]), 2), src, "pi_resnet_td_fpp_at_k, percent")
            put(k + "ACtdind", ratio(r["A_over_Ctd_independent_fp"]), src, "A_over_Ctd_independent_fp")
            put(k + "ACtdcor", ratio(r["A_over_Ctd_correlated_fp"]), src, "A_over_Ctd_correlated_fp")
            put(k + "AChighind", ratio(r["A_over_C_independent_fp_pe_high"]), src, "A_over_C_independent_fp_pe_high")
            put(k + "AChighcor", ratio(r["A_over_C_correlated_fp_pe_high"]), src, "A_over_C_correlated_fp_pe_high")
            A = float(r["A_cpu_years"])
            put(k + "Ape", fmt(r["A_pe_cpu_years"]), src, "A_pe_cpu_years")
            put(k + "Apo", fmt(r["A_po2_cpu_years"]), src, "A_po2_cpu_years")
            put(k + "Ajpe", fmt(r["A_joint_pe_cpu_years"]), src, "A_joint_pe_cpu_years")
            put(k + "Aposhare", f"{100 * float(r['A_po2_cpu_years']) / A:.0f}", src, "A_po2_cpu_years / A_cpu_years, percent")
            put(k + "Ajpeshare", f"{100 * float(r['A_joint_pe_cpu_years']) / A:.0f}", src, "A_joint_pe_cpu_years / A_cpu_years, percent")
            put(k + "rejected", f"{100 * (1 - float(r['pi_resnet_fpp_at_k'])):.0f}", src, "1 - pi_resnet_fpp_at_k, percent")
            put(k + "savedhours", f"{(A - float(r['C_cpu_years_correlated_fp'])) * 8766:.0f}", src, "(A_cpu_years - C_cpu_years_correlated_fp) x 8766 hours")
            put(k + "Ahours", f"{A * 8766:.0f}", src, "A_cpu_years x 8766 hours")
        put(k + "effmin", f"{100 * float(r['overall_efficiency_C_min']):.1f}", src, "overall_efficiency_C_min")
        put(k + "target", f"{100 * float(r['overall_efficiency_required']):.1f}", src, "overall_efficiency_required")
        put(k + "fev", f"{100 * float(r['C_events_needing_pe_fraction']):.0f}", src, "C_events_needing_pe_fraction")
        put(k + "pe", fmt(r["single_event_pe_cpu_years"]), src, "single_event_pe_cpu_years")


# ------------------------------------------------------------------ tables
def v(key, default="\\nodata"):
    return VALUES[key]["value"] if key in VALUES else default


def table_population():
    lines = []
    def row(label, n, a, b, c):
        lines.append(f"{label} & {n} & {a} & {b} & {c} \\\\")
    for cfg in ("ET", "O4"):
        for role, short in (("development", "dev"), ("evaluation", "eval")):
            k = f"pop.{cfg}.{short}."
            if k + "nlensed" not in VALUES:
                return None
            t = lambda q: ", ".join(v(f"{k}{q}{p}") for p in ("10", "50", "90"))
            row(f"{cfg} {role}, lensed pairs", v(k + "nlensed"), t("snrfaint"), t("snrloud"), t("delay"))
            row(f"{cfg} {role}, unlensed events", v(k + "nunlensed"), t("snrunl"), "\\nodata", "\\nodata")
        if cfg == "ET":
            for short, label in (("NFW", "ET elliptical NFW, as generated"), ("NFWm", "ET elliptical NFW, S/N matched")):
                k = f"pop.{short}."
                if k + "n" in VALUES:
                    t = lambda q: ", ".join(v(f"{k}{q}{p}") for p in ("10", "50", "90"))
                    row(label, v(k + "n"), t("snrfaint"), t("snrloud"), t("delay"))
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


NET_ROWS = [("PI-ResNet", "pi"), ("Stream A only", "piA"), ("Reduced input", "red"), ("Early fusion", "early"), ("CQT--DeiT", "cqt")]


def table_results():
    """The five networks on the common set of pairs at P_f = 1e-3: AUC and efficiency of seed 42 with its interval, and the mean
    and range of the efficiency over the trainings; ET and O4; without and with the time delay."""
    lines = []
    for td, head in (("", "Network alone"), ("td", "With the time delay")):
        lines.append(f"\\multicolumn{{8}}{{c}}{{{head}}} \\\\")
        lines.append("\\hline")
        for label, short in NET_ROWS:
            cells = [v(f"ET.ms.{short}.{td}n")]
            for name in ("ET", "O4"):
                e, c = v(f"{name}.m.{short}.{td}eff3"), v(f"{name}.m.{short}.{td}ci3")
                n = v(f"{name}.ms.{short}.{td}n", "1")
                rng = f"{v(f'{name}.ms.{short}.{td}mean3')} ({v(f'{name}.ms.{short}.{td}min3')}--{v(f'{name}.ms.{short}.{td}max3')})" if n != "1" else "\\nodata"
                cells += [v(f"{name}.m.{short}.{td}auc"), f"{e} {c}" if e != "\\nodata" else e, rng]
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        if not td:
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


def table_nfw():
    """The networks scored on the elliptical-NFW set with amplitudes scaled to the S/N of the galaxy pairs (seed 42, common set):
    AUC and efficiency at P_f = 1e-3, next to the efficiency on the galaxy set."""
    lines = []
    for label, short in NET_ROWS:
        if f"NFWm.m.{short}.eff3" not in VALUES:
            continue
        lines.append(f"{label} & {v(f'NFWm.m.{short}.auc')} & {v(f'NFWm.m.{short}.eff3')} {v(f'NFWm.m.{short}.ci3')} & "
                     f"{v(f'ET.m.{short}.eff3')} {v(f'ET.m.{short}.ci3')} \\\\")
    return "\n".join(lines) + "\n" if lines else None


def table_trainings():
    """Efficiency at P_f = 1e-3 of every training of the networks that were trained more than once (common set of pairs)."""
    cols = [("ET", "pi"), ("ET", "early"), ("ET", "piA"), ("ET", "cqt"), ("O4", "pi"), ("O4", "early")]
    lines = []
    for i, seed in enumerate(("42", "43", "44", "45")):
        cells = []
        for name, group in cols:
            tags = GROUPS[group]
            cells.append(v(f"{name}.m.{TAGS[tags[i]]}.eff3") if i < len(tags) else "\\nodata")
        lines.append(f"{seed} & " + " & ".join(cells) + " \\\\")
    lines.append("\\hline")
    lines.append("Mean & " + " & ".join(v(f"{name}.ms.{group}.mean3") for name, group in cols) + " \\\\")
    return "\n".join(lines) + "\n"


def table_seeds():
    lines = []
    for name in ("ET", "O4"):
        lines.append(f"\\multicolumn{{9}}{{c}}{{{name}}} \\\\")
        lines.append("\\hline")
        for seed, short in (("42", "pi"), ("43", "pi43"), ("44", "pi44"), ("45", "pi45")):
            cells = [v(f"{name}.{short}.{td}eff{n}") for td in ("", "td") for n in "2345"]
            lines.append(f"{seed} & " + " & ".join(cells) + " \\\\")
        lines.append("Mean & " + " & ".join(v(f"{name}.seeds.{td}mean{n}") for td in ("", "td") for n in "2345") + " \\\\")
        lines.append("Interval, seed 42 & " + " & ".join(v(f"{name}.pi.{td}ci{n}") for td in ("", "td") for n in "2345") + " \\\\")
        if name == "ET":
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


def table_checks():
    rows = [("PI-ResNet (seed 42)", "pi", None), ("Common sign for the two images", "pisp", "pisp-pi"),
            ("Unlensed pairs among the training negatives", "piun", "piun-pi"), ("80,000 training steps", "pix2", "pix2-pi"),
            ("Windows displaced by up to $\\pm0.125\\,$s", "pijit", None), ("Windows displaced by up to $\\pm7.8\\,$ms", "pijitone", None),
            ("Selection on the injected waveform", "pirw", None),
            ("Selection on the S/N of the whole band", "pirw5", None)]
    lines = []
    for label, short, pair in rows:
        cells = [v(f"ET.{short}.eff{n}") for n in "234"] + [v(f"ET.{short}.tdeff3")]
        d = f"{v(f'ET.d.{pair}.3')} {v(f'ET.d.{pair}.ci3', '')}" if pair and f"ET.d.{pair}.3" in VALUES else "\\nodata"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {d} \\\\")
    return "\n".join(lines) + "\n"


def table_staged():
    """CPU-years of the three searches (seed 42; guaranteed kept fraction; C from independent to fully correlated false positives),
    and the ratio A/C for x = 0.90, for x = 0.99, and for x = 0.90 with the higher cost of single-event parameter estimation."""
    lines = []
    for c, label in (("O4", "$200$"), ("O5", "$10^{4}$"), ("ET", "$10^{5}$")):
        for cb, cost in (("a", "0.1"), ("b", "1"), ("c", "10")):
            k90, k99 = f"cost.{c}.{cb}.90.gua.", f"cost.{c}.{cb}.99.gua."
            if k90 + "A" not in VALUES or k90 + "AChighcor" not in VALUES:
                return None
            rng = lambda lo, hi: lo if lo == hi else f"{lo}--{hi}"
            lines.append(f"{label if cb == 'a' else ''} & {cost} & {v(k90 + 'A')} & {v(k90 + 'B')} & "
                         f"{rng(v(k90 + 'Cind'), v(k90 + 'Ccor'))} & {rng(v(k90 + 'ACcor'), v(k90 + 'ACind'))} & "
                         f"{rng(v(k99 + 'ACcor'), v(k99 + 'ACind'))} & {rng(v(k90 + 'AChighcor'), v(k90 + 'AChighind'))} \\\\")
        if c != "ET":
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


def example(figures: Path | None):
    info = load(figures / "fig_example.json") if figures is not None else None
    if info is None:
        return
    src = "fig_example.json (written by make_paper_figures.py from ET3/example_pair.npz)"
    put("ex.m1", f"{info['mass_1_detector_frame']:.0f}", src, "mass_1_detector_frame")
    put("ex.m2", f"{info['mass_2_detector_frame']:.0f}", src, "mass_2_detector_frame")
    put("ex.z", f"{info['source_redshift']:.1f}", src, "source_redshift")
    put("ex.delay", f"{abs(info['delay_days']):.1f}", src, "delay_days")
    for i in (1, 2):
        put(f"ex.snr{i}", f"{info['snr_net'][i - 1]:.0f}", src, f"snr_net[{i - 1}]")
        put(f"ex.snrdet{i}", f"{info['snr_detector'][i - 1]:.0f}", src, f"snr_detector[{i - 1}]")
        put(f"ex.type{i}", "I" * int(info["types"][i - 1]), src, f"types[{i - 1}]")


def md(x: str) -> str:
    """A generated value (LaTeX) as plain text for Markdown."""
    x = x.replace("$+$", "+").replace("$-$", "−").replace("{,}", ",").replace("\\nodata", "n/a").replace("\\,", " ")
    return re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", x)


def summary_markdown() -> str:
    """The main results as Markdown tables, from the same values as the manuscript."""
    g = lambda key: md(v(key))
    out = ["# Results of the v3 analysis", "",
           "This file is written by `make_paper_numbers.py` from the result files in this directory; do not edit it.",
           "Efficiencies are in percent, for the lensed pairs of the final-evaluation partition. The background is pairs of",
           "unlensed events; thresholds are set on the calibration partition. Intervals are 95 % block-bootstrap intervals",
           "that include the uncertainty of the thresholds. Directories: `ET3` (ET networks trained on `data_v3_ET3`,",
           "evaluated on `data_v3_ET2`), `O4`, `ET3_NFW` and `ET3_NFWm` (elliptical NFW lenses, as generated and with",
           "amplitudes scaled to the S/N of the galaxy pairs), `ET` and `ET_NFW` (the first ET networks, trained on",
           "`data_v3_ET`; kept for the record), `bench` (timings). `PROTOCOL_V3.md` records what was decided when.", ""]
    out += ["## PI-ResNet, four training seeds (background: all pairs of unlensed events)", ""]
    for name in ("ET", "O4"):
        out += [f"**{name}**", "", "| Seed | 1e-2 | 1e-3 | 1e-4 | 1e-5 | with time delay: 1e-2 | 1e-3 | 1e-4 | 1e-5 |", "|---|---|---|---|---|---|---|---|---|"]
        for seed, short in (("42", "pi"), ("43", "pi43"), ("44", "pi44"), ("45", "pi45")):
            out.append(f"| {seed} | " + " | ".join(g(f"{name}.{short}.{td}eff{n}") for td in ("", "td") for n in "2345") + " |")
        out.append("| mean | " + " | ".join(g(f"{name}.seeds.{td}mean{n}") for td in ("", "td") for n in "2345") + " |")
        out.append("| interval, seed 42 | " + " | ".join(g(f"{name}.pi.{td}ci{n}") for td in ("", "td") for n in "2345") + " |")
        out.append("")
    out += ["## The five networks on the common set of pairs, AUC and efficiency at P_f = 1e-3", "",
            "All networks are scored on the same pairs (calibration background: every within-block pair of calibration unlensed",
            "events). For each configuration: AUC and efficiency of the network trained with seed 42, then the mean and the range",
            "over the n trainings of the network.", ""]
    def cell(key):
        return md(VALUES[key]["value"]) if key in VALUES else "n/a"
    def spread(name, group, td):
        n = v(f"{name}.ms.{group}.{td}n", "0")
        if n in ("0", "1"):
            return f"n = {n}" if n == "1" else "n/a"
        return f"{cell(f'{name}.ms.{group}.{td}mean3')} ({cell(f'{name}.ms.{group}.{td}min3')} to {cell(f'{name}.ms.{group}.{td}max3')}), n = {n}"
    for td, head in (("", "Network alone"), ("td", "With the time delay")):
        out += [f"**{head}**", "", "| Network | ET AUC | ET, seed 42 | ET, trainings | O4 AUC | O4, seed 42 | O4, trainings |", "|---|---|---|---|---|---|---|"]
        for label, short in NET_ROWS:
            cells = []
            for name in ("ET", "O4"):
                cells += [cell(f"{name}.m.{short}.{td}auc"), f"{cell(f'{name}.m.{short}.{td}eff3')} {cell(f'{name}.m.{short}.{td}ci3')}", spread(name, short, td)]
            out.append(f"| {label.replace('--', '-')} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["## Every training, efficiency at P_f = 1e-3 on the common set of pairs (network alone)", "",
            "| Set | Network | " + " | ".join(f"seed {x}" for x in (42, 43, 44, 45)) + " |", "|---|---|---|---|---|---|"]
    for name in ("ET", "O4"):
        for label, short in NET_ROWS:
            row = [cell(f"{name}.m.{short}{sfx}.eff3") for sfx in ("", "43", "44", "45")]
            if any(c != "n/a" for c in row[1:]):
                out.append(f"| {name} | {label.replace('--', '-')} | " + " | ".join(row) + " |")
    out += ["", "## Elliptical NFW set with amplitudes scaled to the S/N of the galaxy pairs (seed 42, common set, P_f = 1e-3)", "",
            "| Network | AUC | NFW | galaxy lenses |", "|---|---|---|---|"]
    for label, short in NET_ROWS:
        if f"NFWm.m.{short}.eff3" in VALUES:
            out.append(f"| {label.replace('--', '-')} | {cell(f'NFWm.m.{short}.auc')} | {cell(f'NFWm.m.{short}.eff3')} {cell(f'NFWm.m.{short}.ci3')} | {cell(f'ET.m.{short}.eff3')} {cell(f'ET.m.{short}.ci3')} |")
    if "ET.mc.n" in VALUES:
        out += ["", "## Thresholds per range of total mass (PI-ResNet, seed 42, P_f = 1e-3; `*_mass_conditional.csv`)", "",
                "Ranges of detector-frame total mass with equal numbers of calibration unlensed events. Third column: fraction of the",
                "unrelated pairs of the range above the threshold set on all pairs. Efficiencies in percent: at the threshold set on",
                "all pairs, and at the threshold set on the unrelated pairs of the range.", "",
                "| Set | Total mass [solar masses] | Lensed pairs | Unrelated pairs above the single threshold | Efficiency, single threshold | Efficiency, threshold of the range |", "|---|---|---|---|---|---|"]
        for name in ("ET", "O4"):
            for i in range(1, int(v(f"{name}.mc.n", "0")) + 1):
                lo, hi = v(f"{name}.mc.{i}.lo", ""), v(f"{name}.mc.{i}.hi", "")
                rng_ = f"below {hi}" if not lo else f"above {lo}" if not hi else f"{lo} to {hi}"
                out.append(f"| {name} | {rng_} | {cell(f'{name}.mc.{i}.nlensed')} | {cell(f'{name}.mc.{i}.fppglob3')} | {cell(f'{name}.mc.{i}.effglob3')} | {cell(f'{name}.mc.{i}.effcond3')} |")
    if "ET.sel.sidq.1.near" in VALUES:
        out += ["", "## Efficiency against the distance of the delay from a whole number of sidereal days (PI-ResNet, seed 42, P_f = 1e-3)", "",
                "Pairs with delays above one day, in quarters of the S/N of the fainter image (1 = faintest).", "",
                "| Set | Quarter of S/N | within 0.05 d | pairs | more than 0.3 d away | pairs |", "|---|---|---|---|---|---|"]
        for name in ("ET", "O4"):
            for q in "1234":
                k = f"{name}.sel.sidq.{q}."
                if k + "near" in VALUES:
                    out.append(f"| {name} | {q} | {cell(k + 'near')} {cell(k + 'nearci')} | {cell(k + 'nearn')} | {cell(k + 'far')} {cell(k + 'farci')} | {cell(k + 'farn')} |")
    out.append("")
    if "ET.mcw.10.pi.eff3" in VALUES:
        out += ["## PI-ResNet against pairs of unlensed events of similar chirp mass (P_f = 1e-3 among these pairs)", "",
                "The background is restricted to the pairs whose detector-frame chirp masses (catalog values) differ by less than",
                "the given fraction; the threshold is set among them. Share: percent of all pairs of unlensed events inside the",
                "window. Efficiency: seed 42, then mean (range) of the four trainings (`*_mchirp_window.csv`).", "",
                "| | Chirp masses within | ET share | ET seed 42 | ET trainings | O4 share | O4 seed 42 | O4 trainings |", "|---|---|---|---|---|---|---|---|"]
        for td, head in (("", "network alone"), ("td", "with the time delay")):
            for w, label in (("02", "2 %"), ("05", "5 %"), ("10", "10 %"), ("20", "20 %")):
                cells = []
                for name in ("ET", "O4"):
                    k = f"{name}.mcw.{w}."
                    cells += [cell(k + "share"), cell(f"{k}pi.{td}eff3"), f"{cell(f'{k}{td}mean3')} ({cell(f'{k}{td}min3')} to {cell(f'{k}{td}max3')})"]
                out.append(f"| {head} | {label} | " + " | ".join(cells) + " |")
            out.append(f"| {head} | all pairs | 100 | {cell(f'ET.pi.{td}eff3')} | {cell(f'ET.seeds.{td}mean3')} ({cell(f'ET.seeds.{td}min3')} to {cell(f'ET.seeds.{td}max3')}) | 100 | "
                       f"{cell(f'O4.pi.{td}eff3')} | {cell(f'O4.seeds.{td}mean3')} ({cell(f'O4.seeds.{td}min3')} to {cell(f'O4.seeds.{td}max3')}) |")
        out.append("")
    if "ET.pimean.eff3" in VALUES:
        out += ["## Mean of the logits of the trainings of a network", "",
                "Against all pairs of unlensed events (PI-ResNet, mean of the four trainings; `pi_mean*.json`):", "",
                "| Set | 1e-2 | 1e-3 | 1e-4 | 1e-5 | with time delay: 1e-2 | 1e-3 | 1e-4 | 1e-5 |", "|---|---|---|---|---|---|---|---|---|"]
        for name in ("ET", "O4"):
            out.append(f"| {name} | " + " | ".join(f"{cell(f'{name}.pimean.{td}eff{n}')} {cell(f'{name}.pimean.{td}ci{n}')}" for td in ("", "td") for n in "2345") + " |")
        out.append("")
    if "ET.mm.pi.eff3" in VALUES:
        out += ["On the common set of pairs, P_f = 1e-3 (`threshold_bootstrap_uu_cal_means.json`; ET: four trainings of each network; O4: four",
                "of PI-ResNet and two of early fusion):", "",
                "| Set | Mean of the trainings of | network alone | with the time delay |", "|---|---|---|---|"]
        for name in ("ET", "O4"):
            for label, short in (("PI-ResNet", "pi"), ("early fusion", "early"), ("stream A only", "piA")):
                if f"{name}.mm.{short}.eff3" in VALUES:
                    out.append(f"| {name} | {label} | {cell(f'{name}.mm.{short}.eff3')} {cell(f'{name}.mm.{short}.ci3')} | {cell(f'{name}.mm.{short}.tdeff3')} {cell(f'{name}.mm.{short}.tdci3')} |")
            for label, pr in (("PI-ResNet − early fusion", "pi-early"), ("PI-ResNet − stream A only", "pi-piA")):
                if f"{name}.mm.{pr}.3" in VALUES:
                    out.append(f"| {name} | {label} | {cell(f'{name}.mm.{pr}.3')} {cell(f'{name}.mm.{pr}.ci3')} | {cell(f'{name}.mm.{pr}.td3')} {cell(f'{name}.mm.{pr}.tdci3')} |")
        out.append("")
    out += ["## Differences on the common set of pairs (percentage points, with 95 % intervals)", "",
            "| Set | Difference | P_f = 1e-2 | P_f = 1e-3 |", "|---|---|---|---|"]
    labels = {"pi": "PI-ResNet", "early": "early fusion", "cqt": "CQT-DeiT", "piA": "stream A only", "red": "reduced input",
              "pisp": "common sign", "piun": "unlensed pairs in training", "pix2": "80,000 steps", "cqt43": "CQT-DeiT (seed 43)",
              "pi43": "PI-ResNet (seed 43)", "pi44": "PI-ResNet (seed 44)", "pi45": "PI-ResNet (seed 45)"}
    for name in ("ET", "O4", "NFWm"):
        pairs = sorted({k.split(".")[2] for k in VALUES if k.startswith(f"{name}.d.") and "seed" not in k})
        for pr in pairs:
            a, b = pr.split("-")
            td = " (both with the time delay)" if a.endswith("td") and b.endswith("td") else " (first with the time delay)" if a.endswith("td") else ""
            la, lb = labels.get(a.removesuffix("td"), a), labels.get(b.removesuffix("td"), b)
            out.append(f"| {name} | {la} − {lb}{td} | " + " | ".join(f"{g(f'{name}.d.{pr}.{n}')} {md(v(f'{name}.d.{pr}.ci{n}', ''))}" for n in "23") + " |")
    out += ["", "## Variants of the ET analysis (seed 42)", "", "| Variant | 1e-2 | 1e-3 | 1e-4 | with time delay, 1e-3 |", "|---|---|---|---|---|"]
    for label, short in (("PI-ResNet", "pi"), ("Common sign for the two images of a lensed pair", "pisp"), ("A third of the training negatives are pairs of unlensed events", "piun"),
                         ("80,000 training steps", "pix2"), ("Windows displaced by up to 0.125 s at evaluation", "pijit"), ("Windows displaced by up to 7.8 ms at evaluation", "pijitone"),
                         ("Catalogs reweighted to a selection on the injected waveform", "pirw"), ("Catalogs reweighted to a selection on the full band", "pirw5")):
        out.append(f"| {label} | " + " | ".join(g(f"ET.{short}.eff{n}") for n in "234") + f" | {g(f'ET.{short}.tdeff3')} |")
    out += ["", "## Fraction of unrelated pairs at or above the PI-ResNet thresholds (seed 42, final-evaluation partition)", "",
            "| Set | Target P_f | two unlensed events | lensed image and unlensed event | images of two lensed sources |", "|---|---|---|---|---|"]
    for name in ("ET", "O4"):
        for n in "2345":
            out.append(f"| {name} | 1e-{n} | {g(f'{name}.pi.fpp{n}')} {g(f'{name}.pi.fppci{n}')} | {g(f'{name}.pi.fppLU{n}')} | {g(f'{name}.pi.fppLL{n}')} |")
    if "cost.ET.a.90.gua.A" in VALUES:
        out += ["", "## Staged search at a fixed overall efficiency (CPU-years; `cost_model/staged_search_fixed_efficiency.csv`)", "",
                "A: PO2.0, then joint parameter estimation. B: PI-ResNet with the time delay, then joint parameter estimation.",
                "C: PI-ResNet, then PO2.0, then joint parameter estimation; the range is from independent to fully correlated",
                "false positives of the two statistics. x is the fraction of the pairs recovered by A that B and C must recover.", "",
                "| Events | PO2.0 cost per pair [s] | A | B (x = 0.90) | C (x = 0.90) | A/C | C (x = 0.99) | A/C |", "|---|---|---|---|---|---|---|---|"]
        rng = lambda lo, hi: lo if lo == hi else f"{lo} to {hi}"
        for c, label in (("O4", "200"), ("O5", "1e4"), ("ET", "1e5")):
            for cb, cost in (("a", "0.1"), ("b", "1"), ("c", "10")):
                k90, k99 = f"cost.{c}.{cb}.90.gua.", f"cost.{c}.{cb}.99.gua."
                out.append(f"| {label} | {cost} | {g(k90 + 'A')} | {g(k90 + 'B')} | {rng(g(k90 + 'Cind'), g(k90 + 'Ccor'))} | {rng(g(k90 + 'ACcor'), g(k90 + 'ACind'))} | "
                           f"{rng(g(k99 + 'Cind'), g(k99 + 'Ccor'))} | {rng(g(k99 + 'ACcor'), g(k99 + 'ACind'))} |")
    return "\n".join(out) + "\n"


def check_complete(tables: dict):
    """Stops when a network or a table cell that the manuscript needs is missing (--strict)."""
    problems = []
    for name in ("ET", "O4"):
        if v(f"{name}.seeds.n", "0") != "4" or v(f"{name}.seeds.tdn", "0") != "4":
            problems.append(f"{name}: not four PI-ResNet seeds")
    if v("cost.nseeds", "0") != "4":
        problems.append("staged search: not four PI-ResNet runs")
    # cells that are empty by design. results: ranges of the network trained once at ET (reduced input: 1 x 2) and of those trained
    # once at O4 (3 x 2). trainings: CQT-DeiT has two trainings at ET and early fusion two at O4 (2 + 2 cells).
    # means: the stream-A network has one training at O4 (its mean of trainings, 1 x 2, and the two differences from it, 2 x 2).
    expected = {"population": 8, "results": 8, "seeds": 0, "trainings": 4, "nfw": 0, "mass": 0, "mchirp": 0, "means": 6, "checks": 7, "staged": 0}
    for name, n in expected.items():
        if tables.get(name) is None:
            problems.append(f"table {name} was not written")
        elif tables[name].count("\\nodata") != n:
            problems.append(f"table {name}: {tables[name].count(chr(92) + 'nodata')} empty cells, {n} expected")
    if problems:
        raise SystemExit("incomplete results:\n  " + "\n  ".join(problems))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--figures", type=Path, default=None, help="output directory of make_paper_figures.py (for the example pair)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary", type=Path, default=None, help="also write the main results as a Markdown file")
    ap.add_argument("--ledger", type=Path, default=None, help="also write the list of values (key, value, source file, field) to this file")
    ap.add_argument("--strict", action="store_true", help="stop when a network or a table cell that the manuscript needs is missing")
    ap.add_argument("--staged-csv", type=Path, default=None, help="output of cost_model/staged_search_fixed_efficiency.py (default: the file in the repository)")
    a = ap.parse_args()
    global STAGED_CSV
    STAGED_CSV = a.staged_csv
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (allpairs, manifests, population, checks, sign_correction, first_networks, selection, background, mass_conditional, chirp_mass_window, means_of_trainings, training, staged):
        f(a.results)
    example(a.figures)
    tables = {name: f() for name, f in (("population", table_population), ("results", table_results), ("seeds", table_seeds),
                                        ("trainings", table_trainings), ("nfw", table_nfw), ("mass", table_mass), ("mchirp", table_mchirp), ("means", table_means), ("checks", table_checks),
                                        ("staged", table_staged))}
    if a.strict:
        check_complete(tables)
    (a.out / "numbers.tex").write_text("".join(f"\\setval{{{k}}}{{{x['value']}}}\n" for k, x in sorted(VALUES.items())))
    (a.out / "numbers.json").write_text(json.dumps(dict(sorted(VALUES.items())), indent=1))
    if a.ledger:
        a.ledger.write_text(json.dumps(dict(sorted(VALUES.items())), indent=1) + "\n")
    for name, body in tables.items():
        if body is not None:
            (a.out / f"table_{name}.tex").write_text(body)
    if a.summary:
        a.summary.write_text(summary_markdown())
    print(f"{len(VALUES)} values written to {a.out}")


if __name__ == "__main__":
    main()
