#!/usr/bin/env python3
"""Figures of the manuscript, with the numbers behind each of them, from the exported result files.

  make_paper_figures.py --results results_uu --meta <catalog metadata root> --out <dir>

--results holds ET3, ET3_NFW, ET3_NFWm and O4 as written by export_v3.sh; --meta holds the catalog
tables (data_v3_*/.../pair_meta.csv, event_meta.csv) and is needed for the population figure only.
A figure whose inputs are missing is skipped with a message.

  fig_population     evaluation catalogs: S/N, time delay, detector-frame total mass
  fig_example        one lensed pair of the ET evaluation catalog in the two input streams
  fig_roc            efficiency against per-pair false-positive probability, with 95 % bands
  fig_selection      efficiency of PI-ResNet against the properties of the lensed pair
  fig_background     which pairs of unlensed events pass the thresholds
  fig_training       validation AUC during training

Colours are the first five slots of a categorical palette checked for colour-vision deficiencies; line
styles and markers repeat the distinction, so the figures can be read without colour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42, "savefig.dpi": 300,
    "font.family": "serif", "mathtext.fontset": "dejavuserif", "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})
COL, TXT = 3.39, 7.06          # AASTeX two-column layout: column and text widths in inches
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
BLUE_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # ordered categories, light to dark
NETS = [  # tag, label, colour, line style, marker
    ("pi", "PI-ResNet", BLUE, "-", "o"),
    ("pi3A", "stream A only", MAGENTA, (0, (5, 1.5)), "s"),
    ("v2info", "reduced input", YELLOW, (0, (1, 1)), "D"),
    ("early", "early fusion", ORANGE, (0, (3, 1, 1, 1)), "^"),
    ("cqt", "CQT–DeiT", AQUA, (0, (6, 2, 1, 2, 1, 2)), "v"),
]
PI_SEEDS = ["pi", "pi_s43", "pi_s44", "pi_s45"]
PI_TYPE = ("pi", "pi3A", "v2info")
PO2 = {"fpp": 2e-6, "efficiency": 0.65}     # Barsode et al. (2025), ApJ 980, 258, Section 3: published value, its own population
CONFIGS = {"ET": ("ET3", "ET"), "O4": ("O4", "O4")}


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def plain_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def errors(g):
    """Lower and upper error-bar lengths in percent (never negative)."""
    return [100 * np.clip(g.efficiency - g.ci_low, 0, None), 100 * np.clip(g.ci_high - g.efficiency, 0, None)]


def spread(values, gap):
    """Positions close to `values` but at least `gap` apart (for direct labels), within [3, 97]."""
    order = np.argsort(values)
    pos = np.array(values, float)[order]
    for _ in range(200):
        moved = False
        for i in range(len(pos) - 1):
            if pos[i + 1] - pos[i] < gap:
                shift = (gap - (pos[i + 1] - pos[i])) / 2
                pos[i] -= shift; pos[i + 1] += shift; moved = True
        pos = np.clip(pos, 3, 97 - gap * 0)
        if not moved:
            break
    out = np.empty(len(pos)); out[order] = pos
    return out


def panel_label(ax, text):
    ax.text(0.0, 1.03, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=INK)


# ------------------------------------------------------------------ population
def fig_population(meta: Path, out: Path):
    sets = {"ET": ("data_v3_ET2", 5.0), "O4": ("data_v3_O4", 20.0)}
    if not all((meta / root / "SIS_data_0228/pair_meta.csv").exists() for root, _ in sets.values()):
        print("fig_population: catalog tables missing, skipped"); return
    nfw = {k: meta / root / "NFW_data_0228/pair_meta.csv" for k, root in (("as generated", "data_v3_ET2"), ("S/N matched", "data_v3_ET2m"))}
    fig, axes = plt.subplots(2, 4, figsize=(TXT, 3.7))
    rows = []

    def hist(ax, x, bins, label, color, ls="-", lw=1.2, panel="", cfg=""):
        x = np.asarray(x, float)
        h, e = np.histogram(x, bins=bins)
        frac = h / len(x)
        ax.stairs(frac, e, color=color, ls=ls, lw=lw, label=label)
        for lo, hi, f in zip(e[:-1], e[1:], frac):
            rows.append({"configuration": cfg, "panel": panel, "population": label, "bin_lo": lo, "bin_hi": hi, "fraction": f})

    for r, (cfg, (root, fmin)) in enumerate(sets.items()):
        pm = pd.read_csv(meta / root / "SIS_data_0228/pair_meta.csv")
        um = pd.read_csv(meta / root / "Unlensed_data_0228/event_meta.csv")
        lo, hi = np.minimum(pm.snr_net_1, pm.snr_net_2), np.maximum(pm.snr_net_1, pm.snr_net_2)
        snr_bins = np.logspace(np.log10(4), np.log10(1000 if cfg == "ET" else 100), 41)
        specs = [("fainter image", lo, "S/N of the fainter image"), ("louder image", hi, "S/N of the louder image")]
        for c, (panel, x, xlabel) in enumerate(specs):
            ax = axes[r, c]
            hist(ax, um.snr_net, snr_bins, "unlensed events", MUTED, lw=1.0, panel=panel, cfg=cfg)
            hist(ax, x, snr_bins, "lensed, galaxy lenses", BLUE, panel=panel, cfg=cfg)
            if cfg == "ET":
                for (name, path), ls in zip(nfw.items(), ((0, (4, 1.5)), (0, (1, 1)))):
                    if path.exists() and not (c == 0 and name == "S/N matched"):   # fainter image: identical to the galaxy set by construction
                        n = pd.read_csv(path)
                        xn = np.minimum(n.snr_net_1, n.snr_net_2) if c == 0 else np.maximum(n.snr_net_1, n.snr_net_2)
                        hist(ax, xn, snr_bins, f"lensed, elliptical NFW ({name})", ORANGE, ls=ls, panel=panel, cfg=cfg)
            ax.set_xscale("log"); ax.set_xlabel(xlabel)
            plain_log_axis(ax.xaxis, [10, 100, 1000] if cfg == "ET" else [5, 10, 20, 50])
        ax = axes[r, 2]
        dbins = np.logspace(-3, np.log10(365), 41)
        hist(ax, np.abs(pm.delay_s) / 86400, dbins, "lensed, galaxy lenses", BLUE, panel="time delay", cfg=cfg)
        if cfg == "ET" and nfw["as generated"].exists():
            hist(ax, np.abs(pd.read_csv(nfw["as generated"]).delay_s) / 86400, dbins, "lensed, elliptical NFW", ORANGE, ls=(0, (4, 1.5)),
                 panel="time delay", cfg=cfg)
        ax.set_xscale("log"); ax.set_xlabel("time delay [days]")
        plain_log_axis(ax.xaxis, [0.01, 1, 100])
        ax = axes[r, 3]
        mbins = np.logspace(np.log10(15), np.log10(800), 41)
        hist(ax, um.mass_1 + um.mass_2, mbins, "unlensed events", MUTED, lw=1.0, panel="total mass", cfg=cfg)
        hist(ax, pm.mass_1 + pm.mass_2, mbins, "lensed, galaxy lenses", BLUE, panel="total mass", cfg=cfg)
        ax.set_xscale("log"); ax.set_xlabel(r"total mass [$M_\odot$]")
        plain_log_axis(ax.xaxis, [20, 100, 500])
        for c in range(4):
            axes[r, c].set_ylim(0, None); axes[r, c].tick_params(axis="y", labelsize=6)
        axes[r, 0].set_ylabel("fraction per bin")
        panel_label(axes[r, 0], "ET" if cfg == "ET" else "O4")
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, handlelength=2.6, columnspacing=2.0, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.90), h_pad=1.0, w_pad=0.9)
    save(fig, out, "fig_population")
    pd.DataFrame(rows).to_csv(out / "fig_population.csv", index=False, float_format="%.6g")


# ------------------------------------------------------------------ example pair
def fig_example(res: Path, out: Path):
    p = res / "ET3" / "example_pair.npz"
    if not p.exists():
        print("fig_example: example_pair.npz missing, skipped"); return
    z = np.load(p)
    info = json.loads(str(z["info"]))
    fig, axes = plt.subplots(2, 2, figsize=(TXT, 3.1), gridspec_kw=dict(width_ratios=[1, 1.25]), sharey="row")
    types = {1: "I", 2: "II", 3: "III"}
    rows = []
    for i in (1, 2):
        for c, (s, fs) in enumerate((("A", info["fs_A_hz"]), ("B", info["fs_B_hz"]))):
            ax = axes[i - 1, c]
            y, sig = z[f"data_{s}_{i}"].astype(float), z[f"sig_{s}_{i}"].astype(float)
            t = np.arange(len(y)) / fs - (len(y) / fs - 0.375)      # the windows end 0.375 s after the merger time
            ax.plot(t, y, color="#b9b8b2", lw=0.35, label="whitened data")
            ax.plot(t, sig, color=BLUE, lw=0.75, label="whitened signal")
            ax.set_xlim(t[0], t[-1])
            rows.append(pd.DataFrame({"image": i, "stream": s, "time_from_merger_s": t, "whitened_data": y, "whitened_signal": sig}))
        axes[i - 1, 0].set_ylabel("whitened strain")
        axes[i - 1, 0].text(0.015, 0.95, f"image {i}, type {types[info['types'][i - 1]]}", transform=axes[i - 1, 0].transAxes,
                            ha="left", va="top", fontsize=7, color=INK)
    panel_label(axes[0, 0], "stream A: 2 s at 2048 Hz, 5–1024 Hz")
    panel_label(axes[0, 1], "stream B: 64 s at 128 Hz, below 64 Hz")
    for ax in axes[1]:
        ax.set_xlabel("time from merger [s]")
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=7, handlelength=1.8, bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.9, w_pad=0.8)
    save(fig, out, "fig_example")
    pd.concat(rows).to_csv(out / "fig_example.csv", index=False, float_format="%.5g")
    (out / "fig_example.json").write_text(json.dumps(info, indent=1))


# ------------------------------------------------------------------ efficiency curves
def roc_curve(d: Path, tag: str, td: bool, boot_name: str):
    """Efficiency with its 95 % interval on a grid of false-positive probabilities, or None."""
    name = tag + ("_tdc" if td else "")
    base = tag.split("_s")[0]
    if base in PI_TYPE:
        p = d / f"{name}_roc_intervals.csv"
        return pd.read_csv(p) if p.exists() else None
    p = d / boot_name
    if not p.exists():
        return None
    g = pd.read_csv(p)
    g = g[g.model == name]
    return g if len(g) else None


def fig_roc(res: Path, out: Path):
    panels = [("ET, galaxy lenses", res / "ET3", False, "threshold_bootstrap_uu_cal_roc.csv"),
              ("O4, galaxy lenses", res / "O4", False, "threshold_bootstrap_uu_cal_roc.csv"),
              ("ET, elliptical NFW lenses (S/N matched)", res / "ET3_NFWm", False, "threshold_bootstrap_nfwm_uu_cal_roc.csv"),
              ("ET, with the time delay", res / "ET3", True, "threshold_bootstrap_uu_cal_roc.csv"),
              ("O4, with the time delay", res / "O4", True, "threshold_bootstrap_uu_cal_roc.csv")]
    fig, axes = plt.subplots(2, 3, figsize=(TXT, 4.6), sharex=True, sharey=True)
    rows, drawn = [], False
    for ax, (title, d, td, boot) in zip(axes.ravel(), panels):
        for tag, label, color, ls, marker in NETS:
            g = roc_curve(d, tag, td, boot)
            if g is None:
                continue
            drawn = True
            ax.fill_between(g.target_fpp, 100 * g.efficiency_lo, 100 * g.efficiency_hi, color=color, alpha=0.22, lw=0)
            at_decades = [i for i, f in enumerate(g.target_fpp) if abs(np.log10(f) - round(np.log10(f))) < 1e-6]
            ax.plot(g.target_fpp, 100 * g.efficiency, color=color, ls=ls, lw=1.5 if tag == "pi" else 1.2, label=label,
                    marker=marker, markevery=at_decades, ms=3.2, mec="white", mew=0.5)
            rows.append(g.assign(panel=title, network=label.replace("–", "-"), seed=42)[["panel", "network", "seed", "target_fpp", "efficiency", "efficiency_lo", "efficiency_hi"]])
        for k, tag in enumerate(PI_SEEDS[1:]):
            g = roc_curve(d, tag, td, boot)
            if g is None:
                continue
            ax.plot(g.target_fpp, 100 * g.efficiency, color=BLUE, lw=0.6, alpha=0.9, label="PI-ResNet, other seeds" if k == 0 else None)
            rows.append(g.assign(panel=title, network="PI-ResNet", seed=43 + k)[["panel", "network", "seed", "target_fpp", "efficiency", "efficiency_lo", "efficiency_hi"]])
        if "O4" in title and td:
            ax.plot(PO2["fpp"], 100 * PO2["efficiency"], marker="*", ms=8, color=INK, ls="none", zorder=6)
            ax.annotate("PO2.0 (published,\nits own population)", (PO2["fpp"], 100 * PO2["efficiency"]), xytext=(2.3e-6, 84),
                        fontsize=6.3, ha="left", color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
        ax.set_xscale("log"); ax.set_xlim(1e-6, 1e-1); ax.set_ylim(0, 100)
        ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)
        panel_label(ax, title)
    if not drawn:
        plt.close(fig); print("fig_roc: no curves found, skipped"); return
    axes[1, 2].axis("off")
    handles = {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [n[1] for n in NETS] + ["PI-ResNet, other seeds"]
    axes[1, 2].legend([handles[l] for l in order if l in handles], [l for l in order if l in handles], loc="center left", fontsize=7.2,
                      handlelength=3.4, title="Shaded: 95% interval", title_fontsize=7, bbox_to_anchor=(0.02, 0.5))
    for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
        ax.set_xlabel(r"false-positive probability $P_f$")
        ax.xaxis.set_major_locator(FixedLocator([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]))
    axes[0, 2].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("efficiency [%]")
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    save(fig, out, "fig_roc")
    pd.concat(rows).to_csv(out / "fig_roc.csv", index=False, float_format="%.6g")


# ------------------------------------------------------------------ selection function
def fig_selection(res: Path, out: Path):
    if not all((res / d / "pi_selection.csv").exists() for d, _ in CONFIGS.values()):
        print("fig_selection: selection files missing, skipped"); return
    fig, axes = plt.subplots(2, 4, figsize=(TXT, 4.5), sharey=True)
    rows = []
    quart = ["lowest quarter", "second quarter", "third quarter", "highest quarter"]
    for r, (cfg, (d, _)) in enumerate(CONFIGS.items()):
        s = pd.read_csv(res / d / "pi_selection.csv")
        s = s[s.target_fpp == 0.001]
        for var, c in (("rho_min", 0), ("delay_days", 2)):
            ax = axes[r, c]
            for stat, label, ls, mfc in (("logit", "network alone", "-", BLUE), ("logit_td", "with the time delay", (0, (4, 1.5)), "white")):
                g = s[(s.kind == "1d") & (s.variable == var) & (s.statistic == stat)].sort_values("x_median")
                if not len(g):
                    continue
                ax.errorbar(g.x_median, 100 * g.efficiency, yerr=errors(g),
                            color=BLUE, ls=ls, lw=1.2, marker="o", ms=3.4, mfc=mfc, mec=BLUE, mew=0.9, elinewidth=0.7, capsize=1.5, label=label)
                rows.append(g.assign(configuration=cfg, panel=var))
            ax.set_xscale("log")
        ax = axes[r, 1]                                    # total mass, in the quarters of the fainter-image S/N
        g2 = s[(s.kind == "2d") & (s.variable == "rho_min x mtot_det") & (s.statistic == "logit")]
        for k, lo in enumerate(sorted(g2.x_lo.unique())):
            g = g2[g2.x_lo == lo].sort_values("y_lo")
            mid = np.sqrt(np.clip(g.y_lo, g.y_hi.min() / 1.6, None) * np.clip(g.y_hi, None, g.y_lo.max() * 1.6))
            ax.errorbar(mid, 100 * g.efficiency, yerr=errors(g), color=BLUE_RAMP[k], lw=1.1, marker="osD^"[k], ms=3.2, mec="white", mew=0.4,
                        elinewidth=0.6, capsize=1.2, label=quart[k])
            rows.append(g.assign(configuration=cfg, panel="mtot_det in quarters of rho_min", x_median=mid))
        ax.set_xscale("log")
        ax = axes[r, 3]                                    # distance of the delay from a whole number of sidereal days, two halves of S/N
        g2 = s[(s.kind == "2d") & (s.variable == "rho_half x sidereal_offset") & (s.statistic == "logit")]
        for k, lo in enumerate(sorted(g2.x_lo.unique())):
            g = g2[g2.x_lo == lo].sort_values("y_lo")
            mid = 0.5 * (g.y_lo + g.y_hi)
            ax.errorbar(mid + (k - 0.5) * 0.008, 100 * g.efficiency, yerr=errors(g), color=(BLUE_RAMP[0], BLUE_RAMP[3])[k], lw=1.1, marker="oD"[k], ms=3.2,
                        mec="white", mew=0.4, elinewidth=0.6, capsize=1.2, label=("fainter half", "louder half")[k])
            rows.append(g.assign(configuration=cfg, panel="sidereal_offset in halves of rho_min", x_median=mid))
        ax.set_xlim(-0.02, 0.52)
        plain_log_axis(axes[r, 0].xaxis, [10, 20, 50, 100] if cfg == "ET" else [7, 10, 15, 20])
        plain_log_axis(axes[r, 1].xaxis, [50, 100, 200, 400])
        plain_log_axis(axes[r, 2].xaxis, [0.01, 1, 100])
        axes[r, 0].set_ylabel("efficiency at $P_f=10^{-3}$ [%]")
        panel_label(axes[r, 0], "ET" if cfg == "ET" else "O4")
        for ax in axes[r]:
            ax.set_ylim(0, 100); ax.grid(True, axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        axes[r, 0].set_xlabel("S/N of the fainter image")
        axes[r, 1].set_xlabel(r"total mass [$M_\odot$]")
        axes[r, 2].set_xlabel("time delay [days]")
        axes[r, 3].set_xlabel("offset from whole\nsidereal days [days]")
    fig.tight_layout(rect=(0, 0, 1, 0.87), h_pad=1.0, w_pad=0.7)
    for c, x, title, ncol in ((0, 0.02, "statistic", 1), (1, 0.30, "fainter-image S/N (second column)", 2),
                              (3, 0.74, "fainter-image S/N (fourth column)", 1)):
        h, l = axes[0, c].get_legend_handles_labels()
        fig.legend(h, l, loc="upper left", bbox_to_anchor=(x, 1.0), ncol=ncol, fontsize=6.4, handlelength=2.3, columnspacing=1.2,
                   title=title, title_fontsize=6.4, alignment="left")
    save(fig, out, "fig_selection")
    keep = ["configuration", "panel", "x_lo", "x_hi", "y_lo", "y_hi", "x_median", "statistic", "target_fpp", "n", "detected", "efficiency", "ci_low", "ci_high"]
    names = {"logit": "network alone", "logit_td": "with the time delay"}
    d_all = pd.concat(rows)[keep]
    d_all.assign(statistic=d_all.statistic.map(names)).to_csv(out / "fig_selection.csv", index=False, float_format="%.6g")
    grid = []          # not drawn: efficiency on a grid of the two detector-frame component masses
    for cfg, (d, _) in CONFIGS.items():
        g = pd.read_csv(res / d / "pi_selection.csv")
        g = g[(g.kind == "2d") & (g.variable == "mass_1 x mass_2")]
        grid.append(g.assign(configuration=cfg, statistic=g.statistic.map(names)).rename(columns={
            "x_lo": "mass_1_lo", "x_hi": "mass_1_hi", "y_lo": "mass_2_lo", "y_hi": "mass_2_hi"})[
            ["configuration", "mass_1_lo", "mass_1_hi", "mass_2_lo", "mass_2_hi", "statistic", "target_fpp", "n", "detected", "efficiency", "ci_low", "ci_high"]])
    pd.concat(grid).to_csv(out / "fig_selection_component_masses.csv", index=False, float_format="%.6g")


# ------------------------------------------------------------------ which unlensed pairs pass
def fig_background(res: Path, out: Path):
    if not all((res / d / "pi_background_anatomy.csv").exists() for d, _ in CONFIGS.values()):
        print("fig_background: files missing, skipped"); return
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.25), sharey=True)
    rows = []
    for ax, (cfg, (d, _)) in zip(axes, CONFIGS.items()):
        b = pd.read_csv(res / d / "pi_background_anatomy.csv")
        b = b[b.table == "mass_similarity"]
        hi = np.where(np.isfinite(b.x_hi), b.x_hi, 2 * b.x_lo)
        x = np.sqrt(np.where(b.x_lo > 0, b.x_lo, hi / 4) * hi)       # geometric centre of each bin (first bin: half its upper edge)
        for f, color, marker in (("0.01", BLUE_RAMP[1], "o"), ("0.001", BLUE_RAMP[3], "s")):
            k, n = b[f"above_{f}"].to_numpy(float), b.pairs.to_numpy(float)
            frac = k / n
            z = 1.959963984540054                                  # Wilson 95 % interval of each fraction
            centre, half = (frac + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(frac * (1 - frac) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            lo, hi = np.clip(centre - half, 0, None), centre + half
            m = k > 0
            ax.errorbar(x[m], frac[m], yerr=[np.clip(frac[m] - lo[m], 0, None), hi[m] - frac[m]], color=color, marker=marker, ms=3.4, lw=1.1,
                        mec="white", mew=0.4, elinewidth=0.6, capsize=1.2, label=f"$P_f=10^{{{int(np.log10(float(f)))}}}$")
            if (~m).any():                                         # no pair above the threshold: upper limit
                ax.plot(x[~m], hi[~m], color=color, marker="v", ms=3.6, ls="none", mfc="white", mew=0.8)
            ax.axhline(float(f), color=color, lw=0.6, ls=(0, (1, 1.5)))
            rows.append(pd.DataFrame({"configuration": cfg, "target_fpp": float(f), "dlnmc_lo": b.x_lo, "dlnmc_hi": b.x_hi,
                                      "pairs": b.pairs, "pairs_above": b[f"above_{f}"], "fraction_above": frac, "ci_low": lo, "ci_high": hi}))
        ax.set_yscale("log"); ax.set_ylim(1e-7, 1); ax.set_xscale("log"); ax.set_xlim(0.006, 3.5)
        plain_log_axis(ax.xaxis, [0.01, 0.1, 1])
        ax.grid(True, axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        panel_label(ax, cfg)
    axes[0].set_ylabel("fraction of unlensed pairs\nabove the threshold")
    axes[1].legend(fontsize=6.6, loc="lower left", handlelength=1.8, title="threshold for", title_fontsize=6.6)
    fig.tight_layout(w_pad=0.6)
    fig.subplots_adjust(bottom=0.25)
    fig.supxlabel(r"difference of the chirp masses, $|\Delta\ln\mathcal{M}|$", fontsize=8, y=0.02)
    save(fig, out, "fig_background")
    pd.concat(rows).to_csv(out / "fig_background.csv", index=False, float_format="%.6g")


# ------------------------------------------------------------------ training curves
def fig_training(res: Path, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.2), sharey=True)
    rows, drawn = [], False
    for ax, (cfg, (d, _)) in zip(axes, CONFIGS.items()):
        for k, seed in enumerate((42, 43, 44, 45)):
            p = res / d / "training" / f"pi_seed{seed}_history.csv"
            if not p.exists():
                continue
            h = pd.read_csv(p); drawn = True
            ax.plot(h.step / 1000, 1 - h.val_auc, color=(BLUE, MAGENTA, AQUA, MUTED)[k], lw=(1.2, 0.9, 0.9, 0.9)[k],
                    ls=("-", (0, (5, 1.5)), (0, (3, 1, 1, 1)), (0, (1, 1)))[k], label=f"seed {seed}")
            rows.append(h.assign(configuration=cfg, run=f"pi_seed{seed}")[["configuration", "run", "step", "train_loss", "val_loss", "val_auc"]])
        p = res / d / "training" / "pi_x2_seed42_history.csv"
        if p.exists():
            h = pd.read_csv(p)
            ax.plot(h.step / 1000, 1 - h.val_auc, color=ORANGE, lw=1.0, ls=(0, (4, 1.5)), label="80,000 steps")
            rows.append(h.assign(configuration=cfg, run="pi_x2_seed42")[["configuration", "run", "step", "train_loss", "val_loss", "val_auc"]])
        ax.set_yscale("log"); ax.set_xlabel("training step [$10^3$]")
        ax.grid(True, axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        panel_label(ax, cfg)
    if not drawn:
        plt.close(fig); print("fig_training: histories missing, skipped"); return
    axes[0].set_ylabel("1 $-$ validation AUC")
    axes[0].legend(fontsize=6.6, loc="upper right", handlelength=2.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_training")
    pd.concat(rows).to_csv(out / "fig_training.csv", index=False, float_format="%.6g")


README = """Data behind the figures

Every file is written by make_paper_figures.py from the result files of the analysis. Efficiencies and
fractions are numbers between 0 and 1; intervals are 95 % intervals. ET and O4 are the two detector
configurations. "seed" is the random seed of a training; curves without a seed column are for seed 42.

fig_population.csv   Figure 1. Histograms of the catalogs: for each configuration and panel (network S/N of
                     the fainter and of the louder image, time delay in days, detector-frame total mass in
                     solar masses), the fraction of each population (lensed pairs with galaxy lenses, the
                     two elliptical-NFW sets, unlensed events) in the bin from bin_lo to bin_hi.
fig_example.csv      Figure 2. The whitened data and the whitened signal of the two images of one lensed
                     pair of the ET evaluation catalog in one detector, in stream A (2 s at 2048 Hz) and
                     stream B (64 s below 64 Hz at 128 Hz), against the time from the merger in seconds.
fig_example.json     The pair shown in Figure 2: its parameters and the rule by which it was chosen.
fig_roc.csv          Figure 4. Efficiency against the per-pair false-positive probability (target_fpp), with
                     the interval that includes the uncertainty of the threshold, for each panel and network.
fig_selection.csv    Figure 5. Efficiency of PI-ResNet (seed 42) at a false-positive probability of 1e-3 in
                     bins of a property of the lensed pair. Panels: rho_min (network S/N of the fainter
                     image), mtot_det (detector-frame total mass, solar masses) in quarters of rho_min,
                     delay_days (time delay), sidereal_offset (distance of the delay from the nearest whole
                     number of sidereal days, in days; delays above one sidereal day) in halves of rho_min.
                     x_lo, x_hi: the bin; y_lo, y_hi: the range of rho_min where the panel is divided by it;
                     x_median: position of the point (the median of the binned quantity; in the mass and
                     sidereal-offset panels the center of the bin); n, detected: lensed pairs and those recovered.
fig_selection_component_masses.csv
                     Not drawn. The same efficiency on a grid of the detector-frame masses of the two
                     components (solar masses), with and without the time delay, at 1e-2 and 1e-3.
fig_background.csv   Figure 6. Pairs of unlensed events of the final-evaluation partition in bins of the
                     absolute difference of the logarithms of their detector-frame chirp masses (dlnmc_lo to
                     dlnmc_hi): number of pairs, number at or above the PI-ResNet threshold (seed 42) for
                     target_fpp, and the fraction with its binomial interval.
fig_training.csv     Figure 7. Training histories of the PI-ResNet runs (pi_seed42 to pi_seed45; pi_x2_seed42
                     is the run of 80,000 steps): training loss, validation loss and validation AUC at every
                     validation step.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--meta", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default="", help="comma-separated subset: population,example,roc,selection,background,training")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "README.txt").write_text(README)
    a.out.mkdir(parents=True, exist_ok=True)
    only = set(x for x in a.only.split(",") if x)
    run = lambda name: not only or name in only
    if run("population") and a.meta is not None:
        fig_population(a.meta, a.out)
    if run("example"):
        fig_example(a.results, a.out)
    if run("roc"):
        fig_roc(a.results, a.out)
    if run("selection"):
        fig_selection(a.results, a.out)
    if run("background"):
        fig_background(a.results, a.out)
    if run("training"):
        fig_training(a.results, a.out)


if __name__ == "__main__":
    main()
