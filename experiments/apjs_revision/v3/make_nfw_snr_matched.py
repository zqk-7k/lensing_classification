#!/usr/bin/env python3
"""S/N-matched copy of the elliptical-NFW set (PROTOCOL_V3.md, Addendum 10).

The elliptical-NFW pairs of generate_enfw_v3.py are strongly magnified, so their S/N is several times
that of the galaxy pairs built on the same sources. Here both images of every NFW pair are multiplied
by one common factor, chosen so that the fainter image has the network optimal S/N (from the
low-frequency start) of the fainter image of the galaxy pair of the same source. A common factor is
a change of the source's luminosity distance at fixed detector-frame parameters: flux ratio, time
delay, image types, sky position and waveforms are those of the NFW pair. The noise of each image is
regenerated from its recorded seed, so the noise realizations are those of the unscaled set.

Output: <out-root>/NFW_data_0228 in the layout of the unscaled set (the family name stays NFW, so the
scoring scripts and the manifest builder run unchanged with --root <out-root>), and links to the
other catalogs of <data-root>.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import generate_v3 as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="root holding NFW_data_0228 and SIS_data_0228")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--config", default="ET")
    ap.add_argument("--verify-rows", type=int, default=25, help="rows on which the stored noisy data are reproduced first")
    a = ap.parse_args()
    root, out_root = Path(a.data_root), Path(a.out_root)
    src, gal, out = root / "NFW_data_0228", root / "SIS_data_0228", out_root / "NFW_data_0228"
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(src / "pair_meta.csv")
    n = len(meta)
    assert (meta["catalog_index"].to_numpy() == np.arange(n)).all()
    rho = np.stack([np.load(src / f"NFW_optimal_SNR_{k}.npy") for k in (1, 2)], axis=1)
    rho_gal = np.stack([np.load(gal / f"SIS_optimal_SNR_{k}.npy") for k in (1, 2)], axis=1)
    source = meta["source_catalog_index"].to_numpy(int)
    assert rho.shape == (n, 2) and source.max() < len(rho_gal) and len(np.unique(source)) == n
    factor = rho_gal[source].min(axis=1) / rho.min(axis=1)

    fmin = float(G.CONFIGS[a.config]["fmin"])
    freqs = np.arange(G.N // 2 + 1) / G.FRAME_S
    band = ((freqs >= fmin) & (freqs < G.FS / 2)).astype(float)
    sig = {(s, k): np.load(src / f"sig_{s}_{k}.npy", mmap_mode="r") for s in "AB" for k in (1, 2)}
    dat = {(s, k): np.load(src / f"data_{s}_{k}.npy", mmap_mode="r") for s in "AB" for k in (1, 2)}
    n_det = sig[("A", 1)].shape[1]

    def noise(seed):
        return G.streams(G.noise_fd(np.random.Generator(np.random.PCG64(int(seed))), n_det, band))

    # the recorded seeds must reproduce the stored noisy data of the unscaled set (up to half-precision rounding)
    worst = 0.0
    for i in np.linspace(0, n - 1, min(a.verify_rows, n)).astype(int):
        for k in (1, 2):
            na, nb = noise(meta.at[i, f"noise_seed_{k}"])
            for s, nz in (("A", na), ("B", nb)):
                x = sig[(s, k)][i].astype(np.float64)
                d = np.abs((x + nz).astype(np.float16).astype(np.float64) - dat[(s, k)][i].astype(np.float64))
                worst = max(worst, float((d / (1.0 + np.abs(x))).max()))
    # half-precision rounding of the stored signal and of the stored sum allows a few 1e-3 (a 5-sigma noise
    # sample alone is rounded by up to 2.4e-3); a wrong seed gives differences of order one
    assert worst < 5e-3, f"recorded noise seeds do not reproduce the stored data (max scaled difference {worst:.2e})"

    names = [f"{t}_{s}_{k}" for t in ("sig", "data") for s in "AB" for k in (1, 2)]
    arrs = G.open_arrays(out, names, n, n_det, "w+")
    for i in range(n):
        for k in (1, 2):
            na, nb = noise(meta.at[i, f"noise_seed_{k}"])
            for s, nz in (("A", na), ("B", nb)):
                x = sig[(s, k)][i].astype(np.float64) * factor[i]
                arrs[f"sig_{s}_{k}"][i] = x
                arrs[f"data_{s}_{k}"][i] = x + nz
    for v in arrs.values():
        v.flush()

    scaled = [c for c in meta.columns if c.startswith("snr_")]
    new = meta.copy()
    new[scaled] = meta[scaled].to_numpy(float) * factor[:, None]
    new["amplitude_factor"] = factor
    new["fainter_snr_galaxy_pair"] = rho_gal[source].min(axis=1)
    new.to_csv(out / "pair_meta.csv", index=False)
    for k in (1, 2):
        np.save(out / f"NFW_optimal_SNR_{k}.npy", rho[:, k - 1] * factor)
    for f in ("lens.csv", "lens_params.csv", "source_samples.csv", "acceptance.csv", "generation_meta_nfw_v3.json"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    for p in sorted(root.iterdir()):
        if p.name != "NFW_data_0228" and not (out_root / p.name).exists():
            os.symlink(p.resolve(), out_root / p.name)

    k1 = np.sqrt(sum(float((arrs[f"sig_A_1"][i].astype(np.float64)[:, G.EVAL_OFF_A:G.EVAL_OFF_A + G.WIN_A] ** 2).sum()) for i in range(0, n, 97)))
    k0 = np.sqrt(sum(float(new.at[i, "snr_win_A_1"]) ** 2 for i in range(0, n, 97)))
    q = lambda x: [round(float(v), 3) for v in np.quantile(x, [0.1, 0.5, 0.9])]
    summary = {
        "purpose": "S/N-matched copy of the elliptical-NFW set: a common amplitude factor per pair",
        "rule": "fainter-image network optimal S/N (from the low-frequency start) set to that of the galaxy pair of the same source",
        "pairs": int(n), "noise": "regenerated from the recorded seeds of the unscaled set",
        "noise_seed_check_max_scaled_difference": worst,
        "amplitude_factor_10_50_90": q(factor), "amplitude_factor_min_max": [float(factor.min()), float(factor.max())],
        "fainter_snr_unscaled_10_50_90": q(rho.min(1)), "fainter_snr_matched_10_50_90": q((rho * factor[:, None]).min(1)),
        "fainter_snr_galaxy_same_sources_10_50_90": q(rho_gal[source].min(1)),
        "louder_snr_matched_10_50_90": q((rho * factor[:, None]).max(1)), "louder_snr_galaxy_same_sources_10_50_90": q(rho_gal[source].max(1)),
        "stored_window_snr_over_meta_stream_A_image_1": float(k1 / k0),
        "scaled_columns": scaled,
    }
    (out / "generation_meta_nfw_matched_v3.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
