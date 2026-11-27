#!/usr/bin/env python3
"""Windows of one lensed pair of the ET evaluation catalog, for the example figure.

The pair is chosen by a fixed rule, without reference to any score: the final-evaluation pair of lowest
catalog index that has one type-I and one type-II image, a fainter-image network S/N between 18 and 22
and a magnification ratio between 1.5 and 3. Written: the stored whitened data and noiseless signal of
both images in streams A and B (evaluation windows), in the detector in which image 1 is loudest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_OFF_A, EVAL_OFF_B, WIN_A, WIN_B = 256, 16, 4096, 8192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="evaluation data root (data_v3_ET2)")
    ap.add_argument("--manifest-dir", required=True, help="directory with the registered calibration/evaluation split")
    ap.add_argument("--out", required=True, help="output .npz")
    a = ap.parse_args()
    d = Path(a.root) / "SIS_data_0228"
    meta = pd.read_csv(d / "pair_meta.csv").set_index("catalog_index")
    split = np.load(Path(a.manifest_dir) / "split_0228_calibration_evaluation_seed20260711.npz")
    m = meta.loc[np.sort(split["sis_evaluation_source_ids"].astype(int))]
    rho_min = np.minimum(m.snr_net_1, m.snr_net_2)
    ratio = np.maximum(np.abs(m.mu_1 / m.mu_2), np.abs(m.mu_2 / m.mu_1))
    cand = m[(m.type_1 != m.type_2) & (m.type_1 <= 2) & (m.type_2 <= 2) & rho_min.between(18, 22) & ratio.between(1.5, 3)]
    sid = int(cand.index[0])
    row = meta.loc[sid]
    detectors = json.loads((Path(a.root) / "generation_meta_v3.json").read_text())["detectors"]
    det = detectors.index(str(row.best_det_1))
    out = {}
    for i in (1, 2):
        for kind in ("data", "sig"):
            out[f"{kind}_A_{i}"] = np.asarray(np.load(d / f"{kind}_A_{i}.npy", mmap_mode="r")[sid, det, EVAL_OFF_A:EVAL_OFF_A + WIN_A], np.float32)
            out[f"{kind}_B_{i}"] = np.asarray(np.load(d / f"{kind}_B_{i}.npy", mmap_mode="r")[sid, det, EVAL_OFF_B:EVAL_OFF_B + WIN_B], np.float32)
    info = {"catalog_index": sid, "detector": detectors[det], "delay_days": float(row.delay_s) / 86400.0,
            "types": [int(row.type_1), int(row.type_2)], "snr_net": [float(row.snr_net_1), float(row.snr_net_2)],
            "snr_detector": [float(row[f"snr_{detectors[det]}_1"]), float(row[f"snr_{detectors[det]}_2"])],
            "magnifications": [float(row.mu_1), float(row.mu_2)],
            "mass_1_detector_frame": float(row.mass_1), "mass_2_detector_frame": float(row.mass_2), "source_redshift": float(row.zs),
            "fs_A_hz": 2048, "fs_B_hz": 128, "candidates": int(len(cand))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, info=json.dumps(info), **out)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
