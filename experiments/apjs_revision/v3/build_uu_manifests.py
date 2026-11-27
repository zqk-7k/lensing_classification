#!/usr/bin/env python3
"""Pair manifests with a background of unlensed-unlensed pairs (PROTOCOL_V3.md, Addendum 6).

Positives and the calibration/evaluation split are those of the registered manifests. The background
of each partition is `--background-count` distinct unordered pairs of unlensed events, drawn uniformly
from all pairs within ten blocks of unlensed events. Columns are those of the registered manifests, so
`infer_v3.py`, `combine_td.py` and the frozen analysis run unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARTITION_OFFSETS = {"calibration": 0, "evaluation": 1000}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_blocks(ids: np.ndarray, n_blocks: int, seed: int) -> dict[int, int]:
    shuffled = np.random.RandomState(seed).permutation(ids)
    return {int(event): int(position % n_blocks) for position, event in enumerate(shuffled)}


def within_block_pairs(ids, blocks, n_blocks):
    """All unordered pairs (i < j) of events that share a block: arrays left, right, block."""
    left, right, block = [], [], []
    for b in range(n_blocks):
        members = np.sort(np.array([i for i in ids if blocks[int(i)] == b], dtype=np.int64))
        i, j = np.triu_indices(len(members), k=1)
        left.append(members[i]); right.append(members[j]); block.append(np.full(len(i), b, np.int64))
    return np.concatenate(left), np.concatenate(right), np.concatenate(block)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--registered-manifests", required=True, help="manifest directory of the registered analysis")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--family", default="SIS")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--background-count", type=int, default=100000)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--calibration-all", action="store_true",
                    help="calibration background = every within-block pair of calibration unlensed events (Addendum 12); "
                         "blocks and the evaluation partition are those of the default call")
    a = ap.parse_args()
    root, reg, out = Path(a.data_root), Path(a.registered_manifests), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fam = a.family.lower()
    split_name = "split_0228_calibration_evaluation_seed20260711.npz"
    split = np.load(reg / split_name)
    (out / split_name).write_bytes((reg / split_name).read_bytes())
    snr = np.load(root / "Unlensed_data_0228" / "unlensed_optimal_SNR.npy")
    products, block_file = {}, {}
    for partition in ("calibration", "evaluation"):
        registered = pd.read_csv(reg / f"0228_{fam}_{partition}_pairs.csv.gz")
        positives = registered[registered.label == 1].copy()
        ids = split[f"unlensed_{partition}_source_ids"]
        seed = a.seed + PARTITION_OFFSETS[partition]
        blocks = assign_blocks(ids, a.blocks, seed + 1)
        left, right, block = within_block_pairs(ids, blocks, a.blocks)
        available = len(left)
        count = available if (a.calibration_all and partition == "calibration") else a.background_count
        assert available >= count, (available, count)
        pick = np.arange(available) if count == available else np.sort(np.random.RandomState(seed).choice(len(left), count, replace=False))
        left, right, block = left[pick], right[pick], block[pick]
        rho_l, rho_r = snr[left].astype(float), snr[right].astype(float)
        background = pd.DataFrame({
            "pair_id": [f"{fam}_{partition}_uu_{k:06d}" for k in range(len(left))], "label": 0,
            "lens_family": a.family.upper(),
            "left_event_id": [f"unlensed_0228_{i:05d}" for i in left],
            "right_event_id": [f"unlensed_0228_{j:05d}" for j in right],
            "left_source_id": left, "right_source_id": right, "source_block_id": block,
            "negative_type": "unlensed", "left_event_type": "unlensed", "right_event_type": "unlensed",
            "left_event_index": left, "right_event_index": right,
            "y": np.nan, "mu_plus": np.nan, "mu_minus": np.nan, "flux_ratio": np.nan,
            "rho_1": rho_l, "rho_2": rho_r, "rho_min": np.minimum(rho_l, rho_r), "rho_max": np.maximum(rho_l, rho_r),
            "calibration_or_evaluation": partition, "pair_seed": seed})
        frame = pd.concat([positives, background[positives.columns]], ignore_index=True)
        assert frame.pair_id.is_unique and (left < right).all()
        assert len(set(zip(left.tolist(), right.tolist()))) == count  # unordered pairs are distinct
        path = out / f"0228_{fam}_{partition}_pairs.csv.gz"
        frame.to_csv(path, index=False, compression="gzip")
        products[path.name] = {"rows": len(frame), "positives": int(frame.label.sum()),
                               "background": int((frame.label == 0).sum()), "unlensed_events": int(len(ids)),
                               "within_block_pairs_available": int(available),
                               "sha256": sha256(path)}
        block_file[f"unlensed_{partition}_event_ids"] = np.array(sorted(blocks), dtype=np.int64)
        block_file[f"unlensed_{partition}_block_ids"] = np.array([blocks[k] for k in sorted(blocks)], dtype=np.int64)
    np.savez_compressed(out / "unlensed_blocks.npz", **block_file)
    audit = {"status": "pass", "seed": a.seed, "blocks": a.blocks, "background": "unlensed-unlensed, unordered, distinct",
             "background_per_partition": a.background_count, "calibration_all_within_block_pairs": bool(a.calibration_all),
             "registered_manifests": str(reg),
             "split_sha256": sha256(out / split_name), "products": products, "score_inspection": False}
    (out / "pair_manifest_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
