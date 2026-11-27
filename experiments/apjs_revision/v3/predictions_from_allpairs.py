#!/usr/bin/env python3
"""Prediction file of a pair manifest for a PI-type model, taken from its all-pairs scores.

A PI-type model scores a pair from two per-event embeddings, and score_all_pairs.py has scored every
pair of each partition in fp32. The pairs of a manifest are among them, so their logits are looked up
instead of being computed again pair by pair (PROTOCOL_V3.md, Addendum 15):

  predictions_from_allpairs.py --scores A/pi_allpairs_0228_sis.npz --manifest-dir M --output-dir P --tag pi

writes P/pi_predictions_0228_sis.csv.gz in the format of infer_v3.py. A manifest pair whose events are
not both in the partition of the manifest row stops the script.

  --verify FILE   compares the looked-up logits with an existing prediction file of the same manifest
                  (written by infer_v3.py) and prints the differences; nothing is written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["pair_id", "label", "source_block_id", "negative_type", "calibration_or_evaluation"]


def positions(ids: np.ndarray, wanted: np.ndarray, what: str) -> np.ndarray:
    """Position of every wanted event index in ids (the event order of the all-pairs arrays)."""
    order = np.argsort(ids)
    k = np.searchsorted(ids[order], wanted)
    bad = (k >= len(ids)) | (ids[order][np.minimum(k, len(ids) - 1)] != wanted)
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} {what} events of the manifest are not in the partition of the all-pairs scores")
    return order[k]


def triu_index(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """Index of the unordered pair (i, j), i != j, in np.triu_indices(n, 1) order."""
    lo, hi = np.minimum(i, j).astype(np.int64), np.maximum(i, j).astype(np.int64)
    if (lo == hi).any():
        raise SystemExit("a manifest pair holds the same event twice")
    return lo * n - lo * (lo + 1) // 2 + (hi - lo - 1)


def lookup(z, man: pd.DataFrame, part: str) -> np.ndarray:
    lens_ids = np.asarray(z[f"{part}_lensed_ids"], dtype=np.int64)
    unl_ids = np.asarray(z[f"{part}_unlensed_ids"], dtype=np.int64)
    n, m = len(lens_ids), len(unl_ids)
    lt, rt = man.left_event_type.to_numpy(), man.right_event_type.to_numpy()
    li, ri = man.left_event_index.to_numpy(np.int64), man.right_event_index.to_numpy(np.int64)
    lensed_l, lensed_r = lt != "unlensed", rt != "unlensed"
    out = np.full(len(man), np.nan)

    def image_position(kind, idx):  # position among the 2n images: image 1 of the n systems, then image 2
        return positions(lens_ids, idx, "lensed") + np.where(kind == "lensed_img2", n, 0)

    sel = ~lensed_l & ~lensed_r  # two unlensed events
    if sel.any():
        out[sel] = z[f"{part}_uu"][triu_index(positions(unl_ids, li[sel], "unlensed"), positions(unl_ids, ri[sel], "unlensed"), m)]
    sel = lensed_l & lensed_r
    if sel.any():
        a, b = image_position(lt[sel], li[sel]), image_position(rt[sel], ri[sel])
        same = np.abs(a - b) == n  # the two images of one system: stored separately
        val = np.empty(sel.sum())
        if same.any():
            if not ((lt[sel][same] == "lensed_img1") & (rt[sel][same] == "lensed_img2")).all():
                raise SystemExit("a lensed pair of the manifest is not (image 1, image 2)")
            val[same] = z[f"{part}_pos"][positions(lens_ids, li[sel][same], "lensed")]
        if (~same).any():
            val[~same] = z[f"{part}_ll"][triu_index(a[~same], b[~same], 2 * n)]
        out[sel] = val
    for sel, kind, idx, uidx in ((lensed_l & ~lensed_r, lt, li, ri), (~lensed_l & lensed_r, rt, ri, li)):
        if sel.any():
            out[sel] = z[f"{part}_lu"][image_position(kind[sel], idx[sel]), positions(unl_ids, uidx[sel], "unlensed")]
    if not np.isfinite(out).all():
        raise SystemExit(f"{int((~np.isfinite(out)).sum())} manifest pairs of the {part} partition have no all-pairs score")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="<tag>_allpairs_0228_<fam>.npz of score_all_pairs.py")
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--family", default="SIS")
    ap.add_argument("--output-dir")
    ap.add_argument("--tag")
    ap.add_argument("--verify", help="existing prediction file of the same manifest to compare with")
    a = ap.parse_args()
    fam = a.family.lower()
    z = np.load(a.scores)
    if not str(a.scores).endswith(".npz"):
        raise SystemExit("--scores must be the .npz file of score_all_pairs.py")
    meta = json.loads(Path(str(a.scores)[:-4] + ".metadata.json").read_text())
    if meta.get("precision") != "fp32" or meta.get("offset_jitter_seed") is not None:
        raise SystemExit("the all-pairs scores must be the fp32 scores with the evaluation windows")
    parts = []
    for part in ("calibration", "evaluation"):
        man = pd.read_csv(Path(a.manifest_dir) / f"0228_{fam}_{part}_pairs.csv.gz")
        if not (man.calibration_or_evaluation == part).all():
            raise SystemExit(f"the {part} manifest holds rows of another partition")
        out = man[KEYS].copy()
        out["logit"] = lookup(z, man, part)
        parts.append(out)
    out = pd.concat(parts, ignore_index=True)
    out["score"] = 1.0 / (1.0 + np.exp(-out["logit"]))
    if a.verify:
        ref = pd.read_csv(a.verify)
        if len(ref) != len(out) or not (ref.pair_id.to_numpy() == out.pair_id.to_numpy()).all():
            raise SystemExit("the prediction file to compare with does not list the same pairs in the same order")
        d = np.abs(ref.logit.to_numpy() - out.logit.to_numpy())
        print(f"{len(out)} pairs: |difference of the logits| median {np.median(d):.3g}, 99.9% {np.quantile(d, 0.999):.3g}, max {d.max():.3g}")
        for t, g in pd.DataFrame({"t": out.negative_type, "d": d}).groupby("t"):
            print(f"  {t}: {len(g)} pairs, median {g.d.median():.3g}, max {g.d.max():.3g}")
        return
    if not (a.output_dir and a.tag):
        raise SystemExit("--output-dir and --tag are needed to write a prediction file")
    od = Path(a.output_dir); od.mkdir(parents=True, exist_ok=True)
    path = od / f"{a.tag}_predictions_0228_{fam}.csv.gz"
    out.to_csv(path, index=False, compression="gzip")
    (od / f"{a.tag}_predictions_0228_{fam}.metadata.json").write_text(json.dumps({
        "run_dir": meta["run_dir"], "checkpoint": meta["checkpoint"], "checkpoint_step": meta.get("checkpoint_step"),
        "val_auc": meta.get("val_auc"), "checkpoint_sha256": meta["checkpoint_sha256"], "manifest_dir": a.manifest_dir,
        "symmetrized": False, "rows": len(out), "precision": "fp32", "from_all_pairs_scores": str(a.scores)}, indent=2))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
