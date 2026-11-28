#!/usr/bin/env python3
"""Score every pair of the 0228 catalog with a PI-type v3 model (PROTOCOL_V3.md, Addendum 6).

A PI-type model scores a pair from two per-event embeddings, head([f1 * f2, |f1 - f2|]), so all pairs
cost one encoder pass per event plus the head. Per partition (calibration, evaluation) this writes

  pos      logits of the lensed pairs (image 1, image 2 of one system)
  uu       logits of every unordered pair of unlensed events, in np.triu_indices(n, 1) order
  ll       logits of every unordered pair of lensed images, same order, over the 2n images
           [image 1 of the n systems, then image 2]; the two images of one system are NaN
  lu       logits of every (lensed image, unlensed event) pair, shape (2n, m)

together with the event indices. Stored noisy data, evaluation offsets, no augmentation, fp32.

--offset-jitter-seed displaces the window of every event independently by a uniform random offset of
up to +/-0.125 s in steps of 1/128 s (the distribution used in training) instead of the fixed
evaluation offset; it measures the sensitivity of the scores to an error of the merger time.
--offset-jitter-units N limits the offsets to N steps either way (N = 1: +/-7.8 ms).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3lib as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--family", default="SIS")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--manifest-dir", required=True, help="directory holding the registered split file")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--pair-chunk", type=int, default=100000, help="pairs per head evaluation")
    ap.add_argument("--offset-jitter-seed", type=int, default=None,
                    help="random window offset per event, uniform over the training range (default: fixed evaluation offset)")
    ap.add_argument("--offset-jitter-units", type=int, default=L.MAX_OFF_UNITS // 2,
                    help="largest offset either way, in steps of 1/128 s (default 16: the training range of +/-0.125 s)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    root, run = Path(a.root), Path(a.run_dir)
    ck = torch.load(run / a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    meta = L.load_meta(root)
    lb, ub = root / f"{a.family}_data_0228", root / "Unlensed_data_0228"
    arr = {"img1": {s: np.load(lb / f"{s}_1.npy", mmap_mode="r") for s in ("data_A", "data_B", "sig_A")},
           "img2": {s: np.load(lb / f"{s}_2.npy", mmap_mode="r") for s in ("data_A", "data_B", "sig_A")},
           "unl": {s: np.load(ub / f"{s}.npy", mmap_mode="r") for s in ("data_A", "data_B", "sig_A")}}
    n_det = arr["unl"]["data_A"].shape[1]
    model, v, _ = L.build_model(cfg["variant"], n_det, float(meta["fmin_hz"]), dev, Path(cfg["pretrained"]))
    assert v["kind"] == "pi", "all-pairs scoring needs a model that scores from per-event embeddings"
    model.load_state_dict(ck["model_state_dict"]); model.eval()

    @torch.no_grad()
    def embed(kind):
        d = arr[kind]
        n = d["data_A"].shape[0]
        out = []
        units = None
        if a.offset_jitter_seed is not None:  # offset o in [0, MAX_OFF_UNITS]: stream A starts at 16 o, stream B at o
            half, u = L.MAX_OFF_UNITS // 2, a.offset_jitter_units
            assert 0 < u <= half
            units = np.random.RandomState(a.offset_jitter_seed + {"img1": 1, "img2": 2, "unl": 3}[kind]).randint(half - u, half + u + 1, n)
        for s in range(0, n, a.batch):
            e = min(n, s + a.batch)
            if units is None:
                x = {k: torch.from_numpy(np.asarray(d[k][s:e][:, :, off:off + length], dtype=np.float32)).to(dev)
                     for k, length, off in (("data_A", L.WIN_A, L.EVAL_OFF_A), ("data_B", L.WIN_B, L.EVAL_OFF_B),
                                            ("sig_A", L.WIN_A, L.EVAL_OFF_A))}
            else:
                x = {k: torch.from_numpy(np.stack([np.asarray(d[k][r, :, mult * units[r]:mult * units[r] + length], dtype=np.float32)
                                                   for r in range(s, e)])).to(dev)
                     for k, length, mult in (("data_A", L.WIN_A, 16), ("data_B", L.WIN_B, 1), ("sig_A", L.WIN_A, 16))}
            xa, xb = L.prepare_inputs(v, n_det, x["sig_A"], None, x["data_A"], x["data_B"])
            out.append(model.features(xa, xb).float())
        return torch.cat(out)

    emb = {k: embed(k) for k in arr}
    print({k: tuple(x.shape) for k, x in emb.items()}, flush=True)

    @torch.no_grad()
    def head(f1, f2):  # (k, d), (k, d) -> (k,)
        return model.head(torch.cat([f1 * f2, torch.abs(f1 - f2)], 1)).squeeze(1).float()

    @torch.no_grad()
    def score(F1, i, F2, j):  # index arrays on the CPU -> logits (numpy float32)
        out = np.empty(len(i), np.float32)
        for s in range(0, len(i), a.pair_chunk):
            e = min(len(i), s + a.pair_chunk)
            ii = torch.as_tensor(i[s:e], device=dev); jj = torch.as_tensor(j[s:e], device=dev)
            out[s:e] = head(F1[ii], F2[jj]).cpu().numpy()
        return out

    split = np.load(Path(a.manifest_dir) / "split_0228_calibration_evaluation_seed20260711.npz")
    fam = a.family.lower()
    result = {}
    for part in ("calibration", "evaluation"):
        lens_ids = np.asarray(split[f"{fam}_{part}_source_ids"], dtype=np.int64)
        unl_ids = np.asarray(split[f"unlensed_{part}_source_ids"], dtype=np.int64)
        n, m = len(lens_ids), len(unl_ids)
        result[f"{part}_lensed_ids"], result[f"{part}_unlensed_ids"] = lens_ids, unl_ids
        result[f"{part}_pos"] = score(emb["img1"], lens_ids, emb["img2"], lens_ids)
        U = emb["unl"][torch.as_tensor(unl_ids, device=dev)]
        i, j = np.triu_indices(m, 1)
        result[f"{part}_uu"] = score(U, i, U, j)
        Limg = torch.cat([emb["img1"][torch.as_tensor(lens_ids, device=dev)], emb["img2"][torch.as_tensor(lens_ids, device=dev)]])
        i, j = np.triu_indices(2 * n, 1)
        ll = score(Limg, i, Limg, j)
        ll[(j - i) == n] = np.nan  # the two images of one system
        result[f"{part}_ll"] = ll
        i, j = np.divmod(np.arange(2 * n * m, dtype=np.int64), m)
        result[f"{part}_lu"] = score(Limg, i, U, j).reshape(2 * n, m)
        print(part, {k: result[f"{part}_{k}"].shape for k in ("pos", "uu", "ll", "lu")}, flush=True)
    od = Path(a.output_dir); od.mkdir(parents=True, exist_ok=True)
    path = od / f"{a.tag}_allpairs_0228_{fam}.npz"
    np.savez(path, **result)
    (od / f"{a.tag}_allpairs_0228_{fam}.metadata.json").write_text(json.dumps({
        "run_dir": str(run), "checkpoint": a.checkpoint, "checkpoint_step": ck.get("step"), "val_auc": ck.get("val_auc"),
        "checkpoint_sha256": hashlib.sha256((run / a.checkpoint).read_bytes()).hexdigest(), "variant": cfg["variant"],
        "root": str(root), "precision": "fp32", "offset_jitter_seed": a.offset_jitter_seed,
        "offset_jitter_units": a.offset_jitter_units if a.offset_jitter_seed is not None else None, "counts": {k: int(np.size(x)) for k, x in result.items()}}, indent=2))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
