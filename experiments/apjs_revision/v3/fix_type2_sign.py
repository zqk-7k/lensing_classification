#!/usr/bin/env python3
"""Correct the sign of the type-II images in stored catalogs (PROTOCOL_V3.md, Addendum 16).

Until this correction the generator multiplied the frequency-domain waveform of image j by
exp[-i pi n_j sgn(f)]. That is the Morse factor in the Fourier convention exp(+2 pi i f t) of the lensing
literature; the waveforms of bilby/LALSuite use exp(-2 pi i f t), in which the factor is
exp[+i pi n_j sgn(f)] (checks/morse_sign_check.py). For a type-II image (n_j = 1/2) the two differ by an
overall sign; type-I and type-III images are the same in both. The stored type-II images therefore have
the wrong sign, and this script corrects them in place:

  signal arrays   sig_A_k.npy, sig_B_k.npy    rows of type-II images  ->  -signal
  noisy arrays    data_A_k.npy, data_B_k.npy  rows of type-II images  ->  data - 2 signal   (the same noise)

  fix_type2_sign.py DIR [DIR ...] [--apply]

DIR is a catalog directory that holds pair_meta.csv and the arrays (e.g. data_v3_O4/SIS_data_0228).
Without --apply nothing is changed: the script reports the rows concerned and checks that the arrays
are aligned with pair_meta.csv. With --apply the corrected arrays are first written next to the old ones
and checked, and are then put in place by renaming, all files of a directory at once; a record
(type2_sign_correction.json) is written, and a directory that has one is refused.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RECORD = "type2_sign_correction.json"
CHUNK = 256


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_alignment(d: Path, pm: pd.DataFrame) -> dict:
    """The squared norm of the stored stream-A signal must follow the S/N of pair_meta.csv row by row."""
    out = {}
    for k in (1, 2):
        col = f"snr_net_{k}"
        a = np.load(d / f"sig_A_{k}.npy", mmap_mode="r")
        if col not in pm or a.shape[0] != len(pm):
            raise SystemExit(f"{d}: sig_A_{k}.npy has {a.shape[0]} rows, pair_meta.csv {len(pm)}")
        idx = np.linspace(0, len(pm) - 1, min(len(pm), 2000)).astype(int)
        e = np.array([float((np.asarray(a[i], dtype=np.float64) ** 2).sum()) for i in idx])
        rho2 = pm[col].to_numpy()[idx] ** 2
        r = float(np.corrcoef(np.log(e + 1e-12), np.log(rho2))[0, 1])
        shuffled = float(np.corrcoef(np.log(e + 1e-12), np.log(np.roll(rho2, 1)))[0, 1])
        out[f"image{k}"] = {"correlation_of_log_signal_energy_with_log_snr2": r, "the_same_with_rows_shifted_by_one": shuffled,
                            "median_energy_over_snr2": float(np.median(e / rho2))}
        if not (r > 0.6 and r > shuffled + 0.3):
            raise SystemExit(f"{d}: the rows of sig_A_{k}.npy do not follow pair_meta.csv ({out[f'image{k}']})")
    return out


def corrected_copy(src: Path, dst: Path, rows: np.ndarray, sig: Path | None):
    """dst = src with the given rows replaced by -src (sig is None) or by src - 2 sig (noisy data)."""
    a = np.load(src, mmap_mode="r")
    s = np.load(sig, mmap_mode="r") if sig is not None else None
    if s is not None and s.shape != a.shape:
        raise SystemExit(f"{src} and {sig} differ in shape")
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=a.dtype, shape=a.shape)
    flip = np.zeros(a.shape[0], bool); flip[rows] = True
    for i in range(0, a.shape[0], CHUNK):
        block = np.array(a[i:i + CHUNK])
        m = flip[i:i + CHUNK]
        if m.any():
            if s is None:
                block[m] = -block[m]
            else:
                block[m] = (block[m].astype(np.float32) - 2.0 * np.asarray(s[i:i + CHUNK])[m].astype(np.float32)).astype(a.dtype)
        out[i:i + CHUNK] = block
    out.flush(); del out


def verify(src: Path, dst: Path, rows: np.ndarray, sig_old: Path | None):
    a, b = np.load(src, mmap_mode="r"), np.load(dst, mmap_mode="r")
    assert a.shape == b.shape and a.dtype == b.dtype
    flip = np.zeros(a.shape[0], bool); flip[rows] = True
    probe = np.unique(np.r_[rows[:50], rows[-50:], np.flatnonzero(~flip)[:50], np.flatnonzero(~flip)[-50:]]).astype(int)
    for i in probe:
        x, y = np.asarray(a[i], dtype=np.float32), np.asarray(b[i], dtype=np.float32)
        if not flip[i]:
            assert np.array_equal(x, y), (dst, i)
        elif sig_old is None:
            assert np.array_equal(-x, y), (dst, i)
        else:
            s = np.asarray(np.load(sig_old, mmap_mode="r")[i], dtype=np.float32)
            assert np.allclose(y, x - 2 * s, rtol=2e-3, atol=2e-3), (dst, i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    plans = []
    for d in a.dirs:
        if (d / RECORD).exists():
            raise SystemExit(f"{d} has already been corrected ({RECORD})")
        pm = pd.read_csv(d / "pair_meta.csv")
        rows = {k: np.flatnonzero(pm[f"type_{k}"].to_numpy() == 2) for k in (1, 2)}
        for k in (1, 2):  # the Morse index recorded for the image must agree with its type
            assert np.allclose(pm[f"morse_{k}"].to_numpy(), (pm[f"type_{k}"].to_numpy() - 1) / 2.0), (d, k)
        align = check_alignment(d, pm)
        files = []
        for k in (1, 2):
            for stream in ("A", "B"):
                sig = d / f"sig_{stream}_{k}.npy"
                files.append((sig, rows[k], None))
                data = d / f"data_{stream}_{k}.npy"
                if data.exists():
                    files.append((data, rows[k], sig))
        types = {f"{int(x)}-{int(y)}": int(n) for (x, y), n in pm.groupby(["type_1", "type_2"]).size().items()}
        print(f"{d}: {len(pm)} pairs, image types {types}; type-II rows: image 1 {len(rows[1])}, image 2 {len(rows[2])}; "
              f"{len(files)} arrays; alignment {json.dumps(align)}", flush=True)
        plans.append((d, rows, files, align, types))
    if not a.apply:
        print("nothing changed (run with --apply)")
        return
    for d, rows, files, align, types in plans:
        tmp = []
        for src, r, sig in files:                       # write and check every corrected array first
            dst = src.with_name(src.name + ".signfix_tmp")
            corrected_copy(src, dst, r, sig)
            verify(src, dst, r, sig)
            tmp.append((src, dst))
        before = {src.name: sha256(src) for src, _ in tmp}
        for src, dst in tmp:                            # then put all of them in place
            os.replace(dst, src)
        after = {src.name: sha256(src) for src, _ in tmp}
        (d / RECORD).write_text(json.dumps({
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "what": "rows of type-II images: signal -> -signal; noisy data -> data - 2 signal (same noise); see PROTOCOL_V3.md, Addendum 16",
            "pairs": int(sum(types.values())), "image_types": types,
            "type2_rows_image1": int(len(rows[1])), "type2_rows_image2": int(len(rows[2])),
            "alignment_check": align, "sha256_before": before, "sha256_after": after}, indent=1))
        print(f"{d}: corrected", flush=True)


if __name__ == "__main__":
    main()
