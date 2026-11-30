#!/usr/bin/env python3
"""Mean of the logits of several trainings of one network, pair by pair (PROTOCOL_V3.md, Addendum 20).

    average_scores.py --scores a.npz b.npz ... --output mean.npz

The inputs are all-pairs score files of score_all_pairs.py for the same catalogs; the partitions and the order of
the events must be identical, which is checked. The output has the same layout and is analysed with
analyze_all_pairs.py like the scores of a single network.
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    files = [np.load(f) for f in a.scores]
    out = {}
    for k in files[0].files:
        arrays = [f[k] for f in files]
        if k.endswith("_ids"):
            assert all(np.array_equal(arrays[0], x) for x in arrays[1:]), k
            out[k] = arrays[0]
        elif arrays[0].dtype.kind == "f":
            assert all(x.shape == arrays[0].shape for x in arrays), k
            out[k] = np.mean(np.stack([x.astype(np.float64) for x in arrays]), axis=0).astype(np.float32)   # NaN stays NaN
        else:
            assert all(np.array_equal(arrays[0], x) for x in arrays[1:]), k
            out[k] = arrays[0]
    np.savez(a.output, **out)
    print("mean of", len(files), "score files ->", a.output, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
