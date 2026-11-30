#!/usr/bin/env python3
"""Mean of the logits of several trainings of one network on a pair manifest (PROTOCOL_V3.md, Addendum 21).

    average_predictions.py --pred-dir DIR --tags early,early_s43,early_s44,early_s45 --output-tag early_mean [--out-dir OUT] [--family sis]

Reads DIR/<tag>_predictions_0228_<family>.csv.gz for every tag, checks that the pairs, labels, blocks and
partitions are identical and in the same order, and writes DIR/<output-tag>_predictions_0228_<family>.csv.gz
with the mean logit. The output is analysed like the predictions of a single network.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True, type=Path)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--output-tag", required=True)
    ap.add_argument("--family", default="sis")
    ap.add_argument("--out-dir", type=Path, default=None, help="directory of the output (default: --pred-dir)")
    a = ap.parse_args()
    out_dir = a.out_dir or a.pred_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = a.tags.split(",")
    frames = [pd.read_csv(a.pred_dir / f"{t}_predictions_0228_{a.family}.csv.gz") for t in tags]
    out = frames[0].copy()
    fixed = [c for c in out.columns if c not in ("logit", "score", "probability")]
    for t, d in zip(tags[1:], frames[1:]):
        assert len(d) == len(out) and all((d[c].to_numpy() == out[c].to_numpy()).all() or d[c].equals(out[c]) for c in fixed), t
    out["logit"] = sum(d.logit for d in frames) / len(frames)
    for c in ("score", "probability"):          # columns derived from the logit of one network are not carried over
        if c in out.columns:
            out = out.drop(columns=c)
    out.to_csv(out_dir / f"{a.output_tag}_predictions_0228_{a.family}.csv.gz", index=False, float_format="%.7g")
    (out_dir / f"{a.output_tag}_predictions_0228_{a.family}.metadata.json").write_text(json.dumps(
        {"mean_of": tags, "pairs": int(len(out)), "note": "mean of the logits of the listed trainings, pair by pair"}, indent=1) + "\n")
    print(a.output_tag, "= mean of", tags, len(out), "pairs")


if __name__ == "__main__":
    main()
