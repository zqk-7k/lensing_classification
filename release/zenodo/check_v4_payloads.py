#!/usr/bin/env python3
"""Check the v4 payloads written by build_v4_release.sh before they are uploaded.

    python release/zenodo/check_v4_payloads.py [--base /root/autodl-tmp/apjs_rev] [--out $BASE/zenodo_v4]

Catalogs ($OUT/dataset): every member of every .tar is hashed and compared with the file of the same name in
the catalog directory it was packed from; the strain files of the corrected directories are compared with the
checksums recorded in type2_sign_correction.json when the sign was corrected; SHA256SUMS is recomputed.
Analysis ($OUT/software/pi-resnet-v4-analysis.tar.gz): every member is hashed and compared with the
MANIFEST.sha256 inside the archive and with the file list next to it; the small text files are searched for
strings that should not be published. Source: the archive is compared with the files of the recorded commit.
Writes $OUT/CHECK_v4_payloads.json and exits with status 1 if anything differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

CATALOGS = {  # tar name -> (catalog root, directory); the same table as in build_v4_release.sh
    "v4_ET_development_lensed": ("data_v3_ET3", "SIS_data_0222"),
    "v4_ET_development_unlensed": ("data_v3_ET3", "Unlensed_data_0222"),
    "v4_ET_evaluation_lensed": ("data_v3_ET2", "SIS_data_0228"),
    "v4_ET_evaluation_unlensed": ("data_v3_ET2", "Unlensed_data_0228"),
    "v4_ET_evaluation_NFW": ("data_v3_ET2", "NFW_data_0228"),
    "v4_ET_evaluation_NFW_snr_matched": ("data_v3_ET2m", "NFW_data_0228"),
    "v4_O4_development_lensed": ("data_v3_O4", "SIS_data_0222"),
    "v4_O4_development_unlensed": ("data_v3_O4", "Unlensed_data_0222"),
    "v4_O4_evaluation_lensed": ("data_v3_O4", "SIS_data_0228"),
    "v4_O4_evaluation_unlensed": ("data_v3_O4", "Unlensed_data_0228"),
}
SUSPECT = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_|passw(or)?d|secret|api[_-]?key|bearer |zenodo_token|access_token"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.(com|cn|edu|org|net)\b|\b(?:\d{1,3}\.){3}\d{1,3}\b)", re.I)
TEXT = (".json", ".txt", ".md", ".csv", ".sha256", ".log")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_members(path: Path, mode: str, scan: bool = False, grab: str = ""):
    """sha256 of every regular member of a tar; with scan, also the suspect strings in small text members;
    the text of the member named by grab is returned as well."""
    out, hits, grabbed = {}, [], ""
    with tarfile.open(path, mode) as tar:
        for m in tar:
            if not m.isfile():
                continue
            f, h = tar.extractfile(m), hashlib.sha256()
            keep = (scan and m.name.endswith(TEXT) and m.size < (8 << 20)) or m.name == grab
            buf = []
            for chunk in iter(lambda: f.read(16 << 20), b""):
                h.update(chunk)
                if keep:
                    buf.append(chunk)
            out[m.name] = h.hexdigest()
            if m.name == grab:
                grabbed = b"".join(buf).decode()
            elif keep:
                for s in sorted({x.group(0) for x in SUSPECT.finditer(b"".join(buf).decode("utf-8", "replace"))}):
                    hits.append([m.name, s])
    return out, hits, grabbed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/root/autodl-tmp/apjs_rev"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or a.base / "zenodo_v4"
    repo = Path(__file__).resolve().parents[2]
    problems: list[str] = []
    report: dict = {"catalogs": {}, "analysis": {}, "source": {}}

    # ---- catalogs
    ds = out / "dataset"
    tars = sorted(p.stem for p in ds.glob("*.tar"))
    if tars != sorted(CATALOGS):
        problems.append(f"catalog archives differ from the table: {sorted(set(tars) ^ set(CATALOGS))}")
    for name, (root, d) in CATALOGS.items():
        src = (a.base / root / d).resolve()
        members, _, _ = sha256_members(ds / f"{name}.tar", "r|")
        source = {f"{d}/{p.relative_to(src)}": sha256_file(p) for p in sorted(src.rglob("*")) if p.is_file()}
        entry = {"source": str(a.base / root / d), "files": len(members),
                 "identical_to_source": members == source}
        if members != source:
            problems.append(f"{name}: differs from {src}: {sorted(set(members.items()) ^ set(source.items()))[:6]}")
        if len({Path(m).parts[0] for m in members}) != 1:
            problems.append(f"{name}: does not unpack to one directory")
        rec = src / "type2_sign_correction.json"
        if rec.exists():
            after = json.loads(rec.read_text()).get("sha256_after", {})
            same = {k: members.get(f"{d}/{k}") == v for k, v in after.items()}
            entry["strain_files_checked_against_sign_correction_record"] = len(same)
            entry["all_match_the_record"] = all(same.values()) and bool(same)
            if not entry["all_match_the_record"]:
                problems.append(f"{name}: strain differs from the sign-correction record: {same}")
        elif name.endswith("_lensed") or "NFW" in name:
            problems.append(f"{name}: no type2_sign_correction.json")
        report["catalogs"][name] = entry
        print(name, entry, flush=True)
    sums = {}
    for line in (ds / "SHA256SUMS").read_text().splitlines():
        h, f = line.split(maxsplit=1)
        sums[f.strip().lstrip("*")] = h
    listed = sorted(p.name for p in ds.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    bad = [f for f in listed if sums.get(f) != sha256_file(ds / f)]
    report["catalogs"]["SHA256SUMS"] = {"files": len(listed), "differing": bad, "not_listed": sorted(set(listed) - set(sums))}
    if bad or set(listed) != set(sums):
        problems.append(f"SHA256SUMS: {bad} {sorted(set(listed) ^ set(sums))}")
    print("SHA256SUMS", report["catalogs"]["SHA256SUMS"], flush=True)

    # ---- analysis
    sw = out / "software"
    arc = sw / "pi-resnet-v4-analysis.tar.gz"
    top = "pi-resnet-v4-analysis/"
    members, hits, manifest_text = sha256_members(arc, "r|gz", scan=True, grab=top + "MANIFEST.sha256")
    manifest = {}
    for line in manifest_text.splitlines():
        h, f = line.split(maxsplit=1)
        manifest[top + f.strip().lstrip("*").removeprefix("./")] = h
    content = {k: v for k, v in members.items() if k != top + "MANIFEST.sha256"}
    filelist = set((sw / "pi-resnet-v4-analysis.filelist.txt").read_text().split("\n")) - {""}
    recorded = (sw / "pi-resnet-v4-analysis.tar.gz.sha256").read_text().split()[0]
    report["analysis"] = {
        "files": len(members), "bytes": arc.stat().st_size,
        "identical_to_manifest_inside": content == manifest,
        "identical_to_file_list": set(members) == filelist,
        "archive_checksum_as_recorded": recorded == sha256_file(arc),
        "checkpoints": sorted(k.split("/")[1] + "/" + k.split("/")[3] for k in members if k.endswith("/best.pt")),
        "suspect_strings": hits,
    }
    for key in ("identical_to_manifest_inside", "identical_to_file_list", "archive_checksum_as_recorded"):
        if not report["analysis"][key]:
            problems.append(f"analysis: {key} is false")
    print("analysis", {k: v for k, v in report["analysis"].items() if k not in ("checkpoints", "suspect_strings")},
          "checkpoints", len(report["analysis"]["checkpoints"]), "suspect strings", len(hits), flush=True)

    # ---- source
    src_arc = sw / "lensing_classification-src.tar.gz"
    commit = (sw / "lensing_classification-src.commit.txt").read_text().strip()
    with tarfile.open(src_arc, "r|gz") as tar:
        packed = sorted(m.name.split("/", 1)[1] for m in tar if m.isfile() or m.issym())
    tracked = sorted(subprocess.run(["git", "-C", str(repo), "-c", "core.quotePath=false", "ls-tree", "-r", "--name-only", commit],
                                    check=True, capture_output=True, text=True).stdout.split("\n")[:-1])
    report["source"] = {
        "commit": commit, "files": len(packed), "identical_to_the_files_of_the_commit": packed == tracked,
        "archive_checksum_as_recorded":
            (sw / "lensing_classification-src.tar.gz.sha256").read_text().split()[0] == sha256_file(src_arc),
    }
    for key in ("identical_to_the_files_of_the_commit", "archive_checksum_as_recorded"):
        if not report["source"][key]:
            problems.append(f"source: {key} is false")
    print("source", report["source"], flush=True)

    report["problems"] = problems
    (out / "CHECK_v4_payloads.json").write_text(json.dumps(report, indent=1) + "\n")
    print("\nproblems:", problems or "none")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
