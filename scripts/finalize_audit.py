#!/usr/bin/env python3
"""
finalize_audit.py
=================
Run AFTER prepare_clean_dataset.py. It re-audits the finished dataset
(<out-root>/final + split_manifest.csv) and removes the few images that still
form a near-duplicate pair (pHash distance <= 5, flip/rotation aware) that is
either (a) across classes or (b) across partitions, until the audit passes.

Removal rules (nothing is deleted - files are MOVED to <out-root>/removed_final_audit/):
  * pair involves one of your own augmented copies:
        - cross-class pair          -> remove the augmented copy
        - same-class, cross-split   -> remove the augmented copy AND its source
                                       image and every augmented copy of that source
  * both are augmented copies        -> remove one of them
  * both are original images:
        - cross-class pair          -> remove both (label conflict)
        - same-class, cross-split   -> remove the TRAIN image (keeps val/test intact)
The manifest is rewritten (the old one is kept as split_manifest_before_final_audit.csv).

Usage:  python finalize_audit.py          (asks for the output folder)
        python finalize_audit.py --out-root "D:\\...\\Preprocessed data"
Requires prepare_clean_dataset.py in the same folder.
"""
import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import prepare_clean_dataset as P

AUG_RE = re.compile(r"_aug_\d{5}\.jpg$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--thr", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = input("Output folder produced by prepare_clean_dataset.py: ").strip().strip('"')
    out = Path(args.out_root)
    man_path = out / "split_manifest.csv"
    if not man_path.exists():
        sys.exit(f"{man_path} not found - pass the folder that holds split_manifest.csv")

    with open(man_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0].keys())
    backup = out / "split_manifest_before_final_audit.csv"
    if not backup.exists():
        shutil.copy(man_path, backup)
    P.log(f"Manifest rows: {len(rows)}")

    cache_path = out / "hash_cache.json"
    cache = P.load_cache(cache_path)

    def audit(rs):
        paths = [out / r["path"] for r in rs]
        hs = P.hash_files(paths, cache, args.workers, "audit")
        keep = [(r, p) for r, p in zip(rs, paths) if p in hs]
        H = np.array([hs[p][1] for _, p in keep], dtype=np.uint64)
        i, j, d = P.find_pairs(H, args.thr)
        return [r for r, _ in keep], i, j, d

    live, pi, pj, pd_ = audit(rows)
    cache_path.write_text(json.dumps(cache))

    def is_aug(r):
        return r["own_augmented"] in ("True", "true", True) or bool(AUG_RE.search(r["path"]))

    bad = []
    for i, j, d in zip(pi, pj, pd_):
        a, b = live[i], live[j]
        xc = (a["crop"], a["cls"]) != (b["crop"], b["cls"])
        xs = a["split"] != b["split"]
        if xc or xs:
            bad.append((int(i), int(j), int(d), xc, xs))
    P.log(f"Flagged pairs (cross-class or cross-partition): {len(bad)}")

    remove = {}   # path -> reason

    def mark(r, why):
        remove.setdefault(r["path"], why)

    by_src = defaultdict(list)
    for r in live:
        by_src[(r["crop"], r["cls"], r["original_file"])].append(r)

    for i, j, d, xc, xs in bad:
        a, b = live[i], live[j]
        if a["path"] in remove or b["path"] in remove:
            continue
        aa, ba = is_aug(a), is_aug(b)
        if aa != ba:                      # exactly one augmented copy
            aug, other = (a, b) if aa else (b, a)
            mark(aug, "augmented copy in a flagged pair")
            if xs and not xc and aug["split"] == "train":
                for r in by_src[(aug["crop"], aug["cls"], aug["original_file"])]:
                    if r["split"] == "train":
                        mark(r, "source/copies of an image resembling a val/test image")
        elif aa and ba:                   # both augmented
            mark(b, "augmented copy in a flagged pair")
        else:                             # both originals
            if xc:
                mark(a, "cross-class conflict (original vs original)")
                mark(b, "cross-class conflict (original vs original)")
            else:
                tr = a if a["split"] == "train" else b
                mark(tr, "near-duplicate of a val/test image (train copy removed)")

    P.log(f"Images to move out: {len(remove)}")
    reasons = Counter(remove.values())
    for k, v in reasons.items():
        P.log(f"   {v:4d}  {k}")

    qdir = out / "removed_final_audit"
    for rel, why in remove.items():
        src = out / rel
        if src.exists():
            dst = qdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    kept = [r for r in rows if r["path"] not in remove]
    with open(man_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    with open(out / "final_audit_removed.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "reason"])
        w.writerows(remove.items())
    cnt = Counter((r["crop"], r["cls"], r["split"], r["own_augmented"]) for r in kept)
    with open(out / "final_counts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["crop", "class", "split", "own_augmented", "count"])
        for k, v in sorted(cnt.items()):
            w.writerow([*k, v])

    # ---- verify
    P.log("\nRe-auditing the cleaned dataset ...")
    live2, qi, qj, qd = audit(kept)
    cache_path.write_text(json.dumps(cache))
    xc = xs = same = 0
    for i, j in zip(qi, qj):
        a, b = live2[i], live2[j]
        c = (a["crop"], a["cls"]) != (b["crop"], b["cls"])
        s = a["split"] != b["split"]
        xc += c
        xs += s
        same += (not c and not s)
    P.log(f"   images: {len(live2)}   pairs <= {args.thr}: {len(qi)}")
    P.log(f"   cross-class pairs     : {xc}")
    P.log(f"   cross-partition pairs : {xs}")
    P.log(f"   same-class same-split : {same} (augmented copies of one image - expected)")
    sha_orig = [r["sha256"] for r in kept if not is_aug(r) and r["sha256"]]
    P.log(f"   exact (SHA-256) duplicates among originals: {len(sha_orig) - len(set(sha_orig))}")
    P.log("   RESULT: " + ("PASS" if xc == 0 and xs == 0 and len(sha_orig) == len(set(sha_orig))
                           else "STILL FLAGGED - send me the output"))
    sp = Counter((r["split"], r["own_augmented"]) for r in kept)
    P.log(f"   final sizes: {dict(sp)}")


if __name__ == "__main__":
    main()
