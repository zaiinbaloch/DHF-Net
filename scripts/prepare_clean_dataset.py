#!/usr/bin/env python3
"""
prepare_clean_dataset.py
========================
Rebuilds a leakage-controlled train/val/test dataset from your UNIFIED
Cotton/Wheat folders so the models can be retrained on data that answers the
conference reviews (cross-class label conflicts, duplicate/augmented families
split across partitions, no split manifest).

INPUTS
  --raw-root      folder holding the ORIGINAL, NON-unified source datasets
                  (one sub-folder per source dataset). Used only to learn which
                  source each image came from and to identify the NWRD images.
  --unified-root  folder with the unified data:  <Crop>/<Class>/<images>
                  (e.g. Unified datasets/Cotton/Healthy/..., .../Wheat/Healthy/...)
  --out-root      where everything is written (clean dataset, reports, manifest)

STEPS
  (Wheat/Tan spot is left out by default: --exclude-class none to keep it.)
  Step 0  Remove from Wheat/Healthy: (a) the NWRD images (matched to the raw NWRD
          dataset by SHA-256, or by file name + perceptual hash) and (b) the
          leaf_blight_* files. They are MOVED to <out-root>/quarantine_step0/
          (not deleted), so it is reversible. Use --dry-run to only preview.
  Step 1  Provenance: tag every image with its source dataset, its source class
          folder, and whether its file name marks it as a source-augmented copy.
          Writes source_class_mapping.csv (shows e.g. "stripe rust" -> "Brown Rust").
  Step 2  Cross-class audit on the ORIGINAL images (before any augmentation):
          exact (SHA-256) + flip-aware pHash. Images in cross-class conflicts are
          excluded (reported in conflict_pairs.csv). Same-class near-duplicates are
          reduced to one copy (originals preferred over source-augmented copies).
  Step 3  Group-aware 60/20/20 split: near-duplicate / augmented families are
          kept together in ONE partition. Then denoise + resize to 256x256, and
          augment the TRAIN partition only (same recipe as your old pipeline).
  Step 4  Final audit on the finished folders: counts cross-class pairs and
          cross-partition pairs (target: 0 and 0) and writes the split manifest.

USAGE (example)
  python prepare_clean_dataset.py ^
      --raw-root "D:\\...\\Extracted datasets" ^
      --unified-root "D:\\...\\Extracted datasets\\Unified datasets" ^
      --out-root "D:\\...\\Clean_Crop_Dataset" --dry-run
  (check the printout, then run again without --dry-run)

Install:  pip install numpy opencv-python-headless pillow imagehash
"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_SIZE = (256, 256)
SPLITS = ("train", "test", "val")
RATIOS = {"train": 0.6, "test": 0.2, "val": 0.2}
MAX_AUG_MULT = 5

# ----------------------------------------------------------------- helpers


def log(msg=""):
    print(msg, flush=True)


def is_img(p: Path):
    return p.is_file() and p.suffix.lower() in IMG_EXT


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    x = np.ascontiguousarray(x)
    return POP8[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)


_T = getattr(Image, "Transpose", Image)
_OPS = [None, _T.ROTATE_90, _T.ROTATE_180, _T.ROTATE_270, _T.FLIP_LEFT_RIGHT,
        _T.TRANSPOSE, _T.FLIP_TOP_BOTTOM, _T.TRANSVERSE]
CACHE_VERSION = "v2"   # bump when the hashing method changes


def hash_worker(path):
    """SHA-256 of bytes + pHash of the image under all 8 flips/rotations
    (EXIF orientation applied first, as OpenCV does when writing the output)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        sha = hashlib.sha256(data).hexdigest()
    except Exception as e:  # noqa
        return path, None, None, f"read error: {e}"
    try:
        im = Image.open(io.BytesIO(data))
        if im.format == "JPEG":
            im.draft("RGB", (512, 512))
        im = ImageOps.exif_transpose(im).convert("RGB")
        variants = [im if op is None else im.transpose(op) for op in _OPS]
        ph = [int(str(imagehash.phash(v)), 16) for v in variants]
        return path, sha, ph, None
    except Exception as e:  # noqa
        return path, sha, None, f"decode error: {e}"


def sha_worker(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return path, h.hexdigest()
    except Exception:
        return path, None


def find_pairs(H, thr, block=192):
    """H: (n,8) uint64, one pHash per flip/rotation. Returns i, j, dist arrays
    (i<j) with flip/rotation-aware Hamming distance <= thr."""
    n = len(H)
    out_i, out_j, out_d = [], [], []
    for s in range(0, n, block):
        e = min(n, s + block)
        a = H[s:e, 0][:, None]
        d = popcount64(a ^ H[None, :, 0])
        for k in range(1, H.shape[1]):
            d = np.minimum(d, popcount64(a ^ H[None, :, k]))
        rows, cols = np.nonzero(d <= thr)
        keep = cols > (rows + s)
        rows, cols = rows[keep], cols[keep]
        out_i.append(rows + s)
        out_j.append(cols)
        out_d.append(d[rows, cols])
    if not out_i:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
    return (np.concatenate(out_i), np.concatenate(out_j),
            np.concatenate(out_d).astype(int))


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def run_pool(fn, items, workers, label, chunk=8):
    res = []
    t0 = time.time()
    if workers <= 1:
        for i, it in enumerate(items, 1):
            res.append(fn(it))
            if i % 500 == 0:
                log(f"  {label}: {i}/{len(items)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(fn, items, chunksize=chunk), 1):
                res.append(r)
                if i % 1000 == 0 or i == len(items):
                    log(f"  {label}: {i}/{len(items)}  ({time.time() - t0:.0f}s)")
    return res


# ---------------------------------------------------------------- augment


def augment_image(img, rng):
    """Same mild augmentation recipe as the original preprocessing script."""
    out = img.copy()
    if rng.random() < 0.50:
        out = cv2.flip(out, 1)
    if rng.random() < 0.15:
        out = cv2.flip(out, 0)
    angle = rng.uniform(-15, 15)
    h, w = out.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.50:
        out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.90, 1.10),
                                  beta=rng.uniform(-12, 12))
    if rng.random() < 0.25:
        h, w = out.shape[:2]
        s = rng.uniform(0.90, 1.0)
        nh, nw = int(h * s), int(w * s)
        y1 = rng.randint(0, h - nh) if h > nh else 0
        x1 = rng.randint(0, w - nw) if w > nw else 0
        out = cv2.resize(out[y1:y1 + nh, x1:x1 + nw], IMAGE_SIZE,
                         interpolation=cv2.INTER_AREA)
    return out


def process_worker(job):
    src, dst, denoise, resize_first = job
    try:
        img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return dst, False
        if resize_first:
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        if denoise:
            img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
        if not resize_first:
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return dst, False
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(dst)
        return dst, True
    except Exception:
        return dst, False


# ------------------------------------------------------------------ records


class Rec:
    __slots__ = ("path", "crop", "cls", "eff_cls", "name", "size", "sha", "ph",
                 "source", "raw_class", "aug_name", "status", "group", "split")

    def __init__(self, path, crop, cls):
        self.path, self.crop, self.cls, self.eff_cls = path, crop, cls, cls
        self.name = path.name
        self.size = path.stat().st_size
        self.sha = None
        self.ph = None
        self.source = "unknown"
        self.raw_class = ""
        self.aug_name = False
        self.status = "kept"
        self.group = None
        self.split = None


def stem_family(name, aug_re):
    stem = Path(name).stem.lower()
    s = re.sub(r"^(aug|augmented)[_\-\s]+", "", stem)
    s = re.sub(r"[_\-\s]*(aug|augmented)[_\-\s]*\d*$", "", s)
    return re.sub(r"[\s_\-]+", "", s)


def load_cache(path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def hash_files(paths, cache, workers, label):
    """Returns {path: (sha, ph_list)}; uses/updates cache keyed by path+size+mtime."""
    todo, out = [], {}
    for p in paths:
        st = p.stat()
        key = f"{CACHE_VERSION}|{p}|{st.st_size}|{int(st.st_mtime)}"
        if key in cache and cache[key]["ph"] is not None:
            out[p] = (cache[key]["sha"], cache[key]["ph"])
        else:
            todo.append(p)
    log(f"  {label}: {len(paths) - len(todo)} cached, {len(todo)} to hash")
    for path, sha, ph, err in run_pool(hash_worker, [str(p) for p in todo],
                                       workers, label):
        p = Path(path)
        if err:
            log(f"  [WARN] {p}: {err}")
        st = p.stat()
        cache[f"{CACHE_VERSION}|{p}|{st.st_size}|{int(st.st_mtime)}"] = {"sha": sha, "ph": ph}
        if ph is not None:
            out[p] = (sha, ph)
    return out


# --------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--unified-root", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="Hash + show what Step 0 would remove, then stop.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dedup-thr", type=int, default=5,
                    help="pHash distance for duplicates / cross-class conflicts")
    ap.add_argument("--group-thr", type=int, default=10,
                    help="pHash distance used to put same-class images in one family")
    ap.add_argument("--wheat-name", default="Wheat")
    ap.add_argument("--healthy-name", default="Healthy")
    ap.add_argument("--nwrd-name", default="nwrd",
                    help="substring identifying the raw NWRD source folder")
    ap.add_argument("--leaf-blight-regex", default=r"^leaf_blight")
    ap.add_argument("--raw-exclude", default="unified,preprocessed,duplicate_,clean_",
                    help="comma list of substrings; raw-root sub-folders containing "
                         "any of them are ignored")
    ap.add_argument("--aug-regex", default=r"(^(aug|augmented)[_\-\s])|([_\-\s](aug|augmented)[_\-\s]*\d*$)",
                    help="matches FILE STEMS of source-augmented images")
    ap.add_argument("--drop-source-aug", action="store_true",
                    help="drop images whose file name marks them as source-augmented "
                         "(train on originals only; your own augmentation is still added)")
    ap.add_argument("--keep-same-class-dups", action="store_true",
                    help="do not thin same-class near-duplicates (they are still grouped)")
    ap.add_argument("--conflict-policy", choices=["quarantine", "report"],
                    default="quarantine")
    ap.add_argument("--relabel", action="append", default=[],
                    help='"source_substring|raw_class|Target Class" (repeatable), e.g. '
                         '"wheat leaf|stripe rust|Yellow Rust"')
    ap.add_argument("--exclude-class", action="append", default=None,
                    help='"Crop/Class" to leave out entirely (repeatable). Default: '
                         '"Wheat/Tan spot" (contaminated class removed in the paper). '
                         'Use --exclude-class none to keep every class.')
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--resize-first", action="store_true",
                    help="resize before denoise (much faster; slightly different pixels)")
    ap.add_argument("--no-augment", action="store_true")
    args = ap.parse_args()

    # Interactive mode: ask for any path not given on the command line.
    def ask(prompt, must_exist):
        while True:
            v = input(prompt).strip().strip('"').strip("'")
            if not v:
                continue
            if must_exist and not Path(v).is_dir():
                print(f"  Folder not found: {v}  - try again.")
                continue
            return v

    if args.raw_root is None:
        args.raw_root = ask(
            "Path to the folder holding the ORIGINAL (non-unified) datasets\n"
            "  (one sub-folder per source dataset): ", True)
    if args.unified_root is None:
        args.unified_root = ask(
            "Path to the UNIFIED dataset folder (<Crop>/<Class>/images): ", True)
    if args.out_root is None:
        args.out_root = ask(
            "Path of the OUTPUT folder to create (clean dataset + reports): ", False)
    if not args.dry_run and len(sys.argv) == 1:
        ans = input("Preview only (dry run: nothing is moved, Step 0 is just listed)? "
                    "[Y/n]: ").strip().lower()
        args.dry_run = ans in ("", "y", "yes")

    raw_root, uni_root, out = Path(args.raw_root), Path(args.unified_root), Path(args.out_root)
    for p, n in ((raw_root, "raw-root"), (uni_root, "unified-root")):
        if not p.exists():
            sys.exit(f"--{n} does not exist: {p}")
    # Safety check: the unified root must hold ONLY crop folders (e.g. Cotton, Wheat).
    tops = [p for p in uni_root.iterdir() if p.is_dir()]
    suspicious = [p.name for p in tops if re.search(
        r"preprocess|processed|duplicate|quarantine|clean|unified|archive", p.name, re.I)]
    if suspicious or len(tops) > 4 or not tops:
        hint = next((p for p in tops if "unified" in p.name.lower()), None)
        msg = [f"The unified folder you gave contains: {[p.name for p in tops]}",
               "It should contain only crop folders such as Cotton and Wheat."]
        if hint:
            msg.append(f"Did you mean:  {hint}")
        sys.exit("\n".join(msg))
    if uni_root.resolve() in out.resolve().parents or out.resolve() == uni_root.resolve():
        sys.exit("The output folder must not be inside the unified folder.")
    log(f"Crop folders found: {[p.name for p in tops]}")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    aug_re = re.compile(args.aug_regex, re.I)
    lb_re = re.compile(args.leaf_blight_regex, re.I)
    cache_path = out / "hash_cache.json"
    cache = load_cache(cache_path)
    t_start = time.time()

    # ---------------------------------------------------------- list unified
    recs = []
    for crop_dir in sorted(p for p in uni_root.iterdir() if p.is_dir()):
        for cls_dir in sorted(p for p in crop_dir.iterdir() if p.is_dir()):
            files = sorted(p for p in cls_dir.rglob("*") if is_img(p))
            if not files:
                log(f"[WARN] no images in {cls_dir}")
            for f in files:
                recs.append(Rec(f, crop_dir.name, cls_dir.name))
    if not recs:
        sys.exit("No images found under unified-root (expected <Crop>/<Class>/images).")
    excl_cls = args.exclude_class if args.exclude_class is not None else ["Wheat/Tan spot"]
    excl_cls = [norm(x) for x in excl_cls if x.lower() != "none"]
    n_ex = 0
    for r in recs:
        if norm(f"{r.crop}/{r.cls}") in excl_cls:
            r.status = "excluded class"
            n_ex += 1
    if n_ex:
        log(f"Excluded classes {args.exclude_class or ['Wheat/Tan spot']}: {n_ex} images left out")
    log(f"Unified images: {len(recs)}")
    for (c, k), n in sorted(Counter((r.crop, r.cls) for r in recs).items()):
        log(f"   {c:8s} {k:28s} {n}")

    log("\n== Hashing unified images ==")
    live = [r for r in recs if r.status == "kept"]
    hres = hash_files([r.path for r in live], cache, args.workers, "unified")
    bad = [r for r in live if r.path not in hres]
    for r in bad:
        r.status = "unreadable"
    for r in recs:
        if r.path in hres:
            r.sha, r.ph = hres[r.path]
    log(f"Unreadable images excluded: {len(bad)}")

    # ------------------------------------------------------------- raw index
    excl = [s.strip().lower() for s in args.raw_exclude.split(",") if s.strip()]
    sources = [d for d in sorted(raw_root.iterdir())
               if d.is_dir() and not any(x in d.name.lower() for x in excl)
               and d.resolve() != uni_root.resolve()
               and uni_root.resolve() not in d.resolve().parents]
    log(f"\nRaw sources: {[d.name for d in sources]}")
    sizes = {r.size for r in recs}
    raw_files = []   # (path, source, raw_class)
    for d in sources:
        for f in d.rglob("*"):
            if is_img(f):
                raw_files.append((f, d.name, f.parent.name))
    cand = [x for x in raw_files if x[0].stat().st_size in sizes
            or args.nwrd_name.lower() in x[1].lower()]
    log(f"Raw image files: {len(raw_files)}; hashing {len(cand)} (size matches + NWRD)")
    nwrd_ph, nwrd_sha = [], set()
    raw_sha = {}
    nwrd_items = [x for x in cand if args.nwrd_name.lower() in x[1].lower()
                  and "mask" not in str(x[0].parent).lower()]
    nwrd_set = {x[0] for x in nwrd_items}
    other_items = [x for x in cand if x[0] not in nwrd_set]
    other_map = {str(x[0]): (x[1], x[2]) for x in other_items}
    if nwrd_items:
        nh = hash_files([x[0] for x in nwrd_items], cache, args.workers, "raw NWRD")
        for f, src, rc in nwrd_items:
            if f in nh:
                nwrd_sha.add(nh[f][0])
                nwrd_ph.append(nh[f][1][0])
                raw_sha.setdefault(nh[f][0], (src, rc))
    else:
        log("[WARN] no raw NWRD images found - NWRD removal will use file-name rule only "
            "(numeric names) and is NOT applied unless hashes match.")
    for path, sha in run_pool(sha_worker, [str(x[0]) for x in other_items],
                              args.workers, "raw sha"):
        if sha:
            raw_sha.setdefault(sha, other_map[path])
    nwrd_ph_arr = np.array(nwrd_ph, dtype=np.uint64)

    # ------------------------------------------------------------ STEP 0
    log("\n== STEP 0: clean Wheat/Healthy ==")
    removed0 = []
    for r in recs:
        if r.status != "kept":
            continue
        if r.crop.lower() == args.wheat_name.lower() and r.cls.lower() == args.healthy_name.lower():
            reason = None
            if r.sha in nwrd_sha:
                reason = "NWRD (sha256 match)"
            elif (re.match(r"^\d+\.jpe?g$", r.name, re.I) and len(nwrd_ph_arr)
                  and popcount64(np.uint64(r.ph[0]) ^ nwrd_ph_arr).min() <= 3):
                reason = "NWRD (numeric name + pHash match)"
            elif lb_re.search(r.name):
                reason = "leaf_blight file in Healthy"
            if reason:
                removed0.append((r, reason))
    cnt = Counter(x[1] for x in removed0)
    for k, v in cnt.items():
        log(f"   {v:5d}  {k}")
    log(f"   total to remove from Healthy: {len(removed0)}  "
        f"(your audit expected about 100 NWRD + 20 leaf_blight)")
    if args.dry_run:
        for r, why in removed0[:15]:
            log(f"      e.g. {r.path.name}  <- {why}")
        cache_path.write_text(json.dumps(cache))
        log("\n--dry-run: stopping here. Nothing moved. Re-run without --dry-run.")
        return
    q0 = out / "quarantine_step0"
    for r, why in removed0:
        dest = q0 / r.crop / r.cls / r.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest = dest.with_name(f"{dest.stem}_{r.sha[:8]}{dest.suffix}")
        shutil.move(str(r.path), str(dest))
        r.status = f"removed_step0: {why}"
    log(f"   moved {len(removed0)} files to {q0}")
    if removed0:
        with open(out / "step0_removed.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["file", "class_folder", "reason", "sha256"])
            for r, why in removed0:
                w.writerow([r.name, f"{r.crop}/{r.cls}", why, r.sha])
    cache_path.write_text(json.dumps(cache))

    # ------------------------------------------------------------ STEP 1
    log("\n== STEP 1: provenance ==")
    relabels = []
    for rule in args.relabel:
        a, b, c = [x.strip() for x in rule.split("|")]
        relabels.append((a.lower(), norm(b), c))
    for r in recs:
        if r.status != "kept":
            continue
        if r.sha in raw_sha:
            r.source, r.raw_class = raw_sha[r.sha]
        r.aug_name = bool(aug_re.search(Path(r.name).stem))
        for sub, rc, target in relabels:
            if sub in r.source.lower() and norm(r.raw_class) == rc:
                r.eff_cls = target
    kept = [r for r in recs if r.status == "kept"]
    matched = sum(r.source != "unknown" for r in kept)
    log(f"   matched to a raw source: {matched}/{len(kept)}")
    mp = Counter((r.source, r.raw_class, r.cls) for r in kept)
    with open(out / "source_class_mapping.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["source_dataset", "raw_class_folder", "unified_class", "images",
                    "label_differs_from_raw_folder"])
        for (s, rc, uc), n in sorted(mp.items()):
            diff = bool(rc) and norm(rc) != norm(uc)
            w.writerow([s, rc, uc, n, diff])
    log("   Raw-folder -> unified-class pairs whose names differ (REVIEW these):")
    for (s, rc, uc), n in sorted(mp.items()):
        if rc and norm(rc) != norm(uc) and s != "unknown":
            log(f"      {s} / {rc}  ->  {uc}   ({n})")
    augn = Counter(r.source for r in kept if r.aug_name)
    log(f"   source-augmented file names by source: {dict(augn)}")
    if args.drop_source_aug:
        for r in kept:
            if r.aug_name:
                r.status = "removed: source-augmented copy (--drop-source-aug)"
        kept = [r for r in kept if r.status == "kept"]
        log(f"   dropped source-augmented copies; remaining {len(kept)}")

    # ------------------------------------------------------------ STEP 2
    log("\n== STEP 2: cross-class audit + duplicate thinning (originals only) ==")
    # originals first so they win over source-augmented copies
    kept.sort(key=lambda r: (r.aug_name, str(r.path).lower()))
    H = np.array([r.ph for r in kept], dtype=np.uint64)
    pi, pj, pd_ = find_pairs(H, max(args.group_thr, args.dedup_thr))
    log(f"   candidate pairs (<= {max(args.group_thr, args.dedup_thr)}): {len(pi)}")
    key = [(r.crop, r.eff_cls) for r in kept]
    conflict_rows, conflict_nodes = [], set()
    for i, j, d in zip(pi, pj, pd_):
        if key[i] != key[j] and d <= args.dedup_thr:
            conflict_nodes.update((int(i), int(j)))
            a, b = kept[i], kept[j]
            conflict_rows.append([d, a.crop, a.eff_cls, a.source, str(a.path),
                                  b.crop, b.eff_cls, b.source, str(b.path),
                                  a.sha == b.sha])
    with open(out / "conflict_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["phash_distance", "a_crop", "a_class", "a_source", "a_path",
                    "b_crop", "b_class", "b_source", "b_path", "exact_sha256_match"])
        w.writerows(conflict_rows)
    pc = Counter(f"{r[2]} <-> {r[6]}" if r[2] <= r[6] else f"{r[6]} <-> {r[2]}"
                 for r in conflict_rows)
    log(f"   cross-class conflict pairs: {len(conflict_rows)} "
        f"({len(conflict_nodes)} images)")
    for k, v in pc.most_common(12):
        log(f"      {v:5d}  {k}")
    if args.conflict_policy == "quarantine":
        for idx in conflict_nodes:
            kept[idx].status = "removed: cross-class conflict"
    alive = [i for i in range(len(kept)) if kept[i].status == "kept"]
    if not args.keep_same_class_dups:
        nbr = defaultdict(list)
        for i, j, d in zip(pi, pj, pd_):
            if key[i] == key[j] and d <= args.dedup_thr:
                nbr[int(j)].append(int(i))      # i<j and list is sorted: earlier wins
        n_dup = 0
        for j in alive:
            if any(kept[i].status == "kept" for i in nbr.get(j, [])):
                kept[j].status = "removed: same-class near-duplicate"
                n_dup += 1
        log(f"   same-class near-duplicates thinned: {n_dup}")
    survivors = [r for r in kept if r.status == "kept"]
    log(f"   images left after Step 2: {len(survivors)}")

    # ------------------------------------------------------------ STEP 3a: groups
    log("\n== STEP 3: group-aware split ==")
    dsu = DSU(len(survivors))
    kmap = {i: n for n, i in enumerate(i for i in range(len(kept)) if kept[i].status == "kept")}
    for i, j, d in zip(pi, pj, pd_):
        if i in kmap and j in kmap and key[i] == key[j] and d <= args.group_thr:
            dsu.union(kmap[int(i)], kmap[int(j)])
    fam = defaultdict(list)
    for n, r in enumerate(survivors):
        fam[(r.crop, r.eff_cls, r.source, stem_family(r.name, aug_re))].append(n)
    for k, members in fam.items():
        if len(members) > 1 and any(survivors[m].aug_name for m in members) and k[3]:
            for m in members[1:]:
                dsu.union(members[0], m)
    groups = defaultdict(list)
    for n, r in enumerate(survivors):
        groups[dsu.find(n)].append(n)
    big = sorted((len(v) for v in groups.values()), reverse=True)[:5]
    log(f"   {len(survivors)} images -> {len(groups)} groups; largest group sizes: {big}")
    if big and big[0] > 100:
        log("   [WARN] very large group: pHash chaining - consider lowering --group-thr")
    by_class = defaultdict(list)
    for g, members in groups.items():
        r0 = survivors[members[0]]
        by_class[(r0.crop, r0.eff_cls)].append(members)
    for ck, glist in sorted(by_class.items()):
        total = sum(len(m) for m in glist)
        targets = {s: RATIOS[s] * total for s in SPLITS}
        cur = {s: 0 for s in SPLITS}
        rng.shuffle(glist)
        glist.sort(key=lambda m: -len(m))
        for gid, members in enumerate(glist):
            s = max(SPLITS, key=lambda x: (targets[x] - cur[x]) / targets[x])
            cur[s] += len(members)
            for m in members:
                survivors[m].split = s
                survivors[m].group = f"{ck[0]}|{ck[1]}|g{gid}"
        if min(cur.values()) == 0:
            log(f"   [WARN] {ck} has an empty partition: {cur}")

    # ------------------------------------------------------------ STEP 3b: write
    final = out / "final"
    if final.exists() and any(final.iterdir()):
        ans = input(f"   {final} already exists. Delete it and rebuild? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            sys.exit("Aborted: choose another --out-root or clear the folder.")
        shutil.rmtree(final)
    jobs, dsts = [], {}
    for r in survivors:
        dst = final / r.crop / r.split / r.eff_cls / f"{Path(r.name).stem}_{r.sha[:8]}.jpg"
        dsts[id(r)] = dst
        jobs.append((str(r.path), str(dst), not args.no_denoise, args.resize_first))
    log(f"   processing {len(jobs)} images (denoise={not args.no_denoise})")
    okc = 0
    for dst, ok in run_pool(process_worker, jobs, args.workers, "process", chunk=4):
        okc += ok
    log(f"   written: {okc}/{len(jobs)}")

    manifest = []
    for r in survivors:
        manifest.append(dict(
            path=str(dsts[id(r)].relative_to(out)), crop=r.crop, cls=r.eff_cls,
            split=r.split, group=r.group, source=r.source, raw_class=r.raw_class,
            source_augmented_name=r.aug_name, own_augmented=False,
            original_file=r.name, sha256=r.sha))

    if not args.no_augment:
        log("   augmenting TRAIN only")
        for crop in sorted({r.crop for r in survivors}):
            trs = defaultdict(list)
            for r in survivors:
                if r.crop == crop and r.split == "train":
                    trs[r.eff_cls].append(r)
            if not trs:
                continue
            target = max(len(v) for v in trs.values())
            for cls, lst in sorted(trs.items()):
                need = min(target, len(lst) * MAX_AUG_MULT) - len(lst)
                for i in range(max(0, need)):
                    src_r = lst[i % len(lst)]
                    sp = dsts[id(src_r)]
                    img = cv2.imdecode(np.fromfile(str(sp), np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    aug = augment_image(img, rng)
                    dst = sp.with_name(f"{sp.stem}_aug_{i + 1:05d}.jpg")
                    ok, buf = cv2.imencode(".jpg", aug, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if ok:
                        buf.tofile(str(dst))
                        manifest.append(dict(
                            path=str(dst.relative_to(out)), crop=crop, cls=cls,
                            split="train", group=src_r.group, source=src_r.source,
                            raw_class=src_r.raw_class,
                            source_augmented_name=src_r.aug_name, own_augmented=True,
                            original_file=src_r.name, sha256=""))
                log(f"      {crop}/{cls}: train {len(lst)} -> {len(lst) + max(0, need)}")

    with open(out / "split_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    with open(out / "removed_images.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "crop", "class", "source", "status"])
        for r in recs:
            if r.status != "kept":
                w.writerow([str(r.path), r.crop, r.cls, r.source, r.status])
    cnt = Counter((m["crop"], m["cls"], m["split"], m["own_augmented"]) for m in manifest)
    with open(out / "final_counts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["crop", "class", "split", "own_augmented", "count"])
        for k, v in sorted(cnt.items()):
            w.writerow([*k, v])
    log("\n   Final counts (original images only, before own augmentation):")
    tab = defaultdict(lambda: {s: 0 for s in SPLITS})
    for m in manifest:
        if not m["own_augmented"]:
            tab[(m["crop"], m["cls"])][m["split"]] += 1
    for k, v in sorted(tab.items()):
        log(f"      {k[0]:7s} {k[1]:26s} train {v['train']:5d}  test {v['test']:4d}  val {v['val']:4d}")

    # ------------------------------------------------------------ STEP 4
    log("\n== STEP 4: final audit of the finished folders ==")
    fpaths = [out / m["path"] for m in manifest]
    fh = hash_files(fpaths, cache, args.workers, "final")
    cache_path.write_text(json.dumps(cache))
    M = [m for m, p in zip(manifest, fpaths) if p in fh]
    HF = np.array([fh[p][1] for p in fpaths if p in fh], dtype=np.uint64)
    fi, fj, fd = find_pairs(HF, args.dedup_thr)
    xc = xs = same = 0
    rows = []
    for i, j, d in zip(fi, fj, fd):
        a, b = M[i], M[j]
        cc = (a["crop"], a["cls"]) != (b["crop"], b["cls"])
        cs = a["split"] != b["split"]
        xc += cc
        xs += cs
        same += (not cc and not cs)
        if cc or cs:
            rows.append([d, a["path"], a["cls"], a["split"], b["path"], b["cls"], b["split"]])
    with open(out / "final_audit_flagged_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["phash_distance", "a_path", "a_class", "a_split", "b_path", "b_class", "b_split"])
        w.writerows(rows)
    log(f"   images audited: {len(M)}   pairs <= {args.dedup_thr}: {len(fi)}")
    log(f"   cross-class pairs     : {xc}")
    log(f"   cross-partition pairs : {xs}")
    log(f"   same-class same-split : {same} (expected: augmented copies of one image)")
    verdict = "PASS" if xc == 0 and xs == 0 else "REVIEW final_audit_flagged_pairs.csv"
    log(f"   RESULT: {verdict}")
    log(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Outputs in {out}")


if __name__ == "__main__":
    main()
