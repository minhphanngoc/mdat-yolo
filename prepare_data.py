"""Build the foggy vehicle/pedestrian dataset from Pascal VOC (YOLO format + metadata).

    python prepare_data.py                    # VOC2007 only (~900 MB download), defaults below
    python prepare_data.py --use-2012         # also VOC2012 trainval (+1.9 GB) for more data
    python prepare_data.py --voc-root path/to/VOCdevkit   # reuse an existing download
    python prepare_data.py --paper-split --fog-method paper --train-levels 1,2,3
                                              # the paper's VOC-Foggy recipe: VOC2012 trainval, 70/20/10 split
    python prepare_data.py --condition dark   # low-light version (also: --condition rain); default is fog

Output (default ``data/vocfog``):
    images/train, images/val          level drawn at random per image from --train-levels (default 0..4)
    images/test_s0 ... test_s4        the SAME test images at each severity (0 = unchanged .. 4 = strongest)
    labels/<same names>               YOLO txt labels
    meta/test.json                    per-object flags (small / occluded / truncated) for analysis
    info.json                         which condition (fog / dark / rain) this dataset holds
    data.yaml                         Ultralytics dataset file
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from mdat.common import CLASS_NAMES, CONDITIONS, SEVERITY_DENSITY, VOC_TO_ID, severity_names
from mdat.weather import degrade

BASE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
ARCHIVES = {
    "2007_trainval": "VOCtrainval_06-Nov-2007.zip",
    "2007_test": "VOCtest_06-Nov-2007.zip",
    "2012_trainval": "VOCtrainval_11-May-2012.zip",
}


def download(name: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / ARCHIVES[name]
    if not zpath.exists():
        print(f"downloading {ARCHIVES[name]} ...")
        last = [-1]

        def hook(b, bs, total):
            pct = int(100 * b * bs / total) if total > 0 else 0
            if pct != last[0] and pct % 5 == 0:
                last[0] = pct
                print(f"  {pct}%", end="\r", flush=True)

        urllib.request.urlretrieve(BASE + ARCHIVES[name], zpath, hook)
        print()
    return zpath


def extract(zpath: Path, root: Path) -> None:
    marker = root / f".{zpath.stem}.done"
    if marker.exists():
        return
    print(f"extracting {zpath.name} ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    marker.write_text("ok")


def find_voc_dirs(root: Path) -> dict[str, Path]:
    """Locate VOC2007 / VOC2012 folders anywhere below ``root``."""
    found = {}
    for year in ("2007", "2012"):
        for p in root.rglob(f"VOC{year}"):
            if (p / "Annotations").is_dir():
                found[year] = p
                break
    return found


def parse_annotation(xml_path: Path) -> dict | None:
    """Return the target-class objects of one VOC image (difficult objects are dropped)."""
    tree = ET.parse(xml_path).getroot()
    objs = []
    for o in tree.iter("object"):
        name = o.findtext("name", "").strip()
        if name not in VOC_TO_ID or int(o.findtext("difficult", "0") or 0) == 1:
            continue
        bb = o.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax"))
        objs.append({
            "cls": VOC_TO_ID[name],
            "xyxy": [x1 - 1.0, y1 - 1.0, x2, y2],        # VOC is 1-based
            "truncated": int(o.findtext("truncated", "0") or 0),
            "occluded": int(o.findtext("occluded", "0") or 0),   # absent in some VOC years -> 0
        })
    return {"id": xml_path.stem, "objects": objs} if objs else None


def collect(voc: Path, split: str) -> list[dict]:
    ids = (voc / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    items = []
    for i in ids:
        rec = parse_annotation(voc / "Annotations" / f"{i}.xml")
        if rec:
            rec["image"] = str(voc / "JPEGImages" / f"{i}.jpg")
            rec["year"] = voc.name
            items.append(rec)
    return items


def write_labels(path: Path, objs: list[dict], w: int, h: int) -> None:
    lines = []
    for o in objs:
        x1, y1, x2, y2 = o["xyxy"]
        cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{o['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + "\n")


def build_split(out: Path, name: str, items: list[dict], level_for, method: str, seed: int,
                condition: str = "fog") -> list[dict]:
    img_dir, lab_dir = out / "images" / name, out / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for n, it in enumerate(items):
        img = cv2.imread(it["image"])
        h, w = img.shape[:2]
        level = level_for(n)
        foggy = degrade(img, condition, SEVERITY_DENSITY[level], fog_method=method, seed=seed + n)
        key = f"{it['year']}_{it['id']}"
        cv2.imwrite(str(img_dir / f"{key}.jpg"), foggy, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_labels(lab_dir / f"{key}.txt", it["objects"], w, h)
        meta.append({"id": key, "width": w, "height": h, "level": level, "objects": it["objects"]})
        if (n + 1) % 250 == 0:
            print(f"  {name}: {n + 1}/{len(items)}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/vocfog")
    ap.add_argument("--download-dir", default="data/_voc_download")
    ap.add_argument("--voc-root", default=None, help="folder containing VOC2007 (and optionally VOC2012)")
    ap.add_argument("--use-2012", action="store_true", help="add VOC2012 trainval to the training pool")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--train-levels", default="0,1,2,3,4",
                    help="fog severities (0=clear..4=dense) drawn at random for train/val images; e.g. '0' = clear "
                         "only, for a train-clear / test-foggy robustness experiment. Test splits always cover all 5.")
    ap.add_argument("--paper-split", action="store_true",
                    help="paper's VOC-Foggy setup: split VOC2012 trainval 70/20/10 into train/val/test (needs the 1.9 GB "
                         "VOC2012 download, ignores VOC2007 and --n-*)")
    ap.add_argument("--max-images", type=int, default=0, help="with --paper-split: use only this many images (quick tests)")
    ap.add_argument("--condition", default="fog", choices=list(CONDITIONS),
                    help="degradation to apply: fog (default), dark (low light) or rain")
    ap.add_argument("--fog-method", default="scattering", choices=["scattering", "mask", "paper"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--download-only", action="store_true", help="fetch + extract VOC, then stop (for login nodes)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already exists and is not empty - delete it or pass --out somewhere else.")

    if args.voc_root:
        root = Path(args.voc_root)
    else:
        root = Path(args.download_dir)
        if args.paper_split:
            names = ["2012_trainval"]
        else:
            names = ["2007_trainval", "2007_test"] + (["2012_trainval"] if args.use_2012 else [])
        for n in names:
            extract(download(n, root), root)
        if args.download_only:
            print(f"VOC downloaded and extracted under {root}")
            return
    voc = find_voc_dirs(root)
    rng = random.Random(args.seed)
    if args.paper_split:
        if "2012" not in voc:
            sys.exit("VOC2012 not found; --paper-split needs it (drop --voc-root to download it).")
        pool = collect(voc["2012"], "trainval")
        rng.shuffle(pool)
        if args.max_images:
            pool = pool[:args.max_images]
        n = len(pool)
        n_train, n_val = int(0.7 * n), int(0.2 * n)
        train, val, test = pool[:n_train], pool[n_train:n_train + n_val], pool[n_train + n_val:]
        print(f"paper split of {n} VOC2012 trainval images with target objects (70/20/10)")
    else:
        if "2007" not in voc:
            sys.exit("VOC2007 not found; it is needed for the test split.")
        pool = collect(voc["2007"], "trainval")
        if args.use_2012 and "2012" in voc:
            pool += collect(voc["2012"], "trainval")
        test_pool = collect(voc["2007"], "test")
        rng.shuffle(pool)
        rng.shuffle(test_pool)
        n_train, n_val = args.n_train, args.n_val
        if n_train + n_val > len(pool):
            print(f"warning: only {len(pool)} images available for train+val; shrinking.")
            n_val = min(n_val, len(pool) // 5)
            n_train = len(pool) - n_val
        n_test = min(args.n_test, len(test_pool))
        train, val, test = pool[:n_train], pool[n_train:n_train + n_val], test_pool[:n_test]
    print(f"train {len(train)}  val {len(val)}  test {len(test)} images")

    try:
        allowed = sorted({int(t) for t in args.train_levels.split(",") if t.strip() != ""})
    except ValueError:
        sys.exit(f"--train-levels must be comma-separated integers, got {args.train_levels!r}")
    if not allowed or min(allowed) < 0 or max(allowed) >= len(SEVERITY_DENSITY):
        sys.exit(f"--train-levels values must be in 0..{len(SEVERITY_DENSITY) - 1}, got {args.train_levels!r}")
    names = severity_names(args.condition)
    print(f"condition: {args.condition}   train/val levels: {[names[i] for i in allowed]}")
    lvl_rng = np.random.default_rng(args.seed)
    levels = {"train": lvl_rng.choice(allowed, len(train)), "val": lvl_rng.choice(allowed, len(val))}
    build_split(out, "train", train, lambda n: int(levels["train"][n]), args.fog_method, args.seed, args.condition)
    build_split(out, "val", val, lambda n: int(levels["val"][n]), args.fog_method, args.seed + 10_000, args.condition)

    test_meta = None
    for lvl, nm in enumerate(names):
        print(f"test severity {lvl} ({nm})")
        m = build_split(out, f"test_s{lvl}", test, lambda n, l=lvl: l, args.fog_method, args.seed + 20_000, args.condition)
        test_meta = test_meta or m
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / "test.json").write_text(json.dumps(
        [{k: v for k, v in rec.items() if k != "level"} for rec in test_meta]))

    (out / "info.json").write_text(json.dumps({
        "condition": args.condition, "train_levels": allowed, "fog_method": args.fog_method,
        "n_train": len(train), "n_val": len(val), "n_test": len(test), "paper_split": bool(args.paper_split)}))
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(CLASS_NAMES)),
    }, sort_keys=False))
    print(f"done -> {out}  (data.yaml written)")


if __name__ == "__main__":
    main()
