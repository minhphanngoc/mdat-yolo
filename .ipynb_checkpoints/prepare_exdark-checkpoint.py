"""Build a REAL low-light detection dataset from ExDark (Loh & Chan, CVIU 2019), same layout as prepare_data.py.

    python prepare_exdark.py --images exdark_raw/ExDark --annos data/exdark_annno/ExDark_Annno \
                             --out data/vocwx_paper_exdark

Level 0 is the real image exactly as captured. Levels 1..4 apply extra synthetic darkening *on top* of the real
image (mdat.weather.add_lowlight), so the severity sweep starts from real low light and goes darker.
Training / validation images use --train-levels (default "0" = real only).

Classes: the five of this project (People -> person, Car, Bus, Motorbike, Bicycle); boxes of the other seven ExDark
classes are dropped, images left without a target box are skipped. Split: seeded random 70/15/15 (like the paper).

ExDark annotation files (one per image, named '<image file name>.txt'):
    % bbGt version=3
    <Class> l t w h <7 unused columns>          (pixels; one line per object)
ExDark has no occlusion/truncation flags: occlusion is derived from box overlap by mdat.analysis and
truncation here = box touches the image border (a proxy; stated in the report).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from mdat.common import CLASS_NAMES, SEVERITY_DENSITY, severity_names
from mdat.weather import degrade

EXDARK_TO_ID = {"people": 0, "car": 1, "bus": 2, "motorbike": 3, "bicycle": 4}   # CLASS_NAMES order
assert [CLASS_NAMES[i] for i in range(5)] == ["person", "car", "bus", "motorbike", "bicycle"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


def index_images(root: Path) -> dict[str, Path]:
    """lower-case file name -> path, for every image below root (skips macOS '._' junk)."""
    idx = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT and not p.name.startswith("._"):
            idx.setdefault(p.name.lower(), p)
    return idx


def parse_anno(path: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        t = line.split()
        if len(t) < 5 or t[0].lower() not in EXDARK_TO_ID:
            continue
        try:
            l, tp, w, h = (float(v) for v in t[1:5])
        except ValueError:
            continue
        out.append((EXDARK_TO_ID[t[0].lower()], l, tp, w, h))
    return out


def collect(images: Path, annos: Path) -> list[dict]:
    idx = index_images(images)
    items, missing = [], 0
    for ap in sorted(annos.rglob("*.txt")):
        if ap.name.startswith("._"):
            continue
        img_name = ap.name[:-4]                         # strip the trailing '.txt'
        ip = idx.get(img_name.lower())
        if ip is None:
            missing += 1
            continue
        raw = parse_anno(ap)
        if raw:
            items.append({"image": str(ip), "id": Path(img_name).stem, "raw": raw})
    print(f"{len(items)} images with at least one target box ({missing} annotation files had no matching image)")
    return items


def finish(items: list[dict]) -> list[dict]:
    """Read each image once to get its size and turn the raw boxes into xyxy + flags."""
    keep = []
    for it in items:
        img = cv2.imread(it["image"])
        if img is None:
            continue
        h, w = img.shape[:2]
        objs = []
        for cls, l, t, bw, bh in raw_boxes(it):
            x1, y1, x2, y2 = max(0.0, l), max(0.0, t), min(float(w), l + bw), min(float(h), t + bh)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            border = x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2
            objs.append({"cls": cls, "xyxy": [x1, y1, x2, y2], "truncated": int(border), "occluded": 0})
        if objs:
            keep.append({"image": it["image"], "id": it["id"], "year": "exdark", "objects": objs})
    return keep


def raw_boxes(it):
    return it["raw"]


def write_labels(path: Path, objs: list[dict], w: int, h: int) -> None:
    lines = []
    for o in objs:
        x1, y1, x2, y2 = o["xyxy"]
        lines.append(f"{o['cls']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path.write_text("\n".join(lines) + "\n")


def build_split(out: Path, name: str, items: list[dict], level_for, seed: int) -> list[dict]:
    img_dir, lab_dir = out / "images" / name, out / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for n, it in enumerate(items):
        img = cv2.imread(it["image"])
        h, w = img.shape[:2]
        level = level_for(n)
        res = img if level == 0 else degrade(img, "dark", SEVERITY_DENSITY[level], seed=seed + n)
        key = f"{it['year']}_{it['id']}"
        cv2.imwrite(str(img_dir / f"{key}.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_labels(lab_dir / f"{key}.txt", it["objects"], w, h)
        meta.append({"id": key, "width": w, "height": h, "level": level, "objects": it["objects"]})
        if (n + 1) % 250 == 0:
            print(f"  {name}: {n + 1}/{len(items)}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with the ExDark class folders (…/ExDark)")
    ap.add_argument("--annos", required=True, help="folder with the annotation class folders (…/ExDark_Annno)")
    ap.add_argument("--out", default="data/vocwx_paper_exdark")
    ap.add_argument("--train-levels", default="0", help="levels for train/val images; 0 = real as captured")
    ap.add_argument("--max-images", type=int, default=0, help="use only this many images (quick tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already exists and is not empty - delete it or pass --out somewhere else.")
    pool = finish(collect(Path(args.images), Path(args.annos)))
    if not pool:
        sys.exit("no usable images - check --images / --annos")
    random.Random(args.seed).shuffle(pool)
    if args.max_images:
        pool = pool[:args.max_images]
    n = len(pool)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    train, val, test = pool[:n_train], pool[n_train:n_train + n_val], pool[n_train + n_val:]
    counts = np.bincount([o["cls"] for it in pool for o in it["objects"]], minlength=5)
    print(f"{n} images: train {len(train)}  val {len(val)}  test {len(test)};  objects per class "
          + ", ".join(f"{c} {k}" for c, k in zip(CLASS_NAMES, counts)))

    allowed = sorted({int(t) for t in args.train_levels.split(",") if t.strip() != ""})
    if not allowed or min(allowed) < 0 or max(allowed) >= len(SEVERITY_DENSITY):
        sys.exit(f"--train-levels values must be in 0..{len(SEVERITY_DENSITY) - 1}")
    names = severity_names("dark")
    lvl_rng = np.random.default_rng(args.seed)
    levels = {"train": lvl_rng.choice(allowed, len(train)), "val": lvl_rng.choice(allowed, len(val))}
    build_split(out, "train", train, lambda i: int(levels["train"][i]), args.seed)
    build_split(out, "val", val, lambda i: int(levels["val"][i]), args.seed + 10_000)
    test_meta = None
    for lvl, nm in enumerate(names):
        print(f"test level {lvl} ({'real as captured' if lvl == 0 else 'extra darkening: ' + nm})")
        m = build_split(out, f"test_s{lvl}", test, lambda i, l=lvl: l, args.seed + 20_000)
        test_meta = test_meta or m
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / "test.json").write_text(json.dumps(
        [{k: v for k, v in rec.items() if k != "level"} for rec in test_meta]))
    (out / "info.json").write_text(json.dumps({
        "condition": "dark", "source": "exdark", "train_levels": allowed, "n_train": len(train),
        "n_val": len(val), "n_test": len(test)}))
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "names": dict(enumerate(CLASS_NAMES))}, sort_keys=False))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
