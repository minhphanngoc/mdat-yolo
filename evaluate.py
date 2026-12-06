"""Evaluate every trained variant at every severity of one condition (fog, dark or rain), with small / occluded / truncated slices.

    python evaluate.py                          # all checkpoints found in runs/
    python evaluate.py --variants baseline full --severities 0 2 4
    python evaluate.py --use-cache              # reuse saved predictions, recompute metrics only

Writes to results/: metrics.csv, summary.csv, report.md, map_vs_severity.png,
ablation_drop.png, slice_map.png and qualitative/*.jpg (baseline vs full on hard cases).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mdat.analysis import SLICES, Evaluator, ImageGT, compute_object_flags, hard_matches
from mdat.common import CLASS_NAMES, CONDITION_LABEL, CONDITIONS, SEVERITY_NAMES, pick_device, severity_names
from mdat.variants import PAPER_ABLATION, discover_checkpoints, parse_variant

# Biswas et al., Sci Rep 16, 12624 (2026): Table 8 (VOC-Foggy, mAP@0.5 %) and Table 10 (mAP@[.5:.95] %).
PAPER_VOC_FOGGY = {"od0dw0tr0": 63.00, "od0dw1tr0": 63.20, "od0dw1tr1": 63.50, "od0dw0tr1": 63.40,
                   "od1dw0tr0": 63.60, "od1dw1tr0": 63.80, "od1dw1tr1": 65.14}
PAPER_VOC_FOGGY_5095 = {"od0dw0tr0": 47.8, "od1dw1tr1": 49.6}
# Table 8 also reports ExDark (real low-light photos) and Rainy (real rain photos); they are the paper's
# counterparts of our synthetic "dark" and "rain" conditions.
PAPER_EXDARK = {"od0dw0tr0": 73.50, "od0dw1tr0": 73.80, "od0dw1tr1": 74.10, "od0dw0tr1": 74.40,
                "od1dw0tr0": 74.70, "od1dw1tr0": 75.00, "od1dw1tr1": 77.40}
PAPER_RAINY = {"od0dw0tr0": 46.50, "od0dw1tr0": 47.00, "od0dw1tr1": 47.50, "od0dw0tr1": 46.80,
               "od1dw0tr0": 47.20, "od1dw1tr0": 47.80, "od1dw1tr1": 49.00}
PAPER_BY_CONDITION = {"fog": ("VOC-Foggy", PAPER_VOC_FOGGY), "dark": ("ExDark", PAPER_EXDARK),
                      "rain": ("Rainy", PAPER_RAINY)}
COND_LABEL = CONDITION_LABEL["fog"]      # set in main() from the dataset (fog / dark / rain)
PAPER_LEVELS = (1, 2, 3)   # light / medium / heavy: the three fog densities of the paper's VOC-Foggy set
IOU_THRS = np.linspace(0.5, 0.95, 10)

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


# ----------------------------------------------------------------------------- data
def load_ground_truth(data_root: Path, small_px: float, overlap_thr: float):
    meta = json.loads((data_root / "meta" / "test.json").read_text())
    gts = []
    for m in meta:
        objs = m["objects"]
        boxes = np.array([o["xyxy"] for o in objs], float).reshape(-1, 4)
        flags = compute_object_flags(
            boxes, [o["truncated"] for o in objs], [o["occluded"] for o in objs], m["width"], m["height"],
            small_px=small_px, overlap_thr=overlap_thr)
        gts.append(ImageGT(boxes, np.array([o["cls"] for o in objs], int), flags))
    return meta, gts


def to_array(result) -> np.ndarray:
    b = result.boxes
    if b is None or len(b) == 0:
        return np.zeros((0, 6))
    return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1)


def predict_all(model, files, imgsz, device, chunk=16):
    preds = []
    for i in range(0, len(files), chunk):
        for r in model.predict([str(f) for f in files[i:i + chunk]], imgsz=imgsz, conf=0.001, iou=0.6,
                               max_det=300, device=device, verbose=False):
            preds.append(to_array(r))
    return preds


def measure_fps(model, files, imgsz, device, n=200, warmup=20):
    """End-to-end per-image speed (pre-process + inference + NMS), batch size 1, conf 0.25."""
    times = []
    for f in (list(files) * 3)[: n + warmup]:
        r = model.predict(str(f), imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        times.append(sum(r.speed.values()))
    ms = float(np.mean(times[warmup:]))
    return 1000.0 / ms, ms


# ----------------------------------------------------------------------------- reporting
def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                      for v in r) + " |")
    return "\n".join(rows)


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def plot_map_vs_severity(metrics, label_of, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    d = metrics[metrics["slice"] == "all"]
    for i, (key, g) in enumerate(d.groupby("variant")):
        g = g.sort_values("severity")
        ax.plot(g["severity"], g["map50"], marker="o", lw=2.2 if "od1dw1tr1" == key else 1.4,
                color=OKABE_ITO[i % len(OKABE_ITO)], label=label_of[key])
    ax.set_xticks(range(len(SEVERITY_NAMES)), SEVERITY_NAMES)
    ax.set_xlabel(COND_LABEL)
    ax.set_ylabel("mAP@0.5")
    ax.set_title(f"Detection accuracy vs. {COND_LABEL}")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_ablation_drop(metrics, label_of, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = metrics[metrics["slice"] == "all"].pivot(index="severity", columns="variant", values="map50")
    if "od1dw1tr1" not in d:
        return
    drops = {k: (d["od1dw1tr1"] - d[k]) * 100 for k in d.columns
             if k not in ("od1dw1tr1", "od0dw0tr0") and sum(map(int, filter(str.isdigit, k))) == 2}
    if not drops:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    w = 0.8 / len(drops)
    for i, (k, vals) in enumerate(drops.items()):
        ax.bar(np.arange(len(vals)) + i * w - 0.4 + w / 2, vals.values, w, label=label_of[k],
               color=OKABE_ITO[(i + 1) % len(OKABE_ITO)])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(d.index)), [SEVERITY_NAMES[i] for i in d.index])
    ax.set_xlabel(COND_LABEL)
    ax.set_ylabel("mAP@0.5 drop vs. full model (points)")
    ax.set_title("What each module contributes (higher bar = module matters more)")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_slices(metrics, label_of, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in ("od0dw0tr0", "od1dw1tr1") if k in set(metrics["variant"])]
    if not keys:
        return
    slices = [s for s in ("all", "small", "occluded") if s in set(metrics["slice"])]
    fig, axes = plt.subplots(1, len(slices), figsize=(4.2 * len(slices), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, slices):
        for i, k in enumerate(keys):
            g = metrics[(metrics["variant"] == k) & (metrics["slice"] == s)].sort_values("severity")
            ax.plot(g["severity"], g["map50"], marker="o", color=OKABE_ITO[i], label=label_of[k])
        ax.set_title(s)
        ax.set_xticks(range(len(SEVERITY_NAMES)), SEVERITY_NAMES, rotation=30)
        style_axes(ax)
    axes[0].set_ylabel("mAP@0.5")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def draw(img, gt: ImageGT, pred: np.ndarray, conf_thr: float, title: str):
    img = img.copy()
    for b, hard in zip(gt.boxes, gt.in_slice("small") | gt.in_slice("occluded")):
        color = (0, 200, 0) if hard else (120, 120, 120)
        cv2.rectangle(img, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), color, 1)
    for p in pred[pred[:, 4] >= conf_thr]:
        cv2.rectangle(img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 0, 255), 2)
        cv2.putText(img, f"{CLASS_NAMES[int(p[5])]} {p[4]:.2f}", (int(p[0]), max(int(p[1]) - 4, 36)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (255, 255, 255), -1)
    cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def qualitative(out_dir, data_root, meta, gts, p_base, p_full, severity, conf_thr, k):
    """Save side-by-side images where full vs baseline differ most on small/occluded objects."""
    diff = []
    for i, gt in enumerate(gts):
        nb = hard_matches(p_base[i], gt, "small", conf_thr) + hard_matches(p_base[i], gt, "occluded", conf_thr)
        nf = hard_matches(p_full[i], gt, "small", conf_thr) + hard_matches(p_full[i], gt, "occluded", conf_thr)
        diff.append(nf - nb)
    order = np.argsort(diff)
    picks = [("win", i) for i in order[::-1][:k] if diff[i] > 0] + [("loss", i) for i in order[:k] if diff[i] < 0]
    qdir = out_dir / "qualitative"
    qdir.mkdir(parents=True, exist_ok=True)
    for tag, i in picks:
        img = cv2.imread(str(data_root / "images" / f"test_s{severity}" / f"{meta[i]['id']}.jpg"))
        left = draw(img, gts[i], p_base[i], conf_thr, "baseline")
        right = draw(img, gts[i], p_full[i], conf_thr, "MDAT-YOLO")
        cv2.imwrite(str(qdir / f"{tag}_{SEVERITY_NAMES[severity]}_{meta[i]['id']}.jpg"), np.hstack([left, right]))
    return len([p for p in picks if p[0] == "win"]), len([p for p in picks if p[0] == "loss"])


# ----------------------------------------------------------------------------- main
def main() -> None:
    global SEVERITY_NAMES, COND_LABEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data/vocfog")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--variants", nargs="*", default=None, help="default: every checkpoint found in runs/")
    ap.add_argument("--severities", nargs="+", type=int, default=list(range(len(SEVERITY_NAMES))))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--conf-thr", type=float, default=0.25, help="threshold for recall and qualitative picks")
    ap.add_argument("--small-px", type=float, default=64.0, help="'small' = sqrt(box area) below this at 640 px (VOC objects are large; 32 leaves too few)")
    ap.add_argument("--overlap-thr", type=float, default=0.3, help="'occluded' if another GT covers this fraction")
    ap.add_argument("--qual-severity", type=int, default=3)
    ap.add_argument("--qual-k", type=int, default=6)
    ap.add_argument("--fps-images", type=int, default=200)
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--condition", default=None, choices=list(CONDITIONS),
                    help="fog / dark / rain; default: read from <data-root>/info.json, else fog")
    args = ap.parse_args()

    cond = args.condition
    info_file = Path(args.data_root) / "info.json"
    if cond is None:
        cond = json.loads(info_file.read_text()).get("condition", "fog") if info_file.exists() else "fog"
    SEVERITY_NAMES, COND_LABEL = severity_names(cond), CONDITION_LABEL[cond]
    paper_name, paper_map = PAPER_BY_CONDITION[cond]
    print(f"condition: {cond}")

    from ultralytics import YOLO

    data_root, out = Path(args.data_root), Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    ckpts = discover_checkpoints(args.runs)
    if args.variants:
        wanted = [parse_variant(v).key for v in args.variants]
        ckpts = {k: v for k, v in ckpts.items() if k in wanted}
    if not ckpts:
        raise SystemExit(f"No checkpoints found in {args.runs}/ - run train.py first.")
    label_of = {k: parse_variant(k).label for k in ckpts}
    print("variants:", ", ".join(f"{label_of[k]} [{k}]" for k in ckpts))

    meta, gts = load_ground_truth(data_root, args.small_px, args.overlap_thr)
    n_hard = {s: int(sum(g.in_slice(s).sum() for g in gts)) for s in SLICES}
    print(f"test images: {len(meta)}  GT objects per slice: {n_hard}")

    rows, summary, all_preds = [], [], {}
    for key, ckpt in ckpts.items():
        print(f"\n--- {label_of[key]} ---")
        model = YOLO(str(ckpt))
        params = sum(p.numel() for p in model.model.parameters())
        for sev in args.severities:
            cache = out / "cache" / f"{key}_s{sev}.pkl"
            if args.use_cache and cache.exists():
                preds = pickle.loads(cache.read_bytes())
            else:
                files = [data_root / "images" / f"test_s{sev}" / f"{m['id']}.jpg" for m in meta]
                t0 = time.time()
                preds = predict_all(model, files, args.imgsz, device)
                cache.write_bytes(pickle.dumps(preds))
                print(f"  severity {sev} ({SEVERITY_NAMES[sev]}): predicted {len(files)} images in {time.time() - t0:.0f}s")
            all_preds[(key, sev)] = preds
            ev = Evaluator(len(CLASS_NAMES))
            for p, g in zip(preds, gts):
                ev.add_image(p, g)
            evs = [Evaluator(len(CLASS_NAMES), slices=("all",), iou_thr=float(t)) for t in IOU_THRS]
            for e in evs:
                for p, g in zip(preds, gts):
                    e.add_image(p, g)
            map5095 = float(np.nanmean([e.map50("all") for e in evs]))
            for s in SLICES:
                rows.append({"variant": key, "severity": sev, "slice": s, "map50": ev.map50(s),
                             "map5095": map5095 if s == "all" else float("nan"),
                             f"recall@{args.conf_thr}": ev.recall_at(s, args.conf_thr), "n_gt": ev.n_gt(s)})
        mid = args.severities[len(args.severities) // 2]
        files = [data_root / "images" / f"test_s{mid}" / f"{m['id']}.jpg" for m in meta]
        fps, ms = measure_fps(model, files, args.imgsz, device, n=args.fps_images)
        summary.append({"variant": key, "label": label_of[key], "params_M": params / 1e6, "fps": fps, "ms_per_img": ms})
        print(f"  params {params / 1e6:.2f} M, {fps:.1f} FPS ({ms:.1f} ms/img, device={device})")

    metrics = pd.DataFrame(rows)
    summ = pd.DataFrame(summary)
    metrics.to_csv(out / "metrics.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)

    plot_map_vs_severity(metrics, label_of, out / "map_vs_severity.png")
    plot_ablation_drop(metrics, label_of, out / "ablation_drop.png")
    plot_slices(metrics, label_of, out / "slice_map.png")

    n_win = n_loss = 0
    if "od0dw0tr0" in ckpts and "od1dw1tr1" in ckpts and args.qual_severity in args.severities:
        n_win, n_loss = qualitative(out, data_root, meta, gts, all_preds[("od0dw0tr0", args.qual_severity)],
                                    all_preds[("od1dw1tr1", args.qual_severity)], args.qual_severity,
                                    args.conf_thr, args.qual_k)

    # ---- markdown report
    rc = f"recall@{args.conf_thr}"
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
    except Exception:
        gpu = "unknown"
    lines = ["# Results", "", f"{len(meta)} test images, device `{device}` ({gpu}). GT objects per slice: {n_hard}.", ""]
    keyed = [parse_variant(v).key for v in PAPER_ABLATION]
    order = sorted(ckpts, key=lambda k: (keyed.index(k) if k in keyed else len(keyed), k))   # paper's Table 8 order
    lv = [x for x in PAPER_LEVELS if x in args.severities]
    if lv:
        head = []
        for k in order:
            a = metrics[(metrics.variant == k) & (metrics["slice"] == "all") & (metrics.severity.isin(lv))]
            row = {"model": label_of[k], "paper id": parse_variant(k).letters,
                   "mAP@0.5 (ours, %)": 100 * a.map50.mean(), "mAP@[.5:.95] (ours, %)": 100 * a.map5095.mean()}
            row[f"mAP@0.5 (paper, {paper_name}, %)"] = paper_map.get(k, float("nan"))
            if cond == "fog":
                row["mAP@[.5:.95] (paper, %)"] = PAPER_VOC_FOGGY_5095.get(k, float("nan"))
            head.append(row)
        names = ", ".join(SEVERITY_NAMES[x] for x in lv)
        lines += [f"## Paper-style summary ({cond}; mean over levels: {names})", "",
                  md_table(pd.DataFrame(head), "{:.2f}"), "",
                  f"Paper columns are Table 8 / Table 10 of Biswas et al. ({paper_name}"
                  + ("" if cond == "fog" else ", a real dataset; ours is synthetic") + "). Absolute values are not comparable "
                  "(different generator, data, schedule); compare the *differences between rows*.", ""]
    for s in SLICES:
        piv = metrics[metrics["slice"] == s].pivot(index="variant", columns="severity", values="map50").loc[order]
        piv.columns = [SEVERITY_NAMES[c] for c in piv.columns]
        piv.insert(0, "model", [label_of[k] for k in piv.index])
        lines += [f"## mAP@0.5 - {s} objects", "", md_table(piv.reset_index(drop=True)), ""]
    s_tab = summ.set_index("variant").loc[order].reset_index()[["label", "params_M", "fps", "ms_per_img"]]
    s_tab = s_tab.rename(columns={"label": "model"})
    lines += ["## Size and speed", "", md_table(s_tab, "{:.2f}"), "",
              "FPS is end-to-end per image (pre-process + inference + NMS), batch 1, on the GPU above; only compare FPS measured on the same GPU type.", ""]
    for s in ("small", "occluded"):
        piv = metrics[metrics["slice"] == s].pivot(index="variant", columns="severity", values=rc).loc[order]
        piv.columns = [SEVERITY_NAMES[c] for c in piv.columns]
        piv.insert(0, "model", [label_of[k] for k in piv.index])
        lines += [f"## {rc} - {s} objects", "", md_table(piv.reset_index(drop=True)), ""]
    if n_win or n_loss:
        lines += [f"Qualitative examples (severity {SEVERITY_NAMES[args.qual_severity]}): {n_win} where MDAT-YOLO "
                  f"finds more hard objects than the baseline and {n_loss} where it finds fewer, in "
                  f"`{out / 'qualitative'}`. Green = hard GT (small/occluded), grey = other GT, red = detections.", ""]
    (out / "report.md").write_text("\n".join(lines))
    print(f"\nwrote {out}/report.md, metrics.csv, summary.csv and plots")


if __name__ == "__main__":
    main()
