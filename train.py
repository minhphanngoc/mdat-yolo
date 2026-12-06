"""Train the baseline, the full MDAT-YOLO and the leave-one-module-out ablations.

    python train.py                              # the paper's 7 ablation rows (Table 8)
    python train.py --variants loo               # leave-one-module-out: baseline, full, no_od, no_dw, no_tr
    python train.py --variants baseline full     # just two
    python train.py --variants od1dw0tr1 --epochs 5 --device cpu   # raw key, quick smoke test
    # the paper's schedule (random init, 300 epochs, early stop after 10, lr 0.001):
    python train.py --variants core --scratch --epochs 300 --patience 10 --lr0 0.001 --optimizer AdamW

By default every variant starts from the same pretrained YOLOv5u checkpoint; layers whose name and
shape are unchanged inherit its weights (partial transfer), the new modules start from scratch.
Results land in runs/<variant key>/ (e.g. runs/od1dw1tr1/weights/best.pt).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from mdat.common import pick_device
from mdat.variants import DEFAULT_ABLATION, VARIANT_SETS, parse_variant


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/vocfog/data.yaml")
    ap.add_argument("--variants", nargs="+", default=DEFAULT_ABLATION,
                    help="aliases (baseline full no_od ...), raw keys (od1dw0tr1) or a set name: "
                         + ", ".join(VARIANT_SETS))
    ap.add_argument("--base", default="yolov5su", help="yolov5nu (fast) or yolov5su (paper-sized); .pt is added")
    ap.add_argument("--scratch", action="store_true", help="train from random init instead of pretrained weights")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--stop-on", default="fitness", choices=["fitness", "val_loss"],
                    help="early-stopping signal: Ultralytics fitness (mAP) or validation loss (the paper)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--od-kernels", type=int, default=4)
    ap.add_argument("--layout", default="paper", choices=["paper", "legacy"],
                    help="where the modules go: 'paper' = Fig. 3 of the paper, 'legacy' = my first interpretation")
    ap.add_argument("--inner-iou", type=float, default=None, metavar="RATIO",
                    help="use an Inner-IoU box loss with this ratio (e.g. 0.75) for every variant (paper: Inner-EIoU)")
    ap.add_argument("--od-all-bottlenecks", action="store_true", help="legacy layout only: ODConv++ in every bottleneck")
    ap.add_argument("--dw-attention", default="eca", choices=["eca", "se", "none"])
    ap.add_argument("--tr-stable", action=argparse.BooleanOptionalAction, default=True,
                    help="C3TR with pre-LayerNorm + zero-init residual branches (on by default: the plain YOLOv5 "
                         "transformer layer does not train from random init; --no-tr-stable restores it)")
    ap.add_argument("--optimizer", default=None, help="SGD, Adam, AdamW, ... (default: Ultralytics 'auto')")
    ap.add_argument("--no-amp", action="store_true", help="fp32 training (use if a variant hits NaN losses from scratch)")
    ap.add_argument("--lr0", type=float, default=None, help="override the initial learning rate (default: Ultralytics' 0.01)")
    ap.add_argument("--force", action="store_true", help="retrain even if best.pt exists")
    args = ap.parse_args()
    if len(args.variants) == 1 and args.variants[0] in VARIANT_SETS:
        args.variants = list(VARIANT_SETS[args.variants[0]])

    from ultralytics import YOLO
    from mdat.surgery import make_trainer

    import torch.multiprocessing as mp
    mp.set_sharing_strategy("file_system") 

    runs = Path(args.runs).resolve()
    device = pick_device(args.device)
    print(f"device: {device}")

    for name in args.variants:
        v = parse_variant(name)
        best = runs / v.key / "weights" / "best.pt"
        if best.exists() and not args.force:
            print(f"[skip] {v.label} ({v.key}) already trained -> {best}")
            continue
        print(f"\n=== {v.label}  ({v.key}) ===")
        model = YOLO(f"{args.base}.yaml" if args.scratch else f"{args.base}.pt")
        trainer = make_trainer(v, od_kernels=args.od_kernels, od_last_only=not args.od_all_bottlenecks,
                               dw_attention=args.dw_attention, tr_stable=args.tr_stable, layout=args.layout,
                               inner_iou=args.inner_iou)
        extra = {}
        if args.no_amp:
            extra["amp"] = False
        if args.lr0 is not None:
            extra["lr0"] = args.lr0
        if args.optimizer:
            extra["optimizer"] = args.optimizer
        patience = args.patience
        if args.stop_on == "val_loss":  # stop when validation loss has not improved for `patience` epochs
            state = {"best": float("inf"), "bad": 0}

            def _stop_on_val_loss(tr, _s=state, _p=args.patience):
                m = tr.metrics
                vl = sum(float(m[k]) for k in ("val/box_loss", "val/cls_loss", "val/dfl_loss") if k in m)
                if vl < _s["best"]:
                    _s["best"], _s["bad"] = vl, 0
                else:
                    _s["bad"] += 1
                    if _s["bad"] >= _p:
                        tr.stop = True
                        print(f"[val-loss early stop] no improvement for {_p} epochs")

            model.add_callback("on_fit_epoch_end", _stop_on_val_loss)
            patience = args.epochs + 1  # switch off Ultralytics' own mAP-based stopping
        model.train(
            trainer=trainer, data=args.data, epochs=args.epochs, patience=patience, imgsz=args.imgsz,
            batch=args.batch, device=device, workers=args.workers, seed=args.seed, deterministic=False,
            project=str(runs), name=v.key, exist_ok=True, plots=False, **extra,
        )
        if not best.exists():  # some Ultralytics versions nest the run folder; copy best.pt to the expected place
            src = Path(model.trainer.best)
            best.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, best)
        print(f"saved {best}")


if __name__ == "__main__":
    main()
