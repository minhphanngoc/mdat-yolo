import re
s = open("train.py").read()
s = s.replace('''    ap.add_argument("--imgsz", type=int, default=640)''',
'''    ap.add_argument("--stop-on", default="fitness", choices=["fitness", "val_loss"],
                    help="early-stopping signal: Ultralytics fitness (mAP) or validation loss (the paper)")
    ap.add_argument("--imgsz", type=int, default=640)''', 1)
s = s.replace('''        model.train(
            trainer=trainer, data=args.data, epochs=args.epochs, patience=args.patience,''',
'''        patience = args.patience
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
            trainer=trainer, data=args.data, epochs=args.epochs, patience=patience,''', 1)
open("train.py", "w").write(s)
