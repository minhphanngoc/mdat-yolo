"""Interactive demo: add synthetic fog, darkness or rain to a road photo and compare detectors side by side.

    python demo.py                                    # models in ./runs, then open http://127.0.0.1:7860
    python demo.py --runs fog=runs_full_fog dark=runs_full_dark rain=runs_full_rain
                                                      # a different set of trained models per condition

Left result = baseline YOLO. Right result = whichever module combination you switch on.
Each combination is a separately trained model (runs/<key>/weights/best.pt): a module cannot be
"switched off" inside a network that was trained with it, so the toggles pick the matching
ablation checkpoint. Combinations you have not trained are reported as unavailable.
Runs on macOS and Windows (CUDA, Apple MPS or CPU, chosen automatically).
"""
from __future__ import annotations

import argparse

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from mdat.common import CONDITIONS, SEVERITY_DENSITY, pick_device, severity_names
from mdat.variants import Variant, discover_checkpoints, variant_from_modules
from mdat.weather import degrade

MODULES = ["ODConv++", "DWConv_O", "C3TR"]
BASELINE = Variant()


def parse_runs(items: list[str]) -> dict[str, str]:
    """'runs' -> the same folder for every condition; 'fog=runs_a dark=runs_b' -> one folder each."""
    out: dict[str, str] = {}
    for it in items:
        if "=" in it:
            cond, path = it.split("=", 1)
            if cond not in CONDITIONS:
                raise SystemExit(f"--runs: unknown condition {cond!r}; use one of {CONDITIONS}")
            out[cond] = path
        else:
            out.update({c: it for c in CONDITIONS})
    return out


class Detectors:
    """Lazy-loading cache of trained models, one set of checkpoints per condition."""

    def __init__(self, runs, device: str, imgsz: int):
        runs = {c: runs for c in CONDITIONS} if isinstance(runs, str) else dict(runs)
        self.runs = runs
        self.ckpts_by_cond = {c: discover_checkpoints(p) for c, p in runs.items()}
        self.condition = next(iter(runs), "fog")
        self.device, self.imgsz = device, imgsz
        self._models = {}

    @property
    def ckpts(self):
        return self.ckpts_by_cond.get(self.condition, {})

    def use(self, condition: str) -> "Detectors":
        self.condition = condition
        return self

    def available(self) -> str:
        parts = []
        for c, ck in self.ckpts_by_cond.items():
            names = ", ".join(self._label(k) for k in ck) or "none"
            parts.append(f"**{c}** ({self.runs[c]}): {names}")
        if not any(self.ckpts_by_cond.values()):
            return "**No trained models found.** Train some first (notebook or `python train.py`)."
        return "Trained models - " + "; ".join(parts) + f"  _(device: {self.device})_"

    @staticmethod
    def _label(key: str) -> str:
        from mdat.variants import parse_variant
        return parse_variant(key).label

    def run(self, variant: Variant, rgb: np.ndarray, conf: float):
        if variant.key not in self.ckpts:
            have = ", ".join(self._label(k) for k in self.ckpts) or "none"
            raise gr.Error(f"No trained model for '{variant.label}' ({variant.key}) under '{self.condition}'. "
                           f"Available: {have}.")
        cache_key = (self.condition, variant.key)
        if cache_key not in self._models:
            from ultralytics import YOLO
            self._models[cache_key] = YOLO(str(self.ckpts[variant.key]))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)       # Ultralytics expects BGR numpy arrays
        return self._models[cache_key].predict(bgr, imgsz=self.imgsz, conf=conf, device=self.device,
                                                 verbose=False)[0]


def annotate(result) -> np.ndarray:
    return cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)


def detections_table(result, who: str) -> pd.DataFrame:
    rows = []
    for b in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        rows.append({"model": who, "class": result.names[int(b.cls)], "confidence": round(float(b.conf), 3),
                     "box (x1,y1,x2,y2)": f"{x1},{y1},{x2},{y2}"})
    return pd.DataFrame(rows, columns=["model", "class", "confidence", "box (x1,y1,x2,y2)"])


def summarise(result) -> tuple[int, float]:
    n = len(result.boxes)
    return n, (float(result.boxes.conf.mean()) if n else 0.0)


def build(det: Detectors) -> gr.Blocks:
    def compare(image, condition, density, method, seed, modules, conf):
        if image is None:
            raise gr.Error("Upload a road photo first.")
        det.use(condition)
        sel = variant_from_modules(modules)
        foggy = degrade(image, condition, density, fog_method=method, seed=int(seed))
        rb, rs = det.run(BASELINE, foggy, conf), det.run(sel, foggy, conf)
        (nb, cb), (ns, cs) = summarise(rb), summarise(rs)
        md = (f"| | detections | mean confidence | inference |\n|---|---|---|---|\n"
              f"| Baseline YOLO | {nb} | {cb:.2f} | {rb.speed['inference']:.0f} ms |\n"
              f"| {sel.label} | {ns} | {cs:.2f} | {rs.speed['inference']:.0f} ms |")
        table = pd.concat([detections_table(rb, "baseline"), detections_table(rs, sel.label)], ignore_index=True)
        return foggy, annotate(rb), annotate(rs), md, table

    def sweep(image, condition, method, seed, modules, conf):
        if image is None:
            raise gr.Error("Upload a road photo first.")
        det.use(condition)
        sel = variant_from_modules(modules)
        rows = []
        for name, d in zip(severity_names(condition), SEVERITY_DENSITY):
            foggy = degrade(image, condition, d, fog_method=method, seed=int(seed))
            nb, cb = summarise(det.run(BASELINE, foggy, conf))
            ns, cs = summarise(det.run(sel, foggy, conf))
            rows.append({"level": name, "baseline detections": nb, "baseline mean conf": round(cb, 2),
                         f"{sel.label} detections": ns, f"{sel.label} mean conf": round(cs, 2)})
        return pd.DataFrame(rows)

    with gr.Blocks(title="MDAT-YOLO adverse-weather demo") as app:
        gr.Markdown("# Vehicle and pedestrian detection in fog, darkness and rain\nUpload a road photo, "
                    "degrade it synthetically, and compare the baseline YOLO with the module combination you pick.")
        gr.Markdown(det.available())
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="numpy", label="Road photo", image_mode="RGB")
                condition = gr.Radio(list(CONDITIONS), value=det.condition, label="Condition")
                density = gr.Slider(0, 1, value=0.5, step=0.05, label="Strength (0 = unchanged, 1 = strongest)")
                modules = gr.CheckboxGroup(MODULES, value=MODULES, label="Modules in the right-hand model")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                with gr.Accordion("Options", open=False):
                    method = gr.Dropdown(["scattering", "mask", "paper"], value="scattering", label="Fog algorithm (fog only)")
                    seed = gr.Number(value=0, precision=0, label="Random seed (dark, rain, fog 'mask'/'paper')")
                go = gr.Button("Detect", variant="primary")
                sweep_btn = gr.Button("Sweep all five levels")
            with gr.Column(scale=2):
                foggy_out = gr.Image(label="Degraded input", interactive=False)
                with gr.Row():
                    base_out = gr.Image(label="Baseline YOLO", interactive=False)
                    sel_out = gr.Image(label="Selected modules", interactive=False)
                summary = gr.Markdown()
        table = gr.Dataframe(label="Detections (compare confidences)", wrap=True)
        sweep_table = gr.Dataframe(label="Sweep", wrap=True)
        go.click(compare, [image, condition, density, method, seed, modules, conf], [foggy_out, base_out, sel_out, summary, table])
        sweep_btn.click(sweep, [image, condition, method, seed, modules, conf], sweep_table)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"],
                    help="folder with trained models, or fog=DIR dark=DIR rain=DIR for one folder per condition")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    det = Detectors(parse_runs(args.runs), pick_device(args.device), args.imgsz)
    build(det).launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
