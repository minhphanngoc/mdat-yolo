# MDAT-YOLO: vehicle and pedestrian detection in fog, darkness and rain

Replication and extension of Biswas et al., *Multi-dimensional attention transformer for vehicle and pedestrian
detection in adverse weather*, Sci Rep 16, 12624 (2026): baseline YOLO vs MDAT-YOLO (DWConv_O + ODConv++ + C3TR) and its
ablations, trained and tested under **fog**, **low light (dark)** and **rain**, with a severity sweep, a small/occluded
object analysis and a Gradio demo. Everything can be driven from `run_project.ipynb`.

## Status

| Part | State |
|---|---|
| Fog / dark / rain generators, metrics and slicing, variant parsing, data preparation, report generation | Unit-tested without PyTorch; data prep and evaluation also dry-run end to end with a stub detector |
| Network modules, paper layout (Fig. 3), stabilised C3TR, `paper` preset, training | Run on GMU Hopper: fog, low light and rain, baseline and full model, 3 seeds (42, 1, 2), 300 epochs, early-stopping patience 10 / 30 / 50 / 300 |
| `tests/test_surgery.py` | Needs torch and ultralytics: run `pytest` in the Hopper environment |
| Results | See "Results" below and the final report |

Results from before this rewrite used the *legacy* layout (ODConv++ inside bottlenecks, DWConv_O on every 3x3 conv) and are
not comparable with this version; new runs go to new folders (`runs_<preset>_<condition>`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# install PyTorch for your machine first (see requirements.txt), then:
pip install -r requirements.txt
pytest                             # torch-free tests always run; module/surgery tests need torch and ultralytics
```

## Pipeline

```bash
python prepare_data.py --condition fog     # also: --condition dark, --condition rain (downloads VOC; the reported runs use VOC2012 via the `paper` preset)
python train.py --data data/vocfog/data.yaml    # variants: see --variants (default = the paper's 7 ablation rows)
python evaluate.py                         # 5 severities, slices, FPS, params -> results/   (condition read from the dataset)
python demo.py --runs fog=runs dark=runs_dark rain=runs_rain
```

Or just open `run_project.ipynb`: set `PRESET` (`quick` / `full` / `paper`) and `CONDITIONS`, then run the cells.
Smoke test first: `python train.py --variants full --epochs 1 --device cpu --base yolov5nu`.
Keep all commands in the project root (checkpoints store the `mdat.modules` classes and need `import mdat` to load).

### The three presets

| | `quick` | `full` | `paper` |
|---|---|---|---|
| Data | VOC2007 subset 300/100/200 (smoke test) | VOC2007 subset 2000/400/1000 (early runs) | VOC2012 trainval, 70/20/10 split (paper) |
| Degradation levels in train/val | 0-4 | 0-4 | 1-3 (light/medium/heavy), paper's fog algorithm |
| Model | `yolov5nu` | `yolov5su` | `yolov5su` |
| Start | pretrained | pretrained | random init |
| Schedule | 3 epochs | 60 epochs | up to 300, patience 10, AdamW lr 0.001, batch 16, seed 42 |
| Variants | 5 (leave-one-out) | 5 (leave-one-out) | 7 (paper's Table 8) |

**All reported results use only PASCAL VOC 2012 (the `paper` preset).** The `quick` and `full` presets with VOC2007 subsets were used only for smoke tests and early development and are not part of the report.

`paper` is as close to the paper's VOC-Foggy protocol as the text allows. Its optimiser and whether the paper started from
pretrained weights are not stated; AdamW and random init are my choices (`SCRATCH = False` switches to pretrained).

## The conditions

All three are applied to the same VOC images at five levels (0 = unchanged, 1..4 = increasing strength):

| Condition | Levels | Generator | Paper counterpart |
|---|---|---|---|
| `fog` | clear, light, medium, heavy, dense | atmospheric scattering model (default) or the paper's Algorithms 1-3 (`--fog-method paper`) | VOC-Foggy (also synthetic) |
| `dark` | day, dusk, dim, dark, night | gamma + exposure drop, desaturation, shot/read noise | ExDark (real low-light photos) |
| `rain` | dry, drizzle, rain, heavy rain, downpour | slanted streaks, grey veil, darkening, slight blur | Rainy (real, Roboflow) |

`dark` and `rain` are my own approximations, not the paper's data. Absolute mAP therefore cannot match the paper's
ExDark / Rainy numbers; the question to ask is whether the *differences between variants* have the same sign and size.
`evaluate.py` prints the paper's Table 8 values next to ours.

## What was built

| Paper component | Here | Where (paper's Fig. 3) |
|---|---|---|
| ODConv++ | `ODConv2d`, `ODConvBlock` | replaces the first down-sampling conv of the backbone (layer 1) |
| DWConv_O | `DWConv_O` (depthwise conv, ECA or SE, 1x1 pointwise) | backbone layers 3 and 5, and every conv in the neck (10, 14, 18, 21) |
| C3TR | `C3TR` (C3 with a transformer block) | last backbone C3 (8) and last neck C3 (23) |
| Inner-EIoU loss | optional `--inner-iou RATIO` (`mdat/loss.py`) | approximation on top of CIoU; off by default, not used for the reported results (all reported runs use the default CIoU) |
| Base model | `yolov5su` | the paper modifies YOLOv5s; the `u` variant has the same C3 backbone with an anchor-free head |

Modules are swapped into the standard model after it is built (`mdat/surgery.py`), so a variant is three on/off flags
(`od`, `dw`, `tr`; keys like `od1dw0tr1`). `baseline` = all off, `full` = all on. Sets: `paper` (baseline, +B, +B+C, +C, +A,
+A+B, full), `loo` (baseline, full, no_od, no_dw, no_tr), `core` (baseline, full). `--layout legacy` restores my first interpretation.

## Where this deviates from, or guesses beyond, the paper

- **ODConv++**: the paper gives a formula (Eq. 1-4) but no kernel count, heads or controller size. I use avg+max pooled
  descriptor -> shared controller -> four heads, the spatial/filter/kernel heads conditioned on the channel attention
  ("cross-dimension fusion"), 4 base kernels, GroupNorm in the controller (batch size 1 works).
- **C3TR**: 4 heads, one transformer layer. The plain YOLOv5 transformer layer did **not train from random init** in my
  Hopper runs (NaN, or no learning); the default is now a stabilised layer (pre-LayerNorm, zero-initialised output
  projections; `--no-tr-stable` restores the original). The paper does not say how it trained C3TR.
- **DWConv_O**: kernel size 3 (1 for the neck's 1x1 convs), ECA attention; the paper's "kernel fusion" of adjacent
  depthwise layers is not implemented separately (BatchNorm folding via `model.fuse()` applies).
- **Parameter count**: the paper reports 5.8 M parameters for MDAT-YOLO; with the Ultralytics anchor-free head the full model here has 8.21 M (the YOLOv5su baseline has 9.12 M).
- **Pretrained starts** (`full` preset): layers whose name and shape are unchanged inherit the pretrained weights; replaced
  layers start from scratch, which favours the baseline. `paper` and `SCRATCH = True` avoid this.
- **Single runs**: the paper trained every model once and its gains are small (VOC-Foggy: 65.14 vs 64.98 for YOLOv5s in the
  comparison table, 65.14 vs 63.00 in the ablation table). A difference that size is not evidence without several seeds,
  so the reported study repeats every comparison with three seeds (`SEED` and `VARIANT_SET = "core"` in the notebook).
- **Datasets/metrics**: a VOC2012 subset (five classes), not RTTS/ExDark/Rainy; mAP@0.5 and mAP@[.5:.95] are computed by `mdat/analysis.py`
  (COCO-style 101-point AP), not Ultralytics' `val`.

## Extra analyses

1. **Severity**: every variant is scored at five levels of each condition; plots in `results_*/`
   (`map_vs_severity.png`, `ablation_drop.png`, `slice_map.png`) and tables in `report.md`.
2. **Challenging cases**: ground-truth objects are tagged *small* (sqrt(area) < 64 px at 640; `--small-px`), *occluded* (VOC
   flag, or another box covers >= 30%) and *truncated*. mAP and recall are reported per slice, and `results_*/qualitative/`
   holds side-by-side wins **and** losses of full vs baseline. Slice AP ignores predictions that match objects outside the
   slice (COCO-style ignore regions).
3. **Robustness**: `TRAIN_LEVELS = "0"` (notebook) or `prepare_data.py --train-levels 0` trains on clean images only and
   tests in fog/dark/rain, which is the experiment that matches the paper's motivation.

## Demo

Upload a road photo, pick fog / dark / rain, move the strength slider; the baseline and the selected model are shown side by
side with boxes, confidences and a detection table; "Sweep all five levels" tabulates detections across severities. The three
checkboxes choose which trained variant runs on the right (a network trained with a module cannot have it switched off at
inference). Each condition uses its own trained models (`--runs fog=DIR dark=DIR rain=DIR`). Device is chosen automatically
(CUDA, Apple MPS, else CPU). ODConv uses per-sample grouped convolutions, which can be slow on CPU/MPS.

## Results

Three seeds, baseline vs full model, mean over severity levels 1-3 (full minus baseline, 300-epoch runs). The paper's gains
were not reproduced:

| Condition | mAP@0.5 gap | mAP@[.5:.95] gap |
|---|---|---|
| Fog | -0.06 | -1.72 |
| Low light | -0.37 | -2.18 |
| Rain | -1.89 | -3.23 |
| Mean | -0.77 | -2.38 |

Shorter early-stopping patience widens the gap (mean mAP@0.5 gap -2.89 / -1.43 / -0.71 / -0.77 for patience 10 / 30 / 50 / 300).
Pretraining did not close it either (single seed, patience 10). Synthetic weather replaces the paper's real datasets, so
absolute numbers are not comparable with the paper. Details are in the report.

## Files

```
run_project.ipynb  the whole project in one notebook
prepare_data.py    VOC -> degraded YOLO dataset (+ object metadata, info.json)
train.py           trains variants
evaluate.py        severity sweep, slices, FPS/params, plots, report (with the paper's numbers alongside)
aggregate.py       combines the per-seed runs into the mean/std tables used in the report
patch_stop.py      helper that patches the early-stopping rule (`--stop-on`)
prepare_exdark.py  optional ExDark (real low-light) preparation; not used for the reported results
conftest.py        pytest configuration
failed_runs/       logs of runs that failed or were discarded
demo.py            Gradio app
mdat/modules.py    DWConv_O, ODConv++, C3TR
mdat/surgery.py    builds variants, custom trainer
mdat/fog.py        fog generators            mdat/weather.py  dark and rain, + one entry point for all three
mdat/analysis.py   matching, AP, slices (numpy only)      mdat/loss.py  optional Inner-IoU
hopper/            Slurm scripts for GMU Hopper (see hopper/README.md)
tests/             pytest suite
```

## Early checks (not used in the report)

These notes come from early development on VOC2007 subsets. The reported results use VOC2012 only.


- VOC2007 annotations carry **no `occluded` flag**, so the occluded slice is the box-overlap proxy (about 44% of objects,
  mostly overlapping people). Treat it as "crowded/overlapping". VOC2012 has the flag.
- With a 32 px threshold only ~3% of objects were "small", so the default is 64 px. Check the per-slice object counts
  printed by `evaluate.py` (and `n_gt` in `metrics.csv`) before trusting a slice score.
- Persons dominate the five classes (about 77% of test objects), so per-class AP is noisy for bus/motorbike/bicycle on small test sets.
