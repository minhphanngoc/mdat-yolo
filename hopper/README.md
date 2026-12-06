# Running on GMU Hopper

Written from GMU ORC's Hopper wiki pages (GPU jobs, PyTorch, quick start). **Not yet run on Hopper** - start with
`MODE=quick`, which finishes in minutes and shows whether the PyTorch code and the cluster settings work.

## One-time setup (login node `hopper.orc.gmu.edu`)

```bash
cd /scratch/$USER
# copy mdat-yolo.zip here (scp or OnDemand file browser), then:
unzip mdat-yolo.zip && cd mdat-yolo
bash hopper/setup_env.sh      # venv + PyTorch (cu118 wheels) + ultralytics -> ../mdat-venv
bash hopper/prefetch.sh       # VOC2007 + pretrained yolov5nu/yolov5su weights (needs internet)
```

Why on the login node: the wiki doesn't say whether compute nodes can reach the internet, so every download is
done up front and the jobs need none. Keep the project in `/scratch` (the GPU wiki suggests submitting from scratch).
Copy anything you want to keep (`results_*`, `runs_*`) out of scratch when you finish.

## Run

```bash
MODE=quick bash hopper/submit_all.sh                              # pipeline check (fog)
MODE=full  CONDITIONS="fog dark rain" bash hopper/submit_all.sh   # real experiment, all three conditions
MODE=paper CONDITIONS="fog dark rain" bash hopper/submit_all.sh   # the paper's setup (VOC2012, random init, 300 epochs)
MODE=paper bash hopper/prefetch.sh                                # (login node, once) also fetches VOC2012 (1.9 GB)
squeue -u $USER                                                   # progress; logs are in ./logs/
```

`MODE` picks the preset, `CONDITIONS` (or `CONDITION`) the degradation(s), `VARIANT_SET` the variants (`loo` = 5 leave-one-out,
`paper` = the paper's 7 ablation rows, `core` = baseline + full). Each condition gets its own chain of jobs and folders
(`data/vocwx_<mode>_<condition>`, `runs_<mode>_<condition>`, `results_<mode>_<condition>`). Any setting in `hopper/config.sh`
can be overridden from the environment, e.g. `EXTRA_TRAIN_ARGS="--scratch --seed 7"`.

`submit_all.sh` chains three jobs with dependencies:

| Job | Resources | What it does |
|---|---|---|
| `prepare.sbatch` | `normal`, 2 CPUs, 16 GB | builds the foggy dataset (skipped if it exists) |
| `train.sbatch` (array, one task per variant) | `gpuq`, `--qos=gpu`, 1x `A100.80gb`, 16 CPUs, 64 GB | one variant per task, run in parallel (5 or 7 tasks depending on `VARIANT_SET`) |
| `evaluate.sbatch` | same GPU type | severity sweep, slices, FPS, plots -> `results_<mode>/report.md` |

The parallel training tasks need one GPU each at once (5 or 7 per condition); if the queue is busy they just start as GPUs free up.

## Things to adjust

- **Time limits**: 12 h per variant (paper), 6 h (full) and 1 h (quick); the quick log showed ~7 s/epoch for 300 images on a MIG slice, so a full run should take roughly 1-3 h per variant, set in `submit_all.sh`. The wiki lists `gpuq` limits of 1 day
  (quick start) or 3 days (default), so stay under 24 h. Check the epoch time in the quick log and scale.
- **GPU type**: `--gres=gpu:A100.80gb:1` works from the wiki's syntax. Other listed types are `A100.40gb`, `H100.80gb`
  and MIG slices (`1g.10gb`, `2g.20gb`, `3g.40gb`); full GPUs need `sbatch` (interactive `salloc` and OnDemand only
  get MIG slices). FPS is only comparable between runs on the same GPU type.
- **Account/QOS errors**: the wiki doesn't mention `--account`; if `sbatch` demands one, add `#SBATCH --account=<yours>`.
- **Python / PyTorch versions**: the wiki's default Python was 3.9 and its example uses cu118 wheels. For a newer
  stack: `module spider python`, then `TORCH_INDEX=https://download.pytorch.org/whl/cu121 bash hopper/setup_env.sh`.
- **Variants or sizes**: edit `hopper/config.sh`; `submit_all.sh` sets the array size from the variant list.

## Demo

Don't run it on a compute node. Copy the checkpoints to your laptop (macOS/Windows, same code folder) and run
`python demo.py` there:

```bash
rsync -avzm --include='*/' --include='best.pt' --exclude='*' \
  YOUR_ID@hopper.orc.gmu.edu:/scratch/YOUR_ID/mdat-yolo/runs_full/ ./runs/
```

Alternatively, open `run_project.ipynb` in Open OnDemand JupyterLab (VPN required); interactive sessions only get MIG
GPU slices, which is fine for the demo but not for full training.

## Using `run_project.ipynb` on Hopper (OnDemand JupyterLab, VPN needed)

The notebook can drive everything, in either of two modes (`RUN_MODE` in its config cell):

- **`"slurm"`** (default for a full run on the cluster): the notebook installs the batch environment (`setup_env.sh`),
  downloads VOC and the weights (`prefetch.sh`), submits the chained jobs (`submit_all.sh`) and waits for the report.
  Training uses full A100s with the variants in parallel. Jobs keep running if you close the notebook; after
  re-opening, re-run the config, setup and "Choose where" cells, then the status/wait cells.
- **`"here"`**: dataset, training and evaluation run inside the notebook session. An interactive session only gets a
  MIG GPU slice and lasts at most 12 h, so use this for `QUICK = True`. Re-running the training cell skips finished variants.

Both modes share the results and demo cells. Set `PRESET` (`quick` / `full` / `paper`) and `CONDITIONS` (any of `fog`, `dark`,
`rain`) in the config cell; one chain of jobs is submitted per condition. `SCRATCH = True` trains every variant from random
init (separate `*_scratch` folders, 150 epochs on the `full` preset, 12 h limit per variant); the `paper` preset always
starts from random init and trains up to 300 epochs.

Setup once: register the venv as a kernel (so the notebook's own cells use the same environment), then open the notebook
from the project folder with that kernel:
```bash
source ../mdat-venv/bin/activate     # created by hopper/setup_env.sh (the notebook can run that for you too)
pip install ipykernel
python -m ipykernel install --user --name mdat-venv --display-name "mdat (venv)"
```
The kernel must already have PyTorch; the notebook installs the other packages if they are missing.
The notebook submits jobs with `sbatch` from inside the session (it strips the session's `SLURM_*` variables first). If your
account can't submit from an interactive session, run `MODE=full bash hopper/submit_all.sh` from the login node instead.

The `paper` preset downloads VOC2012 (1.9 GB) in `prefetch.sh`. Its first full run is the best test of whether the stabilised C3TR trains: look at the epoch lines of the `full` variant after ~10 epochs; the three loss columns must be finite numbers.

The demo cell opens a public Gradio share link on a cluster (needs outbound internet from the node); if that is blocked it
prints SSH-tunnel instructions.
