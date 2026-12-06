#!/bin/bash
#SBATCH --job-name=mdat-eval
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out
# Same GPU type as training so the FPS column is comparable run to run.
source "$SLURM_SUBMIT_DIR/hopper/env.sh"
nvidia-smi
python evaluate.py --data-root "$DATA_DIR" --runs "$RUNS_DIR" --out "$RESULTS_DIR" --condition "$CONDITION"
