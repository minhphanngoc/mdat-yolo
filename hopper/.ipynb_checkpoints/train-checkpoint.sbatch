#!/bin/bash
#SBATCH --job-name=mdat-train
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x-%A_%a.out
# One array task per variant (see VARIANTS in config.sh); submit_all.sh sets the array size.
source "$SLURM_SUBMIT_DIR/hopper/env.sh"
nvidia-smi
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
echo "condition: $CONDITION   training variant: $V"
python train.py --data "$DATA_DIR/data.yaml" --runs "$RUNS_DIR" --base "$BASE" --epochs "$EPOCHS" \
  --patience "$PATIENCE" --batch "$BATCH" --workers "${WORKERS:-4}" --variants "$V" $EXTRA_TRAIN_ARGS
