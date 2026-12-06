#!/bin/bash
#SBATCH --job-name=mdat-prep
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/hopper/env.sh"
if [ -f "$DATA_DIR/data.yaml" ]; then
  echo "dataset $DATA_DIR already built - skipping"
else
  python prepare_data.py --out "$DATA_DIR" --condition "$CONDITION" --n-train "$N_TRAIN" --n-val "$N_VAL" --n-test "$N_TEST" $EXTRA_PREP_ARGS
fi
