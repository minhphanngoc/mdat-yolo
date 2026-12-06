#!/bin/bash
# From the project root on the login node:
#   MODE=quick bash hopper/submit_all.sh                         # fog, pipeline check
#   MODE=full  CONDITIONS="fog dark rain" bash hopper/submit_all.sh
#   MODE=paper CONDITIONS="fog dark rain" VARIANT_SET=core bash hopper/submit_all.sh
# Per condition it chains: build dataset (CPU) -> train one array task per variant (GPU) -> evaluate (GPU).
set -e
mkdir -p logs
for c in ${CONDITIONS:-${CONDITION:-fog}}; do
  (
    export CONDITION=$c
    source "$(dirname "$0")/config.sh"
    case "$MODE" in
      paper) TRAIN_T=0-12:00:00; EVAL_T=0-04:00:00 ;;
      full)  TRAIN_T=0-06:00:00; EVAL_T=0-04:00:00 ;;
      *)     TRAIN_T=0-01:00:00; EVAL_T=0-01:00:00 ;;
    esac
    TRAIN_T=${TRAIN_TIME:-$TRAIN_T}   # TRAIN_TIME=0-12:00:00 overrides (e.g. from-scratch runs)
    export MODE VARIANT_SET
    if [ -n "$SKIP_PREP" ]; then prep=skipped; dep=""; else prep=$(sbatch --parsable hopper/prepare.sbatch); dep="--dependency=afterok:$prep"; fi
    train=$(sbatch --parsable $dep --time=$TRAIN_T --array=0-$((${#VARIANTS[@]} - 1)) hopper/train.sbatch)
    ev=$(sbatch --parsable --dependency=afterok:$train --time=$EVAL_T hopper/evaluate.sbatch)
    echo "[$c] MODE=$MODE  prepare=$prep  train(array of ${#VARIANTS[@]})=$train  evaluate=$ev  ->  ./$RESULTS_DIR/report.md"
  )
done
echo "watch:  squeue -u $USER      logs: ./logs/"
