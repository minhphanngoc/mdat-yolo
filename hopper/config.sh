#!/bin/bash
# Shared settings for the Hopper scripts. Source it, don't run it.
#   MODE=quick  pipeline check (nano model, tiny data, 3 epochs; numbers are meaningless)
#   MODE=full   a real but affordable experiment (VOC2007 subset, pretrained start, 60 epochs)
#   MODE=paper  the paper's setup: VOC2012 70/20/10 split, random init, 300 epochs, patience 10, lr 0.001
#   CONDITION   fog | dark | rain  (one dataset, one set of trained models and one report per condition)
#   VARIANT_SET loo (baseline, full, no_od, no_dw, no_tr) | paper (the 7 rows of Table 8) | core (baseline, full)
# Every value below can be overridden from the environment (run_project.ipynb does this).
MODE=${MODE:-quick}
CONDITION=${CONDITION:-fog}
case "$MODE" in
  paper)
    BASE=${BASE:-yolov5su}; EPOCHS=${EPOCHS:-300}; PATIENCE=${PATIENCE:-10}
    N_TRAIN=${N_TRAIN:-0}; N_VAL=${N_VAL:-0}; N_TEST=${N_TEST:-0}      # unused: --paper-split decides
    VARIANT_SET=${VARIANT_SET:-paper}
    EXTRA_PREP_ARGS=${EXTRA_PREP_ARGS---paper-split --fog-method paper --train-levels 1,2,3}
    EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS---scratch --lr0 0.001 --optimizer AdamW}
    ;;
  full)
    BASE=${BASE:-yolov5su}; EPOCHS=${EPOCHS:-60}; PATIENCE=${PATIENCE:-15}
    N_TRAIN=${N_TRAIN:-2000}; N_VAL=${N_VAL:-400}; N_TEST=${N_TEST:-1000}
    VARIANT_SET=${VARIANT_SET:-loo}
    ;;
  *)
    MODE=quick; BASE=${BASE:-yolov5nu}; EPOCHS=${EPOCHS:-3}; PATIENCE=${PATIENCE:-15}
    N_TRAIN=${N_TRAIN:-300}; N_VAL=${N_VAL:-100}; N_TEST=${N_TEST:-200}
    VARIANT_SET=${VARIANT_SET:-loo}
    ;;
esac
BATCH=${BATCH:-16}
SEED=${SEED:-}
SUFFIX=${SUFFIX:-${SEED:+_seed$SEED}}
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}  # e.g. --scratch
EXTRA_PREP_ARGS=${EXTRA_PREP_ARGS:-}    # e.g. --train-levels 0 (clear-only training data)
[ -n "$SEED" ] && EXTRA_TRAIN_ARGS="$EXTRA_TRAIN_ARGS --seed $SEED"
DATA_DIR=${DATA_DIR:-data/vocwx_${MODE}_${CONDITION}}
RUNS_DIR=${RUNS_DIR:-runs_${MODE}_${CONDITION}${SUFFIX}}
RESULTS_DIR=${RESULTS_DIR:-results_${MODE}_${CONDITION}${SUFFIX}}
case "$VARIANT_SET" in
  paper) VARIANTS=(baseline dw no_od tr od no_tr full) ;;
  core)  VARIANTS=(baseline full) ;;
  seeds) VARIANTS=(baseline no_tr full) ;;
  *)     VARIANTS=(baseline full no_od no_dw no_tr) ;;
esac

# Project root = where you submit from (put it in /scratch/$USER). The venv sits next to it.
PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
VENV=${VENV:-$(dirname "$PROJECT_DIR")/mdat-venv}
