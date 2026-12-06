#!/bin/bash
# Source from every job: loads modules, activates the venv, moves to the project root.
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
module load gnu10
source "$VENV/bin/activate"
cd "$PROJECT_DIR" || exit 1
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
echo "[mdat] MODE=$MODE  project=$PROJECT_DIR  python=$(which python)"
