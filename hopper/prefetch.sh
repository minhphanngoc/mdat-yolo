#!/bin/bash
# On the LOGIN node (needs internet):  bash hopper/prefetch.sh   (run from the project root)
#   MODE=paper bash hopper/prefetch.sh   also fetches VOC2012 (1.9 GB) for the paper's split
# Downloads VOC and the pretrained YOLOv5u weights so the compute-node jobs need no internet.
set -eo pipefail
source "$(dirname "$0")/env.sh"
if [ "$MODE" = "paper" ]; then python prepare_data.py --download-only --paper-split; else python prepare_data.py --download-only; fi
python - <<'PY'
from ultralytics import YOLO
for name in ("yolov5nu", "yolov5su"):
    YOLO(f"{name}.pt")          # saved in the project root, where train.py finds it
PY
ls -lh yolov5*.pt
