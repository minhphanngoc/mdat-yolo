#!/bin/bash
# One-time setup on the LOGIN node:   bash hopper/setup_env.sh   (run from the project root)
# Needs internet, so do it here, not inside a job.
set -eo pipefail
source "$(dirname "$0")/config.sh"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu118}   # cu118 is what GMU's PyTorch page uses

module load gnu10
module load python            # check `module spider python` if you want a newer version
python -m venv "$VENV"
source "$VENV/bin/activate"
module unload python
python -m pip install --upgrade pip
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install ultralytics pandas matplotlib pyyaml pytest
# Cluster nodes usually lack libGL: use the headless OpenCV build.
pip uninstall -y opencv-python
pip install --force-reinstall --no-deps opencv-python-headless
python -c "import torch, cv2, ultralytics; print('torch', torch.__version__, '| cv2', cv2.__version__, '| ultralytics', ultralytics.__version__)"
echo "venv ready at $VENV"
