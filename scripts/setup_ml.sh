#!/usr/bin/env bash
# Optional object detection and captioning worker. No model weights are installed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=.venv-ml/bin/python
if command -v uv >/dev/null 2>&1; then
  [[ -x "$python" ]] || uv venv --python "${AUTOLORA_ML_PYTHON:-3.13}" .venv-ml
  install=(uv pip install --python "$python")
else
  source scripts/python.sh
  ensure_venv .venv-ml "${AUTOLORA_ML_PYTHON:-}"
  install=("$python" -m pip install)
fi

# The CUDA lock is specific to this platform and Python version.
requirements=requirements-ml.txt
if [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] &&
   "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))'; then
  requirements=requirements-ml.lock.txt
fi
"${install[@]}" -r "$requirements"

"$python" - <<'PY'
import torch
from transformers import (
    AutoImageProcessor, AutoModel, AutoModelForImageTextToText,
    AutoModelForZeroShotObjectDetection, AutoProcessor,
)

print("ML worker ready at .venv-ml/bin/python. Download models in Settings.")
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
else:
    print("No CUDA GPU detected. Object matching will use the CPU.")
    print("For captions, use manual editing or configure an OpenAI-compatible vision server.")
PY
