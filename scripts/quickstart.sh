#!/usr/bin/env bash
# Linux/macOS: create a venv, install the lightweight runtime (ONNX Runtime, no torch needed), run the quickstart.
# Usage: bash scripts/quickstart.sh            (CPU / default ONNX Runtime)
#        GPU=1 bash scripts/quickstart.sh      (install onnxruntime-gpu; falls back to CPU if CUDA is unusable)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -e .
if [ "${GPU:-0}" = "1" ]; then python -m pip install -q onnxruntime-gpu; else python -m pip install -q onnxruntime; fi
python -m pip install -q opencv-python-headless nd2
celegans-quickstart "$@"
