#!/usr/bin/env bash
# End-to-end CPU smoke test: synthetic data -> tiny train -> ONNX export -> CLI -> benchmark -> tests
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY -m celegans_det.synth --out data/synthetic --n-train 48 --n-val 12 --size 640
$PY -m celegans_det.prepare data/synthetic data/synthetic_prep --rot90 --contrast-copies 0
$PY -m celegans_det.train --data data/synthetic_prep/dataset.yaml --model ${MODEL:-yolo11n.pt} --epochs ${EPOCHS:-5} \
    --imgsz 640 --batch 8 --device cpu --project artifacts/runs --name smoke --workers 2
W=artifacts/runs/smoke/weights/best.pt
$PY -m celegans_det.export --weights $W --format onnx --imgsz 640
$PY -m celegans_det.cli --weights artifacts/runs/smoke/weights/best.onnx --source data/synthetic/images/val --out artifacts/cli_val --conf 0.1
CELEGANS_ONNX=artifacts/runs/smoke/weights/best.onnx $PY -m pytest -q
$PY -m celegans_det.bench --models pt:$W onnx:artifacts/runs/smoke/weights/best.onnx --imgsz 640 --iters 20 --warmup 3 --device cpu --out artifacts/bench_cpu.json
