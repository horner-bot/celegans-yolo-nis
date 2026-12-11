# Latency benchmark methodology (A4000)

Script: `celegans-bench` (`src/celegans_det/bench.py`). Batch 1; stages timed separately:
* **preprocess** - frame layout conversion + letterbox/normalise (ORT backend) or Ultralytics preprocess
* **inference** - model forward only
* **postprocess** - decode + NMS
* **total** - wall time of `Detector.predict()` including NIS-style (Z,Y,X,C) -> HWC conversion

Procedure
1. Close NIS-Elements (or measure both closed and open to see contention). `nvidia-smi -pm 1`; note driver, CUDA,
   TensorRT, GPU clocks; Windows power plan "High performance".
2. Export static models per size: `best_640.onnx`, `best_1024.onnx`, `best_640.engine`, `best_1024.engine`.
3. Run with a real rig frame (`--frame`), 50 warm-up + 500 timed iterations:
   ```
   celegans-bench --models pt:best.pt onnx:best_640.onnx trt:best_640.engine --imgsz 640 --iters 500 --warmup 50 --device 0 --frame field.tif --out artifacts/bench_640.json
   celegans-bench --models pt:best.pt onnx:best_1024.onnx trt:best_1024.engine --imgsz 1024 --iters 500 --warmup 50 --device 0 --frame field.tif --out artifacts/bench_1024.json
   ```
4. Report p50/p95/p99 per stage plus the env block in the JSON. Repeat for yolo11n/s/m/l to choose the size.
5. For JOBS, also measure **round trip** from the Python Script task (`roundtrip_ms` printed to the NIS log) -
   this adds HTTP + npy serialisation (a 2048x2048 uint16 frame is 8 MB).

ONNX models exported with a static shape ignore `--imgsz`; pass the matching file per size.
