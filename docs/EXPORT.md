# Conversion and export (A4000)

All of this runs on the A4000 workstation in the separate conda env (`nis/ga3/environment.yaml`), not in the
NIS-Elements Python.

```bash
# 1. ONNX (static 640 or 1024, opset 17) - portable, used by onnxruntime and as TensorRT input
celegans-export --weights runs/.../best.pt --format onnx --imgsz 640
# 2. TensorRT FP16 engine - build ON the A4000 (engines are tied to GPU arch + TensorRT version)
celegans-export --weights runs/.../best.pt --format engine --imgsz 640 --half --device 0 --workspace 4
# 3. Optional INT8 (calibration with ~300-1000 representative rig frames, labels not needed for calibration
#    but Ultralytics uses the dataset yaml for calibration images and validation)
celegans-export --weights runs/.../best.pt --format engine --imgsz 640 --int8 --data data/calib/dataset.yaml --device 0
# 4. Validate each artifact - accept INT8 only if mAP50 drops < 1 point vs FP16
yolo val model=best.engine data=configs/dataset.yaml imgsz=640
```
Notes
* Ultralytics 8.4 prints a deprecation warning for `half`/`int8` in favour of a new `quantize` argument; the
  flags still work in the installed 8.4.234. Switch to `quantize=16` / `quantize=8` when the old args are removed.
* Export one engine per input size you benchmark (640 and 1024), batch 1, static shapes (fastest on TensorRT).
* RTX A4000: Ampere GA104, compute capability 8.6 (sm_86), 16 GB GDDR6 - see README hardware section.
