# models/

`celegans_synthetic_yolo11n.onnx` - YOLO11n exported to ONNX (10.7 MB), trained for **5 epochs on synthetic
images only** (see `src/celegans_det/synth.py`). It exists so the quickstart can produce an annotated frame with
no real data. **Its detections on real slides are meaningless until a model is trained on annotated real data.**

Ultralytics YOLO weights and models derived from them (including this ONNX export) are licensed under
**AGPL-3.0** by Ultralytics (or under an Ultralytics Enterprise licence). `yolo11n.pt` itself is not committed;
Ultralytics downloads it automatically when training starts.
