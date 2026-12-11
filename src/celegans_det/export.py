"""Export trained weights to ONNX and TensorRT for the RTX A4000 (Ampere, sm_86).

* ONNX: opset 17, static shape by default (best for TensorRT), optional dynamic.
* TensorRT FP16: Ultralytics `format="engine", half=True` - MUST be built on the target GPU
  (engines are not portable across GPU architectures / TensorRT versions).
* TensorRT INT8: `int8=True` with a calibration dataset YAML (use ~300-1000 representative
  brightfield/DIC frames from the rig; see docs/EXPORT.md). Validate mAP after INT8.
"""
from __future__ import annotations
import argparse


def export(weights, fmt="onnx", imgsz=640, half=False, int8=False, data=None, dynamic=False, simplify=True,
           workspace=4, batch=1, device=None, opset=17):
    from ultralytics import YOLO
    m = YOLO(weights)
    kw = dict(format=fmt, imgsz=imgsz, batch=batch, dynamic=dynamic, simplify=simplify)
    if fmt == "onnx":
        kw.update(opset=opset, half=half and device not in (None, "cpu"))
    if fmt == "engine":
        kw.update(half=half, int8=int8, workspace=workspace, device=device or 0)
        if int8:
            if not data:
                raise SystemExit("INT8 needs --data <calibration dataset yaml>")
            kw.update(data=data, fraction=1.0)
    return m.export(**kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--format", default="onnx", choices=["onnx", "engine"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--data", default=None, help="calibration dataset yaml for INT8")
    ap.add_argument("--dynamic", action="store_true")
    ap.add_argument("--workspace", type=float, default=4, help="TensorRT workspace GiB (A4000 has 16 GB)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    print(export(a.weights, a.format, a.imgsz, a.half, a.int8, a.data, a.dynamic, True, a.workspace, 1, a.device))


if __name__ == "__main__":
    main()
