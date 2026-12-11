"""Latency benchmark: preprocess / inference / postprocess at several input sizes and backends, batch 1.

Methodology (see docs/BENCHMARK.md): fixed synthetic or user frame, warm-up iterations discarded,
N timed iterations, report mean / p50 / p95 / p99 per stage, plus environment info. Run on the A4000
with the GPU otherwise idle, NIS-Elements closed, driver persistence on, power plan 'High performance'.
"""
from __future__ import annotations
import argparse, json, platform, time
import numpy as np


def _stats(v):
    v = np.asarray([x for x in v if x == x], float)
    if v.size == 0:
        return None
    return {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "n": int(v.size)}


def bench_one(weights, backend, imgsz, frame, warmup=20, iters=200, device=None, half=False):
    from .detector import Detector
    det = Detector(weights, backend=backend, imgsz=imgsz, device=device, half=half)
    for _ in range(warmup):
        det.predict(frame)
    rec = {k: [] for k in ("preprocess", "inference", "postprocess", "total")}
    for _ in range(iters):
        t0 = time.perf_counter()
        r = det.predict(frame)
        rec["total"].append((time.perf_counter() - t0) * 1e3)
        for k in ("preprocess", "inference", "postprocess"):
            rec[k].append(r.timings_ms.get(k, float("nan")))
    return {"weights": str(weights), "backend": backend, "imgsz": imgsz, "half": half,
            **{k: _stats(v) for k, v in rec.items()}}


def env_info():
    info = {"python": platform.python_version(), "platform": platform.platform(), "cpu": platform.processor()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["sm"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception:
        pass
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__; info["ort_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import tensorrt
        info["tensorrt"] = tensorrt.__version__
    except Exception:
        pass
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True,
                    help="entries like pt:best.pt onnx:best_640.onnx trt:best_640.engine (use one per imgsz for static exports)")
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640, 1024])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frame", default=None, help="optional real frame (png/tif); default synthetic 2048x2048")
    ap.add_argument("--out", default="artifacts/benchmark.json")
    a = ap.parse_args(argv)
    if a.frame:
        import cv2
        frame = cv2.imread(a.frame, cv2.IMREAD_UNCHANGED)
    else:
        from .synth import render_frame
        frame, _ = render_frame(2048, 2048, 20, 8, 3, seed=1)
    results = []
    for spec in a.models:
        kind, path = spec.split(":", 1)
        backend = "ort" if kind == "onnx" else "ultralytics"
        for s in a.imgsz:
            if kind != "pt" and f"_{s}" not in path and len(a.imgsz) > 1:
                pass  # static engines/onnx are size-specific; the user lists one per size
            try:
                r = bench_one(path, backend, s, frame, a.warmup, a.iters, a.device, half=(kind == "pt" and a.device not in (None, "cpu")))
                r["kind"] = kind
                results.append(r)
                print(f"{kind:4s} {s:5d}  pre {r['preprocess']['mean'] if r['preprocess'] else float('nan'):.2f}  "
                      f"inf {r['inference']['p50']:.2f} (p50)  post {r['postprocess']['mean'] if r['postprocess'] else float('nan'):.2f}  "
                      f"total {r['total']['p50']:.2f} ms")
            except Exception as e:
                results.append({"kind": kind, "weights": path, "imgsz": s, "error": repr(e)})
                print(f"{kind} {s}: ERROR {e!r}")
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"env": env_info(), "frame_shape": list(frame.shape), "results": results}, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
