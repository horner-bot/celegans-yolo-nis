"""Detector with interchangeable backends.

Backends
--------
* ``ultralytics`` - loads .pt / .onnx / .engine through Ultralytics (needs torch). Used for PT and TensorRT.
* ``ort``         - pure onnxruntime + numpy (CPU or CUDA EP). No torch: suitable for constrained envs.

All backends return :class:`DetectionResult` with preprocess / inference / postprocess timings.
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np

from .classes import CLASS_NAMES
from .types import Detection, DetectionResult
from .preprocess import to_hwc3, letterbox
from .nms import batched_nms


def _now():
    return time.perf_counter()


class BaseBackend:
    names = CLASS_NAMES

    def predict(self, img3: np.ndarray, conf: float, iou: float, imgsz: int, max_det: int) -> DetectionResult:
        raise NotImplementedError


def select_ort_providers(requested: str | None = None) -> list[str]:
    """Supported default: CUDA EP if available, else CPU. TensorRT EP only when explicitly requested
    (CELEGANS_ORT_PROVIDER=tensorrt) and available; it falls back to CUDA/CPU otherwise."""
    import os
    import onnxruntime as ort
    requested = (requested or os.environ.get("CELEGANS_ORT_PROVIDER", "auto")).lower()
    avail = set(ort.get_available_providers())
    chain = []
    if requested == "tensorrt" and "TensorrtExecutionProvider" in avail:
        chain.append("TensorrtExecutionProvider")
    if requested != "cpu" and "CUDAExecutionProvider" in avail:
        chain.append("CUDAExecutionProvider")
    chain.append("CPUExecutionProvider")
    return chain


class OrtBackend(BaseBackend):
    def __init__(self, onnx_path: str, providers: list[str] | None = None, names=None):
        import onnxruntime as ort
        providers = providers or select_ort_providers()
        while True:
            try:
                self.sess = ort.InferenceSession(str(onnx_path), providers=providers)
                break
            except Exception as e:  # e.g. CUDA EP listed but CUDA/cuDNN DLLs missing -> next provider
                if len(providers) <= 1:
                    raise
                print(f"[celegans_det] ONNX Runtime provider {providers[0]} failed ({type(e).__name__}); "
                      f"falling back to {providers[1]}")
                providers = providers[1:]
        self.inp = self.sess.get_inputs()[0]
        shp = self.inp.shape
        self.fixed_size = shp[2] if isinstance(shp[2], int) else None
        self.half = "float16" in self.inp.type
        meta = self.sess.get_modelmeta().custom_metadata_map
        if names is None and "names" in meta:
            import ast
            try:
                nm = ast.literal_eval(meta["names"])
                names = [nm[k] for k in sorted(nm)] if isinstance(nm, dict) else list(nm)
            except Exception:
                names = None
        self.names = names or CLASS_NAMES
        self.providers = self.sess.get_providers()

    def predict(self, img3, conf=0.25, iou=0.5, imgsz=640, max_det=300):
        t0 = _now()
        size = self.fixed_size or imgsz
        lb, r, (px, py) = letterbox(img3, size)
        x = lb[..., ::-1].transpose(2, 0, 1)[None].astype(np.float16 if self.half else np.float32) / 255.0
        x = np.ascontiguousarray(x)
        t1 = _now()
        out = self.sess.run(None, {self.inp.name: x})[0]
        t2 = _now()
        dets = decode_yolo_output(out, conf, iou, max_det, r, px, py, img3.shape[:2], self.names)
        t3 = _now()
        return DetectionResult(dets, img3.shape[:2], {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3,
                                                      "postprocess": (t3 - t2) * 1e3})


def decode_yolo_output(out, conf, iou, max_det, r, px, py, hw, names):
    """Decode raw YOLO11 detect head output (1, 4+nc, N) [xywh in letterbox px, sigmoid scores]."""
    p = out[0]
    if p.shape[0] == 4 + len(names) and p.shape[1] != 4 + len(names):
        p = p.T  # (4+nc, N) -> (N, 4+nc)
    elif p.shape[0] < p.shape[1] and p.shape[1] != 4 + len(names):
        p = p.T
    p = p.astype(np.float32)
    scores_all = p[:, 4:]
    cls = scores_all.argmax(1)
    sc = scores_all[np.arange(len(p)), cls]
    m = sc >= conf
    p, cls, sc = p[m], cls[m], sc[m]
    if len(p) == 0:
        return []
    xy, wh = p[:, :2], p[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    keep = batched_nms(boxes, sc, cls, iou)[:max_det]
    boxes, sc, cls = boxes[keep], sc[keep], cls[keep]
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / r
    h, w = hw
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return [Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c),
                      names[int(c)] if int(c) < len(names) else str(int(c))) for b, s, c in zip(boxes, sc, cls)]


class UltralyticsBackend(BaseBackend):
    def __init__(self, weights: str, device: str | None = None, half: bool = False):
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        self.device = device
        self.half = half
        nm = getattr(self.model, "names", None) or {}
        self.names = [nm[k] for k in sorted(nm)] if isinstance(nm, dict) and nm else CLASS_NAMES

    def predict(self, img3, conf=0.25, iou=0.5, imgsz=640, max_det=300):
        t0 = _now()
        # Ultralytics expects BGR numpy; our frames are RGB/gray-replicated
        res = self.model.predict(img3[..., ::-1], conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                                 device=self.device, half=self.half, verbose=False)[0]
        t1 = _now()
        dets = []
        if res.boxes is not None and len(res.boxes):
            b = res.boxes.xyxy.cpu().numpy(); s = res.boxes.conf.cpu().numpy(); c = res.boxes.cls.cpu().numpy().astype(int)
            dets = [Detection(*map(float, bb), float(ss), int(cc), self.names[int(cc)]) for bb, ss, cc in zip(b, s, c)]
        sp = res.speed or {}
        timings = {"preprocess": sp.get("preprocess", float("nan")), "inference": sp.get("inference", float("nan")),
                   "postprocess": sp.get("postprocess", float("nan")), "wall": (t1 - t0) * 1e3}
        return DetectionResult(dets, img3.shape[:2], timings)


class Detector:
    """High-level detector: any frame layout in, DetectionResult out. Optional SAHI-style tiling."""

    def __init__(self, weights: str, backend: str = "auto", imgsz: int = 640, conf: float = 0.25,
                 iou: float = 0.5, max_det: int = 300, device: str | None = None, half: bool = False,
                 tile: int | None = None, tile_overlap: float = 0.2, names=None):
        weights = str(weights)
        if backend == "auto":
            backend = "ort" if weights.endswith(".onnx") else "ultralytics"
        if weights.endswith(".engine"):
            # TensorRT is optional and not validated; fall back to a sibling .onnx, then to a .pt
            try:
                import tensorrt  # noqa: F401
                if device == "cpu":
                    raise ImportError("TensorRT needs a GPU")
            except ImportError as e:
                from pathlib import Path as _P
                alt = next((c for c in (_P(weights).with_suffix(".onnx"), _P(weights).with_suffix(".pt")) if c.exists()), None)
                if alt is None:
                    raise RuntimeError(f"TensorRT unavailable ({e}); export ONNX and pass the .onnx instead") from e
                print(f"[celegans_det] TensorRT unavailable ({e}); using {alt.name} instead")
                weights = str(alt)
                backend = "ort" if weights.endswith(".onnx") else "ultralytics"
        self.backend_name = backend
        self.backend = OrtBackend(weights, names=names) if backend == "ort" else UltralyticsBackend(weights, device, half)
        self.names = self.backend.names
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        self.tile, self.tile_overlap = tile, tile_overlap
        self.weights = weights

    def warmup(self, n: int = 3):
        z = np.zeros((self.imgsz, self.imgsz, 3), np.uint8)
        for _ in range(n):
            self.backend.predict(z, self.conf, self.iou, self.imgsz, self.max_det)

    def __call__(self, frame: np.ndarray) -> DetectionResult:
        return self.predict(frame)

    def predict(self, frame: np.ndarray, tile: int | None = None) -> DetectionResult:
        t0 = _now()
        img3 = to_hwc3(frame)
        tconv = (_now() - t0) * 1e3
        tile = tile if tile is not None else self.tile
        h, w = img3.shape[:2]
        if tile and (h > tile or w > tile):
            from .tiling import predict_tiled
            res = predict_tiled(self, img3, tile, self.tile_overlap)
        else:
            res = self.backend.predict(img3, self.conf, self.iou, self.imgsz, self.max_det)
        res.timings_ms["convert"] = tconv
        res.timings_ms["total"] = (_now() - t0) * 1e3
        return res
