"""SAHI-style slicing for large frames (and helpers to build training tiles).

The merge step converts every tile detection to full-frame coordinates and then runs class-aware
NMS using IoS (intersection over smaller area) so a worm cut in half at a tile edge is merged.
"""
from __future__ import annotations
import numpy as np
from .types import Detection, DetectionResult
from .nms import batched_nms


def tile_windows(h: int, w: int, tile: int, overlap: float = 0.2):
    """Yield (x0, y0, x1, y1) windows covering the image; last row/col snapped to the border."""
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    for y in ys:
        for x in xs:
            yield x, y, min(x + tile, w), min(y + tile, h)


def merge_detections(dets: list[Detection], iou_thr: float = 0.5, ios_thr: float = 0.7) -> list[Detection]:
    if not dets:
        return []
    b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], np.float32)
    s = np.array([d.conf for d in dets], np.float32)
    c = np.array([d.cls for d in dets], np.int32)
    keep = batched_nms(b, s, c, iou_thr, "iou")
    b2, s2, c2 = b[keep], s[keep], c[keep]
    keep2 = batched_nms(b2, s2, c2, ios_thr, "ios")
    return [dets[keep[k]] for k in keep2]


def predict_tiled(detector, img3: np.ndarray, tile: int, overlap: float = 0.2, full_frame_pass: bool = True):
    import time
    t0 = time.perf_counter()
    h, w = img3.shape[:2]
    all_dets: list[Detection] = []
    inf_ms = 0.0
    n = 0
    for x0, y0, x1, y1 in tile_windows(h, w, tile, overlap):
        r = detector.backend.predict(np.ascontiguousarray(img3[y0:y1, x0:x1]), detector.conf, detector.iou,
                                     detector.imgsz, detector.max_det)
        inf_ms += r.timings_ms.get("inference", 0.0)
        n += 1
        for d in r.detections:
            d.x1 += x0; d.x2 += x0; d.y1 += y0; d.y2 += y0
            d.tile_id = f"{x0}_{y0}"
            all_dets.append(d)
    if full_frame_pass:  # catches whole worms larger than a tile (SAHI "standard prediction")
        r = detector.backend.predict(img3, detector.conf, detector.iou, detector.imgsz, detector.max_det)
        inf_ms += r.timings_ms.get("inference", 0.0)
        for d in r.detections:
            d.tile_id = "full"
        all_dets += r.detections
    merged = merge_detections(all_dets, detector.iou)
    return DetectionResult(merged, (h, w), {"inference": inf_ms, "n_tiles": n,
                                            "tiled_total": (time.perf_counter() - t0) * 1e3})


def slice_yolo_dataset(img: np.ndarray, labels: np.ndarray, tile: int, overlap: float = 0.2,
                       min_visible: float = 0.5):
    """Slice an image + YOLO labels (cls, cx, cy, w, h normalised) into training tiles.

    Boxes clipped by a tile are kept only if >= min_visible of their area remains.
    Yields (tile_img, tile_labels, (x0, y0)).
    """
    h, w = img.shape[:2]
    if len(labels):
        cls = labels[:, 0]
        bx = labels[:, 1:].copy()
        x1 = (bx[:, 0] - bx[:, 2] / 2) * w; x2 = (bx[:, 0] + bx[:, 2] / 2) * w
        y1 = (bx[:, 1] - bx[:, 3] / 2) * h; y2 = (bx[:, 1] + bx[:, 3] / 2) * h
    for x0, y0, xe, ye in tile_windows(h, w, tile, overlap):
        tw, th = xe - x0, ye - y0
        out = []
        if len(labels):
            cx1 = np.clip(x1, x0, xe); cx2 = np.clip(x2, x0, xe)
            cy1 = np.clip(y1, y0, ye); cy2 = np.clip(y2, y0, ye)
            area = (x2 - x1) * (y2 - y1)
            vis = np.clip(cx2 - cx1, 0, None) * np.clip(cy2 - cy1, 0, None) / np.maximum(area, 1e-9)
            for i in np.where(vis >= min_visible)[0]:
                out.append([cls[i], ((cx1[i] + cx2[i]) / 2 - x0) / tw, ((cy1[i] + cy2[i]) / 2 - y0) / th,
                            (cx2[i] - cx1[i]) / tw, (cy2[i] - cy1[i]) / th])
        yield img[y0:ye, x0:xe], np.array(out, np.float32).reshape(-1, 5), (x0, y0)
