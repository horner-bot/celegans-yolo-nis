"""Pure-numpy NMS / box utilities (no torch) so the NIS-side client and ORT backend stay lightweight."""
from __future__ import annotations
import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a[N,4] and b[M,4] (xyxy)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def box_ios(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the smaller box area - better than IoU for merging a box cut at a tile edge."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (np.minimum(area_a[:, None], area_b[None, :]) + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5, metric: str = "iou") -> np.ndarray:
    """Greedy NMS; returns kept indices sorted by score."""
    order = np.argsort(-scores)
    keep = []
    f = box_iou if metric == "iou" else box_ios
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ov = f(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ov <= iou_thr]
    return np.array(keep, dtype=np.int64)


def batched_nms(boxes, scores, classes, iou_thr=0.5, metric="iou", class_agnostic=False):
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    if class_agnostic:
        return nms(boxes, scores, iou_thr, metric)
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        k = nms(boxes[idx], scores[idx], iou_thr, metric)
        keep.extend(idx[k].tolist())
    keep = np.array(keep, np.int64)
    return keep[np.argsort(-scores[keep])]
