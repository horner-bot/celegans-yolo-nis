"""Turn detections into NIS-style layers: per-class binary masks, painted (int32 id) label image, table rows."""
from __future__ import annotations
import numpy as np
from .classes import CLASS_NAMES, CLASS_COLORS
from .types import DetectionResult


def binary_masks(res: DetectionResult, shape_hw=None, fill="box") -> dict[str, np.ndarray]:
    """uint8 masks (0 background / 1 object) per class. fill='box' or 'ellipse' (embryos are ellipsoid)."""
    import cv2
    h, w = shape_hw or res.image_shape
    masks = {n: np.zeros((h, w), np.uint8) for n in CLASS_NAMES}
    for d in res.detections:
        m = masks.setdefault(d.label, np.zeros((h, w), np.uint8))
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(np.ceil(d.x2)), int(np.ceil(d.y2))
        if fill == "ellipse" and d.label != "worm":
            cv2.ellipse(m, (int(d.cx), int(d.cy)), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)), 0, 0, 360, 1, -1)
        else:
            m[max(0, y1):y2, max(0, x1):x2] = 1
    return masks


def label_image(res: DetectionResult, shape_hw=None) -> np.ndarray:
    """int32 painted binary: pixel = object id (1..N), 0 background (GA3 'Int32 painted binaries')."""
    h, w = shape_hw or res.image_shape
    lab = np.zeros((h, w), np.int32)
    for i, d in enumerate(sorted(res.detections, key=lambda d: -(d.x2 - d.x1) * (d.y2 - d.y1)), start=1):
        lab[max(0, int(d.y1)):int(np.ceil(d.y2)), max(0, int(d.x1)):int(np.ceil(d.x2))] = i
    return lab


TABLE_COLUMNS = ["ObjectId", "Class", "ClassId", "Confidence", "X1", "Y1", "X2", "Y2", "CenterX", "CenterY",
                 "StageX_um", "StageY_um"]


def table_rows(res: DetectionResult) -> list[list]:
    rows = []
    for i, d in enumerate(res.detections, start=1):
        rows.append([i, d.label, d.cls, round(d.conf, 4), d.x1, d.y1, d.x2, d.y2, d.cx, d.cy,
                     d.stage_x_um if d.stage_x_um is not None else float("nan"),
                     d.stage_y_um if d.stage_y_um is not None else float("nan")])
    return rows


def draw(img3: np.ndarray, res: DetectionResult, thickness: int = 2) -> np.ndarray:
    import cv2
    out = np.ascontiguousarray(img3[..., ::-1].copy())  # to BGR for cv2
    for d in res.detections:
        r, g, b = CLASS_COLORS.get(d.label, (255, 255, 0))
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (b, g, r), thickness)
        cv2.putText(out, f"{d.label} {d.conf:.2f}", (int(d.x1), max(12, int(d.y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (b, g, r), 1, cv2.LINE_AA)
    c = res.counts()
    cv2.putText(out, " ".join(f"{k}:{v}" for k, v in c.items()), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out  # BGR
