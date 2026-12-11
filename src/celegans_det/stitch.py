"""Global (stage) coordinates and cross-tile de-duplication for full-plane slide scans.

Each tile carries its stage centre (um) and pixel calibration (um/px). Detections are mapped to
stage micrometres, then duplicates in overlap regions are removed with class-aware NMS in stage
space (IoU, then IoS for boxes truncated at tile borders).

Inside NIS-Elements prefer ``limjob.Image.transformPxToStage`` (documented) which already accounts
for camera orientation; ``px_to_stage`` below is the fallback for offline/nd2 use.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .types import Detection
from .nms import batched_nms


@dataclass
class TileInfo:
    tile_id: str
    stage_x_um: float        # stage X of the image centre
    stage_y_um: float
    width_px: int
    height_px: int
    um_per_px: float
    flip_x: bool = False     # camera/stage orientation - VERIFY on the rig (or use transformPxToStage)
    flip_y: bool = False
    swap_xy: bool = False


def px_to_stage(x_px, y_px, t: TileInfo):
    dx = (np.asarray(x_px, float) - t.width_px / 2) * t.um_per_px
    dy = (np.asarray(y_px, float) - t.height_px / 2) * t.um_per_px
    if t.swap_xy:
        dx, dy = dy, dx
    if t.flip_x:
        dx = -dx
    if t.flip_y:
        dy = -dy
    return t.stage_x_um + dx, t.stage_y_um + dy


def tile_grid(x_min, y_min, x_max, y_max, fov_w_um, fov_h_um, overlap=0.15, serpentine=True):
    """Stage-centre positions covering a rectangle (for a JOBS point set / Loop over Points)."""
    sx, sy = fov_w_um * (1 - overlap), fov_h_um * (1 - overlap)
    nx = max(1, int(np.ceil((x_max - x_min - fov_w_um) / sx)) + 1)
    ny = max(1, int(np.ceil((y_max - y_min - fov_h_um) / sy)) + 1)
    pts = []
    for j in range(ny):
        row = [(x_min + fov_w_um / 2 + i * sx, y_min + fov_h_um / 2 + j * sy) for i in range(nx)]
        if serpentine and j % 2:
            row.reverse()
        pts += row
    return pts


def to_stage_detections(dets: list[Detection], t: TileInfo, transform=None) -> list[Detection]:
    """Attach stage coordinates. ``transform(xs, ys)->(xs, ys)`` may be limjob Image.transformPxToStage."""
    out = []
    for d in dets:
        xs = [float(d.x1), float(d.x2), float(d.cx)]
        ys = [float(d.y1), float(d.y2), float(d.cy)]
        if transform is not None:
            sx, sy = transform(xs, ys)
        else:
            sx, sy = px_to_stage(xs, ys, t)
        sx, sy = list(map(float, sx)), list(map(float, sy))
        nd = Detection(min(sx[0], sx[1]), min(sy[0], sy[1]), max(sx[0], sx[1]), max(sy[0], sy[1]),
                       d.conf, d.cls, d.label, stage_x_um=sx[2], stage_y_um=sy[2], tile_id=t.tile_id)
        out.append(nd)
    return out  # boxes now in stage um


def dedupe_global(dets: list[Detection], iou_thr=0.4, ios_thr=0.7) -> list[Detection]:
    if not dets:
        return []
    b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], np.float64)
    s = np.array([d.conf for d in dets]); c = np.array([d.cls for d in dets])
    k1 = batched_nms(b, s, c, iou_thr, "iou")
    k2 = batched_nms(b[k1], s[k1], c[k1], ios_thr, "ios")
    return [dets[k1[i]] for i in k2]
