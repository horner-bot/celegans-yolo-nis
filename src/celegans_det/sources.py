"""Frame sources for the standalone runner: images/dirs, video files, OpenCV cameras, GenICam (harvesters), .nd2."""
from __future__ import annotations
from pathlib import Path
from typing import Iterator
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def iter_frames(source: str, max_frames: int | None = None, cti: str | None = None) -> Iterator[tuple[str, np.ndarray, dict]]:
    """Yield (frame_id, frame, meta). meta may include stage position (um) and um_per_px for nd2."""
    n = 0
    for item in _iter(source, cti):
        yield item
        n += 1
        if max_frames and n >= max_frames:
            return


def _iter(source, cti):
    import cv2
    if source.startswith("cam:"):
        cap = cv2.VideoCapture(int(source[4:]))
        i = 0
        while cap.isOpened():
            ok, fr = cap.read()
            if not ok:
                break
            yield f"cam_{i:06d}", fr[..., ::-1], {}
            i += 1
        cap.release(); return
    if source.startswith("genicam"):
        yield from _iter_genicam(cti or source.split(":", 1)[-1]); return
    p = Path(source)
    if p.is_dir():
        for f in sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT):
            yield from _iter(str(f), cti)
        return
    suf = p.suffix.lower()
    if suf == ".nd2":
        yield from _iter_nd2(p); return
    if suf in VID_EXT:
        cap = cv2.VideoCapture(str(p)); i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield f"{p.stem}_{i:06d}", fr[..., ::-1], {}
            i += 1
        cap.release(); return
    if suf in (".tif", ".tiff"):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    else:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 3:
            img = img[..., ::-1]
    if img is None:
        raise FileNotFoundError(source)
    yield p.stem, img, {}


def _iter_nd2(path: Path):
    """Iterate an .nd2 with the `nd2` package (tlambert03/nd2). One 2D (or 2.5D) frame per sequence index."""
    import nd2
    with nd2.ND2File(str(path)) as f:
        try:
            um_per_px = float(f.voxel_size().x)
        except Exception:
            um_per_px = None
        sizes = dict(f.sizes)
        n = f.attributes.sequenceCount if hasattr(f.attributes, "sequenceCount") else None
        n = n or int(np.prod([v for k, v in sizes.items() if k not in ("Y", "X", "C", "S")]) or 1)
        for i in range(n):
            fr = np.asarray(f.read_frame(i))  # (C, Y, X) or (Y, X)
            if fr.ndim == 3 and fr.shape[0] <= 4 and sizes.get("C", 1) == fr.shape[0]:
                fr = fr[0]  # first channel (brightfield/DIC) - choose with --channel in future
            meta = {"um_per_px": um_per_px}
            try:
                pos = f.frame_metadata(i).channels[0].position.stagePositionUm
                meta.update(stage_x_um=float(pos.x), stage_y_um=float(pos.y), stage_z_um=float(pos.z))
            except Exception:
                pass
            yield f"{path.stem}_seq{i:05d}", fr, meta


def _iter_genicam(cti: str):
    """GenICam cameras via `harvesters` (optional; pip install harvesters). cti = path to the GenTL producer."""
    from harvesters.core import Harvester
    h = Harvester()
    h.add_file(cti)
    h.update()
    ia = h.create(0)
    ia.start()
    i = 0
    try:
        while True:
            with ia.fetch() as buf:
                comp = buf.payload.components[0]
                fr = comp.data.reshape(comp.height, comp.width).copy()
            yield f"genicam_{i:06d}", fr, {}
            i += 1
    finally:
        ia.stop(); ia.destroy(); h.reset()
