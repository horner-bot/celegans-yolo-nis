"""Microscopy-specific preprocessing: bit-depth normalisation, grayscale->3ch, 2.5D z-stacking, letterbox."""
from __future__ import annotations
import numpy as np


def normalize_to_uint8(img: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5,
                       bits_per_component: int | None = None) -> np.ndarray:
    """Map 8/10/12/14/16-bit or float frames to uint8 with percentile stretch.

    NIS-Elements stores 10/12/14-bit data in uint16, so the dtype max is misleading
    (Nikon GA3 docs say to use bitsPerComponent). Percentile stretch makes brightfield
    and DIC frames from different cameras/exposures comparable.
    """
    if img.dtype == np.uint8 and lo_pct <= 0 and hi_pct >= 100:
        return img
    a = img.astype(np.float32)
    if lo_pct <= 0 and hi_pct >= 100 and bits_per_component:
        lo, hi = 0.0, float(2 ** bits_per_component - 1)
    else:
        lo, hi = np.percentile(a, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1.0
    a = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255)
    return a.astype(np.uint8)


def to_hwc3(img: np.ndarray) -> np.ndarray:
    """Accept (H,W), (H,W,1), (H,W,3), (Z,Y,X,C) [NIS limjob/limnode layout] and return (H,W,3) uint8.

    A 4D (Z,Y,X,C) array with Z==3 and C==1 is treated as a 2.5D stack (three focal planes
    mapped to the three input channels, an idea borrowed from EmbryoMAE-Det's 2.5D input).
    Otherwise the first Z plane is used.
    """
    a = np.asarray(img)
    if a.ndim == 4:
        z, _, _, c = a.shape
        if z == 3 and c == 1:
            a = np.stack([normalize_to_uint8(a[i, :, :, 0]) for i in range(3)], axis=-1)
            return a
        a = a[0]
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim == 2:
        a = normalize_to_uint8(a) if a.dtype != np.uint8 else a
        return np.repeat(a[..., None], 3, axis=-1)
    if a.ndim == 3 and a.shape[-1] >= 3:
        a = a[..., :3]
        return a if a.dtype == np.uint8 else normalize_to_uint8(a)
    raise ValueError(f"Unsupported image shape {a.shape}")


def letterbox(img: np.ndarray, size: int = 640, pad_value: int = 114):
    """Resize keeping aspect ratio and pad to (size,size). Returns img, scale, (pad_x, pad_y)."""
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    out = np.full((size, size, 3), pad_value, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = resized
    return out, r, (px, py)
