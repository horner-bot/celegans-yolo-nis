"""Process-wide detector cache so NIS JOBS / GA3 never reload the model per frame.

Nikon's JOBS docs: Python tasks run in one interpreter inside NIS-Elements and modules are
singletons, so module-level state survives between run() calls. This cache is keyed by
(weights, backend, imgsz, ...).
"""
from __future__ import annotations
import threading

_LOCK = threading.Lock()
_CACHE: dict = {}


def get_detector(weights: str, **kw):
    key = (str(weights), tuple(sorted(kw.items())))
    with _LOCK:
        det = _CACHE.get(key)
        if det is None:
            from .detector import Detector
            det = Detector(weights, **kw)
            try:
                det.warmup(2)
            except Exception:
                pass
            _CACHE[key] = det
        return det


def clear():
    with _LOCK:
        _CACHE.clear()
