"""Minimal client for the inference server. Depends only on numpy + stdlib (both ship with NIS-Elements),
so it can be imported inside a JOBS Python Script task or a GA3 Python node without installing anything."""
from __future__ import annotations
import io, json, urllib.request
import numpy as np


class DetectClient:
    def __init__(self, url: str = "http://127.0.0.1:8765", timeout: float = 10.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict:
        with urllib.request.urlopen(self.url + "/health", timeout=self.timeout) as r:
            return json.loads(r.read())

    def detect(self, frame: np.ndarray, conf: float | None = None, iou: float | None = None,
               tile: int | None = None) -> dict:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(frame), allow_pickle=False)  # read-only limjob arrays are fine to save
        q = "&".join(f"{k}={v}" for k, v in (("conf", conf), ("iou", iou), ("tile", tile)) if v is not None)
        req = urllib.request.Request(self.url + "/detect" + ("?" + q if q else ""), data=buf.getvalue(),
                                     headers={"Content-Type": "application/octet-stream"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())
