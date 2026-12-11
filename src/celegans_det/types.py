from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int
    label: str
    # optional global (stage) coordinates in micrometres, filled by tiling/stitching
    stage_x_um: Optional[float] = None
    stage_y_um: Optional[float] = None
    tile_id: Optional[str] = None

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cx"], d["cy"] = self.cx, self.cy
        return d


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    image_shape: tuple[int, int] = (0, 0)  # (H, W)
    timings_ms: dict = field(default_factory=dict)  # preprocess / inference / postprocess / total

    def counts(self) -> dict[str, int]:
        from .classes import CLASS_NAMES
        c = {n: 0 for n in CLASS_NAMES}
        for d in self.detections:
            c[d.label] = c.get(d.label, 0) + 1
        return c

    def as_arrays(self):
        """Return (boxes[N,4] xyxy, scores[N], classes[N])."""
        if not self.detections:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
        b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in self.detections], np.float32)
        s = np.array([d.conf for d in self.detections], np.float32)
        c = np.array([d.cls for d in self.detections], np.int32)
        return b, s, c

    def to_dict(self) -> dict:
        return {"image_shape": list(self.image_shape), "timings_ms": self.timings_ms,
                "counts": self.counts(), "detections": [d.to_dict() for d in self.detections]}
