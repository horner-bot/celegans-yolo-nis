"""C. elegans embryo / worm detector (YOLO11) for Nikon NIS-Elements workflows."""
from .classes import CLASS_NAMES, CLASS_COLORS
from .types import Detection, DetectionResult

__all__ = ["CLASS_NAMES", "CLASS_COLORS", "Detection", "DetectionResult"]
__version__ = "0.1.0"
