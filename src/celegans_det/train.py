"""Train YOLO11 on brightfield/DIC microscopy with microscopy-appropriate augmentation.

Key choices: hue/saturation jitter OFF (grayscale data), brightness via hsv_v, flips both axes,
rotation (online small angles + optional exact rot90 offline in prepare.py), mosaic on (small objects),
mixup off. Hyperparameters live in configs/train_microscopy.yaml and can be overridden on the CLI.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

DEFAULT_HYP = Path(__file__).resolve().parents[2] / "configs" / "train_microscopy.yaml"


def train(data: str, model: str = "yolo11s.pt", hyp: str | None = None, **over):
    from ultralytics import YOLO
    cfg = yaml.safe_load(Path(hyp or DEFAULT_HYP).read_text()) if Path(hyp or DEFAULT_HYP).exists() else {}
    cfg.update({k: v for k, v in over.items() if v is not None})
    if cfg.get("project"):  # Ultralytics nests relative projects under runs/detect/; make it absolute
        cfg["project"] = str(Path(cfg["project"]).resolve())
    m = YOLO(model)
    return m.train(data=data, **cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s.pt", help="yolo11{n,s,m,l,x}.pt (pretrained) or .yaml (scratch)")
    ap.add_argument("--hyp", default=None)
    ap.add_argument("--epochs", type=int); ap.add_argument("--imgsz", type=int); ap.add_argument("--batch", type=int)
    ap.add_argument("--device"); ap.add_argument("--project"); ap.add_argument("--name"); ap.add_argument("--workers", type=int)
    a = vars(ap.parse_args(argv))
    data, model, hyp = a.pop("data"), a.pop("model"), a.pop("hyp")
    train(data, model, hyp, **a)


if __name__ == "__main__":
    main()
