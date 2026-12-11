"""One-command quickstart: make a synthetic frame, run the bundled synthetic-trained ONNX model,
write an annotated PNG + detections.csv + detections.json under ./quickstart_out.

    celegans-quickstart                 # synthetic demo frame
    celegans-quickstart --source x.nd2   # your own image / folder / .nd2 (same outputs)

The bundled model (models/celegans_synthetic_yolo11n.onnx) was trained for 5 epochs on SYNTHETIC images.
Its detections on real slides are meaningless until it is retrained on annotated real data.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

BUNDLED_NAME = "celegans_synthetic_yolo11n.onnx"


def find_bundled() -> Path | None:
    here = Path(__file__).resolve()
    for c in (Path.cwd() / "models" / BUNDLED_NAME, here.parents[2] / "models" / BUNDLED_NAME,
              here.parent / "models" / BUNDLED_NAME):
        if c.exists():
            return c
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None, help="image | folder | video | .nd2 | cam:<idx> (default: synthetic frame)")
    ap.add_argument("--weights", default=None, help=f"default: bundled models/{BUNDLED_NAME}")
    ap.add_argument("--out", default="quickstart_out")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tile", type=int, default=None, help="slice large frames (default 640 when source > 1024 px)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    import cv2
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = a.source
    if src is None:
        from .synth import render_frame
        img, _ = render_frame(1024, 1024, 12, 5, 2, seed=a.seed)
        src = str(out / "synthetic_input.png")
        cv2.imwrite(src, img)
    w = Path(a.weights) if a.weights else find_bundled()
    if w is None or not Path(w).exists():
        sys.exit(f"Bundled model models/{BUNDLED_NAME} not found. Run from the repo root, or pass --weights <file.onnx|.pt>.")
    from .cli import run
    argv2 = ["--weights", str(w), "--source", str(src), "--out", str(out), "--conf", str(a.conf)]
    if a.tile:
        argv2 += ["--tile", str(a.tile)]
    run(argv2)
    pngs = sorted(out.glob("*_det.png"))
    print("\nAnnotated output:", ", ".join(str(p) for p in pngs) or str(out / "annotated.mp4"))
    print("Results:", out / "detections.csv", "and", out / "detections.json")
    print("NOTE: the bundled model is trained only on synthetic data; detections on real slides are meaningless "
          "until it is retrained on annotated real data (see README > Training data plan).")


if __name__ == "__main__":
    main()
