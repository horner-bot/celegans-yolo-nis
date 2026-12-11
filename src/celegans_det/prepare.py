"""Dataset preparation: grayscale->3ch PNG, percentile normalisation, optional SAHI-style training tiles,
and offline exact rot90 / contrast-gamma augmentation (Ultralytics has no rot90 or contrast op).
Labels follow the image: images/<split>/x.png <-> labels/<split>/x.txt."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .preprocess import to_hwc3
from .tiling import slice_yolo_dataset


def rot90_labels(lab: np.ndarray, k: int) -> np.ndarray:
    """Rotate YOLO labels by k*90 deg counter-clockwise (matches np.rot90 on the image)."""
    lab = lab.copy()
    for _ in range(k % 4):
        cx, cy, w, h = lab[:, 1].copy(), lab[:, 2].copy(), lab[:, 3].copy(), lab[:, 4].copy()
        lab[:, 1], lab[:, 2], lab[:, 3], lab[:, 4] = cy, 1 - cx, h, w
    return lab


def contrast_gamma(img: np.ndarray, rng) -> np.ndarray:
    a = img.astype(np.float32) / 255.0
    c = rng.uniform(0.7, 1.3); g = rng.uniform(0.7, 1.4); b = rng.uniform(-0.1, 0.1)
    a = np.clip(((a - 0.5) * c + 0.5 + b), 0, 1) ** g
    return (a * 255).astype(np.uint8)


def prepare(src: Path, out: Path, tile: int | None, overlap: float, rot90: bool, contrast_copies: int, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    n = 0
    for split in ("train", "val"):
        idir = src / "images" / split
        if not idir.exists():
            continue
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for ip in sorted(idir.iterdir()):
            img = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            img3 = to_hwc3(img)[..., 0]  # single plane; YOLO loader replicates gray->3ch
            lp = src / "labels" / split / (ip.stem + ".txt")
            lab = np.loadtxt(lp, ndmin=2).reshape(-1, 5) if lp.exists() and lp.stat().st_size else np.zeros((0, 5))
            pieces = [(img3, lab, "")] if not tile else [(t, l, f"_t{x}_{y}") for t, l, (x, y) in
                                                         slice_yolo_dataset(img3, lab, tile, overlap)]
            for im, lb, suf in pieces:
                variants = [(im, lb, "")]
                if split == "train" and rot90:
                    variants += [(np.ascontiguousarray(np.rot90(im, k)), rot90_labels(lb, k), f"_r{k}") for k in (1, 2, 3)]
                if split == "train":
                    variants += [(contrast_gamma(v[0], rng), v[1], v[2] + f"_c{j}") for v in list(variants)
                                 for j in range(contrast_copies)]
                for vi, vl, vs in variants:
                    name = f"{ip.stem}{suf}{vs}"
                    cv2.imwrite(str(out / "images" / split / f"{name}.png"), vi)
                    np.savetxt(out / "labels" / split / f"{name}.txt", vl, fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f"])
                    n += 1
    (out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
                                      "names:\n  0: viable_embryo\n  1: nonviable_embryo\n  2: worm\n")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--tile", type=int, default=None)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--rot90", action="store_true")
    ap.add_argument("--contrast-copies", type=int, default=0)
    a = ap.parse_args(argv)
    print(prepare(Path(a.src), Path(a.out), a.tile, a.overlap, a.rot90, a.contrast_copies), "images written")


if __name__ == "__main__":
    main()
