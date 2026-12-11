"""Synthetic brightfield/DIC-like frames for smoke tests (NOT for training a real model).

Draws ellipsoid embryos with granular interiors (viable), dark/uniform shrunken embryos (non-viable)
and long sinusoidal worm bodies on a vignetted, noisy background; optionally a DIC-style relief.
Writes a YOLO dataset (images/{train,val}, labels/{train,val}) and a dataset YAML.
"""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np


def _background(h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / w, (yy - h / 2) / h)
    bg = 170 - 60 * r ** 2 + rng.normal(0, 4, (h, w))
    return bg


def render_frame(h=640, w=640, n_viable=4, n_nonviable=2, n_worms=1, dic=False, seed=None):
    import cv2
    rng = np.random.default_rng(seed)
    img = _background(h, w, rng)
    labels = []  # cls, cx, cy, bw, bh (normalised)

    def put_embryo(cls):
        a, b = rng.uniform(22, 30), rng.uniform(13, 18)  # ~50x30 um embryo at ~1 um/px
        if cls == 1:
            a, b = a * rng.uniform(0.75, 0.95), b * rng.uniform(0.8, 1.0)
        cx, cy = rng.uniform(a + 4, w - a - 4), rng.uniform(a + 4, h - a - 4)
        ang = rng.uniform(0, 180)
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (int(cx), int(cy)), (int(a), int(b)), ang, 0, 360, 1, -1)
        edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        mb = m.astype(bool)
        if cls == 0:
            tex = rng.normal(0, 18, (h, w))
            img[mb] = 125 + tex[mb]
        else:
            img[mb] = 85 + rng.normal(0, 3, mb.sum())
        img[edge] = 60
        x, y, bw, bh = cv2.boundingRect(m)
        labels.append([cls, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])

    for _ in range(n_viable):
        put_embryo(0)
    for _ in range(n_nonviable):
        put_embryo(1)
    for _ in range(n_worms):
        L = rng.uniform(0.5, 0.8) * min(h, w)
        x0, y0 = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
        th = rng.uniform(0, 2 * math.pi)
        t = np.linspace(0, 1, 60)
        px = x0 + (t - 0.5) * L * math.cos(th) + 15 * np.sin(t * 4 * math.pi) * -math.sin(th)
        py = y0 + (t - 0.5) * L * math.sin(th) + 15 * np.sin(t * 4 * math.pi) * math.cos(th)
        pts = np.stack([px.clip(2, w - 3), py.clip(2, h - 3)], 1).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.polylines(m, [pts], False, 1, thickness=int(rng.uniform(10, 16)))
        mb = m.astype(bool)
        img[mb] = 110 + rng.normal(0, 8, mb.sum())
        x, y, bw, bh = cv2.boundingRect(m)
        labels.append([2, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])

    img = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
    if dic:  # shear-like relief: derivative along a diagonal
        k = np.array([[0, 0, 0], [-1, 0, 1], [0, 0, 0]], np.float32) + np.array([[0, -1, 0], [0, 0, 0], [0, 1, 0]], np.float32)
        img = 128 + 1.5 * cv2.filter2D(img, -1, k)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, np.array(labels, np.float32)


def make_dataset(out: str | Path, n_train=40, n_val=10, size=640, seed=0):
    import cv2
    out = Path(out)
    for split, n in (("train", n_train), ("val", n_val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            s = seed * 100000 + (0 if split == "train" else 50000) + i
            rng = np.random.default_rng(s)
            img, lab = render_frame(size, size, int(rng.integers(2, 7)), int(rng.integers(1, 4)),
                                    int(rng.integers(0, 3)), dic=bool(i % 3 == 0), seed=s)
            cv2.imwrite(str(out / "images" / split / f"syn_{i:04d}.png"), img)
            np.savetxt(out / "labels" / split / f"syn_{i:04d}.txt", lab, fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f"])
    yaml_path = out / "dataset.yaml"
    yaml_path.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
                         "names:\n  0: viable_embryo\n  1: nonviable_embryo\n  2: worm\n")
    return yaml_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-val", type=int, default=10)
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args(argv)
    print(make_dataset(a.out, a.n_train, a.n_val, a.size))


if __name__ == "__main__":
    main()
