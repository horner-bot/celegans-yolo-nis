"""Convert LabelMe JSON (rectangles and/or polygons, e.g. SAM2-proposed masks) to YOLO detect labels.

* rectangle -> box; polygon / mask-derived polygon -> its bounding box
* label aliases are normalised to the three canonical classes
* writes images/<split>/ + labels/<split>/ with a deterministic split by file name hash
  (split by *slide/session* using --group-regex to avoid leakage between train and val).
"""
from __future__ import annotations
import argparse, base64, hashlib, json, re, shutil
from pathlib import Path
import numpy as np
from .classes import CLASS_IDS

ALIASES = {
    "viable": "viable_embryo", "embryo": "viable_embryo", "viable_embryo": "viable_embryo", "egg": "viable_embryo",
    "nonviable": "nonviable_embryo", "non_viable": "nonviable_embryo", "non-viable": "nonviable_embryo",
    "dead_embryo": "nonviable_embryo", "unfertilized": "nonviable_embryo", "nonviable_embryo": "nonviable_embryo",
    "worm": "worm", "larva": "worm", "adult": "worm", "l1": "worm", "l4": "worm",
}


def shape_to_box(shape: dict):
    pts = np.asarray(shape.get("points", []), float)
    if pts.size == 0:
        return None
    st = shape.get("shape_type", "polygon")
    if st == "circle" and len(pts) == 2:
        r = np.hypot(*(pts[1] - pts[0]))
        return pts[0][0] - r, pts[0][1] - r, pts[0][0] + r, pts[0][1] + r
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def convert_one(js: dict, strict=True):
    w, h = js["imageWidth"], js["imageHeight"]
    rows, unknown = [], []
    for s in js.get("shapes", []):
        name = ALIASES.get(s["label"].strip().lower().replace(" ", "_"))
        if name is None:
            unknown.append(s["label"]); continue
        b = shape_to_box(s)
        if b is None:
            continue
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        rows.append([CLASS_IDS[name], (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h])
    if unknown and strict:
        raise ValueError(f"Unknown labels {set(unknown)}; add them to ALIASES or pass --no-strict")
    return np.array(rows, np.float32).reshape(-1, 5)


def convert_dir(src: str | Path, out: str | Path, val_frac=0.2, group_regex: str | None = None, strict=True):
    src, out = Path(src), Path(out)
    n = 0
    for jp in sorted(src.rglob("*.json")):
        js = json.loads(jp.read_text())
        if "shapes" not in js:
            continue
        key = re.search(group_regex, jp.stem).group(0) if group_regex and re.search(group_regex, jp.stem) else jp.stem
        split = "val" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 < val_frac * 1000 else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        img_path = jp.parent / js["imagePath"] if js.get("imagePath") else None
        dst = out / "images" / split / (jp.stem + (img_path.suffix if img_path else ".png"))
        if img_path and img_path.exists():
            shutil.copy2(img_path, dst)
        elif js.get("imageData"):
            dst = dst.with_suffix(".png"); dst.write_bytes(base64.b64decode(js["imageData"]))
        else:
            continue
        lab = convert_one(js, strict)
        np.savetxt(out / "labels" / split / (jp.stem + ".txt"), lab, fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f"])
        n += 1
    (out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
                                      "names:\n  0: viable_embryo\n  1: nonviable_embryo\n  2: worm\n")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--group-regex", default=None, help=r"e.g. '^slide\d+' to keep a slide in one split")
    ap.add_argument("--no-strict", action="store_true")
    a = ap.parse_args(argv)
    print(f"converted {convert_dir(a.src, a.out, a.val_frac, a.group_regex, not a.no_strict)} files -> {a.out}")


if __name__ == "__main__":
    main()
