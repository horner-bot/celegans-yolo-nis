"""SAM2-assisted annotation: turn rough boxes/points into masks and write LabelMe JSON for review.

Workflow: (1) annotator drops quick rectangles in LabelMe (or a point per object), (2) this script
runs SAM2 with those prompts and writes refined polygons + tight boxes back into the LabelMe JSON
(label kept, flag 'sam2': true), (3) annotator reviews/fixes in LabelMe, (4) labelme2yolo converts.

Requires: pip install sam2 (facebookresearch/sam2) and a checkpoint, e.g. sam2.1_hiera_small.
# VERIFY: SAM2 API names below follow the facebookresearch/sam2 README (SAM2ImagePredictor.from_pretrained,
# set_image, predict(box=...)); check against the installed version.
"""
import argparse, json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("labelme_dir")
    ap.add_argument("--model", default="facebook/sam2.1-hiera-small")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import cv2, torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor.from_pretrained(a.model, device=a.device)
    for jp in sorted(Path(a.labelme_dir).glob("*.json")):
        js = json.loads(jp.read_text())
        img = cv2.imread(str(jp.parent / js["imagePath"]), cv2.IMREAD_UNCHANGED)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, -1)
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        with torch.inference_mode():
            pred.set_image(img)
            new = []
            for s in js["shapes"]:
                p = np.asarray(s["points"], float)
                box = np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
                if s.get("shape_type") == "point":
                    masks, sc, _ = pred.predict(point_coords=p[:1], point_labels=np.array([1]), multimask_output=True)
                else:
                    masks, sc, _ = pred.predict(box=box[None], multimask_output=False)
                m = masks[int(np.argmax(sc))].astype(np.uint8)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    new.append(s); continue
                c = max(cnts, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 1.5, True)[:, 0, :]
                new.append({"label": s["label"], "points": c.tolist(), "shape_type": "polygon",
                            "flags": {"sam2": True}, "group_id": s.get("group_id")})
        js["shapes"] = new
        jp.write_text(json.dumps(js, indent=1))
        print("refined", jp.name, len(new))


if __name__ == "__main__":
    main()
