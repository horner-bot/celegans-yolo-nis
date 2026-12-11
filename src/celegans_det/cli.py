"""Standalone runner: same detector as NIS, on images / video / camera / GenICam / .nd2.

Outputs annotated frames (PNG or MP4), detections.csv, detections.json and summary.json.
Examples:
  celegans-detect --weights best.onnx --source slide.nd2 --out runs/val1 --tile 1024
  celegans-detect --weights best.engine --source cam:0 --show-fps --max-frames 500
"""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np

from .cache import get_detector
from .layers import draw
from .preprocess import to_hwc3
from .sources import iter_frames
from .stitch import TileInfo, to_stage_detections, dedupe_global


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="image|dir|video|.nd2|cam:<idx>|genicam:<cti>")
    ap.add_argument("--out", default="runs/detect")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--tile", type=int, default=None, help="slice frames larger than this (SAHI-style)")
    ap.add_argument("--tile-overlap", type=float, default=0.2)
    ap.add_argument("--backend", default="auto", choices=["auto", "ort", "ultralytics"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--video", action="store_true", help="write annotated.mp4 instead of PNGs")
    ap.add_argument("--no-save-images", action="store_true")
    ap.add_argument("--stop-count", type=int, default=None, help="stop when total detections of --stop-class reach N")
    ap.add_argument("--stop-class", default="viable_embryo")
    ap.add_argument("--global-dedupe", action="store_true", help="map nd2 tiles to stage um and dedupe overlaps")
    a = ap.parse_args(argv)

    import cv2
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    det = get_detector(a.weights, backend=a.backend, imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=a.device,
                       tile=a.tile, tile_overlap=a.tile_overlap)
    rows, per_frame, writer, global_dets = [], [], None, []
    total_cls = 0
    t_start = time.perf_counter()
    for fid, frame, meta in iter_frames(a.source, a.max_frames):
        res = det.predict(frame)
        if meta.get("stage_x_um") is not None and meta.get("um_per_px"):
            h, w = res.image_shape
            ti = TileInfo(fid, meta["stage_x_um"], meta["stage_y_um"], w, h, meta["um_per_px"])
            sd = to_stage_detections(res.detections, ti)
            for d, s in zip(res.detections, sd):
                d.stage_x_um, d.stage_y_um = s.stage_x_um, s.stage_y_um
            global_dets += sd
        for d in res.detections:
            rows.append({"frame": fid, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.to_dict().items()}})
        per_frame.append({"frame": fid, "counts": res.counts(), "timings_ms": res.timings_ms})
        if not a.no_save_images:
            vis = draw(to_hwc3(frame), res)
            if a.video:
                if writer is None:
                    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            else:
                cv2.imwrite(str(out / f"{fid}_det.png"), vis)
        total_cls += res.counts().get(a.stop_class, 0)
        if a.stop_count and total_cls >= a.stop_count:
            print(f"stop threshold reached: {a.stop_class}={total_cls} >= {a.stop_count}")
            break
    if writer is not None:
        writer.release()
    fields = ["frame", "label", "cls", "conf", "x1", "y1", "x2", "y2", "cx", "cy", "stage_x_um", "stage_y_um", "tile_id"]
    with open(out / "detections.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); wr.writeheader(); wr.writerows(rows)
    (out / "detections.json").write_text(json.dumps({"frames": per_frame, "detections": rows}, indent=1))
    summary = {"weights": a.weights, "backend": det.backend_name, "frames": len(per_frame), "detections": len(rows),
               "wall_s": round(time.perf_counter() - t_start, 3)}
    if a.global_dedupe and global_dets:
        g = dedupe_global(global_dets)
        summary["global_unique"] = {n: sum(1 for d in g if d.label == n) for n in det.names}
        with open(out / "global_detections.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["label", "conf", "stage_x_um", "stage_y_um", "tile_id"])
            for d in g:
                wr.writerow([d.label, round(d.conf, 4), round(d.stage_x_um, 2), round(d.stage_y_um, 2), d.tile_id])
    tot = {}
    for f in per_frame:
        for k, v in f["counts"].items():
            tot[k] = tot.get(k, 0) + v
    summary["counts"] = tot
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    run()
