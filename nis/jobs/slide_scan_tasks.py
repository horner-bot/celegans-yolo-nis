"""Code for the three Python tasks of the slide-scan JOB (copy each run_* body into its task, or
import this module after PyInit put the repo on sys.path and call the function from a 3-line task)."""
from __future__ import annotations
import json
import limjob_adapter as la


def make_grid(Job, pointset_task: str, rect_um: dict, fov_w_um: float, fov_h_um: float, overlap=0.15):
    """[DOC] PointSetParam.set(x[], y[]) fills a point set that 'Loop over Points' iterates."""
    from celegans_det.stitch import tile_grid
    pts = tile_grid(rect_um["x_min"], rect_um["y_min"], rect_um["x_max"], rect_um["y_max"], fov_w_um, fov_h_um, overlap)
    ps = getattr(Job, pointset_task).PointSet
    ps.set([float(p[0]) for p in pts], [float(p[1]) for p in pts])
    return len(pts)


class ScanAccumulator:
    def __init__(self, client, conf=0.3, tile=1024):
        self.client, self.conf, self.tile = client, conf, tile
        self.stage_dets = []
        self.n_tiles = 0

    def on_tile(self, img, tile_id: str):
        from celegans_det.types import Detection
        res = self.client.detect(la.frame_from_image(img), conf=self.conf, tile=self.tile)
        dets = res["detections"]
        self.n_tiles += 1
        if not dets:
            return 0
        xs = [d["x1"] for d in dets] + [d["x2"] for d in dets]
        ys = [d["y1"] for d in dets] + [d["y2"] for d in dets]
        sx, sy = la.px_to_stage(img, xs, ys)    # [DOC] transformPxToStage handles orientation
        n = len(dets)
        for i, d in enumerate(dets):
            x1, x2 = sorted((sx[i], sx[n + i])); y1, y2 = sorted((sy[i], sy[n + i]))
            self.stage_dets.append(Detection(x1, y1, x2, y2, d["conf"], d["cls"], d["label"],
                                             (x1 + x2) / 2, (y1 + y2) / 2, tile_id))
        return n

    def finish(self, csv_path: str, iou=0.4, ios=0.7):
        from celegans_det.stitch import dedupe_global
        uniq = dedupe_global(self.stage_dets, iou, ios)
        with open(csv_path, "w") as fh:
            fh.write("label,conf,stage_x_um,stage_y_um,x1_um,y1_um,x2_um,y2_um,tile\n")
            for d in uniq:
                fh.write(f"{d.label},{d.conf:.4f},{d.stage_x_um:.2f},{d.stage_y_um:.2f},{d.x1:.2f},{d.y1:.2f},"
                         f"{d.x2:.2f},{d.y2:.2f},{d.tile_id}\n")
        counts = {}
        for d in uniq:
            counts[d.label] = counts.get(d.label, 0) + 1
        return {"tiles": self.n_tiles, "raw": len(self.stage_dets), "unique": len(uniq), "counts": counts}
