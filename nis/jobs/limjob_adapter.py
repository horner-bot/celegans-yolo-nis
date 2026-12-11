"""Thin adapter between NIS-Elements JOBS ``limjob`` objects and the detector.

Everything NIS-specific is in this file. Each call is tagged:

  [DOC] verified against Nikon/LIM documentation (links in docs/NIS_INTEGRATION.md, section "API sources")
  # VERIFY against NIS-Elements docs  -> not found in public docs; isolated here, disabled or configurable

Sources read (Dec 2026):
  * JOBS-examples NIS_v7.01 / v7.10 "Python in JOBS" README (limjob run() signature, Image API,
    PointSetParam, DeviceManager XY_* functions, module-level state, nis.mac, pip.bat warning)
  * NIS-Elements AR help "System > Python Script" task page
  * JOBS-examples NIS_v6.10 61-JOBs-Python-3-HW_control (Job.<Task>.<Param>, Job.ProgressHtml)

This module must stay importable inside the NIS embedded Python: only stdlib + numpy here.
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


# ----------------------------------------------------------------------------------------------
# Frames in
# ----------------------------------------------------------------------------------------------
def frame_from_image(img: Any, z: int | None = 0, component: int | None = 0) -> np.ndarray:
    """[DOC] limjob.Image.array() -> read-only 4D ndarray (Z, Y, X, Component).

    z=None keeps the whole Z stack (e.g. 3 planes for the 2.5D model); component=None keeps all
    components. Returned array is a view; copy before keeping it beyond run().
    """
    a = img.array()
    if z is not None:
        a = a[z:z + 1]
    if component is not None:
        a = a[..., component:component + 1]
    return a


def image_info(img: Any) -> dict:
    """[DOC] Image attributes: componentCount, bitsPerComponent, size (W,H,D), calibration, units, calibrated."""
    info = {}
    for k in ("componentCount", "bitsPerComponent", "size", "calibration", "calibrated", "units", "alignment"):
        try:
            v = getattr(img, k)
            info[k] = v() if callable(v) else v  # docs list size as attribute but the note calls size(); accept both
        except Exception:
            pass
    return info


def px_to_stage(img: Any, xs: list[float], ys: list[float]):
    """[DOC] Image.transformPxToStage(x|list, y|list) -> (x|list, y|list) stage coordinates (um).
    Python floats only - Nikon warns NIS functions do not accept numpy scalar types."""
    return img.transformPxToStage([float(x) for x in xs], [float(y) for y in ys])


# ----------------------------------------------------------------------------------------------
# Results out
# ----------------------------------------------------------------------------------------------
def set_task_param(Job: Any, task: str, name: str, value: Any) -> None:
    """[DOC] Job.<TaskName>.<Param> = value. Arrays must be assigned whole (tuple/list), numbers as python types.
    Task parameters must first be created in the Python Script task GUI (Name/Type/Initial value)."""
    if isinstance(value, np.ndarray):
        value = tuple(value.tolist())
    elif isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.floating,)):
        value = float(value)
    setattr(getattr(Job, task), name, value)


def get_task_param(Job: Any, task: str, name: str, default=None):
    try:
        return getattr(getattr(Job, task), name)
    except Exception:
        return default


def append_points(Job: Any, pointset_task: str, xs: list[float], ys: list[float], zs: list[float] | None = None):
    """[DOC] limjob.PointSetParam.append(x|list, y|list, z|list=None) on Job.<PointSetTask>.PointSet.
    Use a 'New Point Set' (or similar) task earlier in the JOB as the container."""
    ps = getattr(Job, pointset_task).PointSet
    if not xs:
        return
    if zs is None:
        ps.append([float(x) for x in xs], [float(y) for y in ys])
    else:
        ps.append([float(x) for x in xs], [float(y) for y in ys], [float(z) for z in zs])


def set_progress_html(Job: Any, html: str) -> bool:
    """Job.ProgressHtml is used in Nikon's HW-control example to show HTML in the JOBS progress window.
    # VERIFY against NIS-Elements docs: not listed in the Python Script task reference, only seen in that example.
    """
    try:
        Job.ProgressHtml = html
        return True
    except Exception:
        return False


def write_binary_layer(*_a, **_k):
    """Writing a binary layer *from a JOBS Python Script task* is not documented.
    # VERIFY against NIS-Elements docs
    Supported, documented path instead: run nis/ga3/ga3_yolo_node.py inside a GA3 recipe
    ('General Analysis 3' task in the JOB) - GA3 Python nodes have documented binary outputs
    (out[i].makeNew(name, color); out[i].data[:] = uint8/int32 array)."""
    raise NotImplementedError("Use the GA3 Python node for binary layers (see docs/NIS_INTEGRATION.md)")


@dataclass
class RoiConfig:
    """ROI creation via a NIS macro function. The macro name and argument order are NOT verified.
    # VERIFY against NIS-Elements docs (macro reference, ROI section) and fill in, e.g. via the
    # Python editor auto-complete on nis.mac. Disabled (None) by default."""
    macro_name: Optional[str] = None
    arg_builder: Optional[Callable[[float, float, float, float], tuple]] = None


def add_roi_rect(nis_mod: Any, cfg: RoiConfig, x1, y1, x2, y2) -> bool:
    if not cfg.macro_name or nis_mod is None:
        return False
    fn = getattr(nis_mod.mac, cfg.macro_name)  # [DOC] nis.mac.<MacroFunction>(...) calling convention
    args = cfg.arg_builder(x1, y1, x2, y2) if cfg.arg_builder else (int(x1), int(y1), int(x2), int(y2))
    fn(*args)
    return True


# ----------------------------------------------------------------------------------------------
# Hardware hooks
# ----------------------------------------------------------------------------------------------
@dataclass
class DeviceAPI:
    """[DOC] DeviceManager API: XY_GetPosition, XY_Move, XY_MoveRelative, Z_GetPosition, Z_Move, Z_MoveRelative
    (micrometres; Nikon marks it *experimental, may change in next version*). These are injected as globals
    into the Python Script task module, so the task script passes ``globals()`` to :meth:`from_globals`."""
    XY_GetPosition: Optional[Callable] = None
    XY_Move: Optional[Callable] = None
    XY_MoveRelative: Optional[Callable] = None
    Z_GetPosition: Optional[Callable] = None
    Z_Move: Optional[Callable] = None

    @classmethod
    def from_globals(cls, g: dict) -> "DeviceAPI":
        return cls(**{k: g.get(k) for k in cls.__dataclass_fields__})

    @property
    def available(self) -> bool:
        return self.XY_Move is not None


def center_on(dev: DeviceAPI, stage_x: float, stage_y: float, dry_run: bool = False) -> bool:
    """Move stage so (stage_x, stage_y) [um, from transformPxToStage] is in the FOV centre."""
    if dry_run or not dev.available:
        return False
    dev.XY_Move(float(stage_x), float(stage_y))
    return True


def request_stop(Job: Any, task: str, flag_param: str = "StopFlag") -> None:
    """Stop acquisition using documented JOBS building blocks: set a task parameter that a
    'Conditions > Condition (If)' task tests, whose body holds 'System > Finish' (keeps images) or
    'System > Abort' (discards). # VERIFY the Condition expression syntax for referencing a Python
    task parameter on your NIS version (e.g. PythonScript.StopFlag == 1)."""
    set_task_param(Job, task, flag_param, 1)


def should_abort(ctx: Any) -> bool:
    """[DOC] ctx.shouldAbort() - only meaningful when the task runs in the JOBS (side) thread."""
    try:
        f = ctx.shouldAbort
        return bool(f() if callable(f) else f)
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------
# Per-frame pipeline used by jobs_detect_task.py
# ----------------------------------------------------------------------------------------------
@dataclass
class TaskConfig:
    task_name: str = "PythonScript"         # name of the Python Script task (as shown in the JOB)
    server_url: str = "http://127.0.0.1:8765"
    conf: float = 0.30
    tile: int | None = None
    z: int | None = 0                        # None + 3 planes -> 2.5D input
    component: int | None = 0
    stop_class: str = "viable_embryo"
    stop_count: int | None = None            # stop acquisition when cumulative count >= this
    center_class: str | None = None          # e.g. 'worm' -> move stage to the best detection
    center_min_conf: float = 0.6
    pointset_task: str | None = None         # e.g. 'NewPointSet' -> store detections as stage points
    pointset_classes: tuple = ("viable_embryo", "nonviable_embryo", "worm")
    csv_path: str | None = None              # append per-detection rows (results table on disk)
    dry_run_hw: bool = False
    roi: RoiConfig = field(default_factory=RoiConfig)


class FrameProcessor:
    """Holds the persistent client/session and cumulative state between run() calls."""

    def __init__(self, cfg: TaskConfig, detect_fn: Callable[[np.ndarray], dict] | None = None):
        self.cfg = cfg
        if detect_fn is None:
            from celegans_det.client import DetectClient
            client = DetectClient(cfg.server_url)
            detect_fn = lambda fr: client.detect(fr, conf=cfg.conf, tile=cfg.tile)
        self.detect_fn = detect_fn
        self.total = {}
        self.frames = 0
        self.stopped = False

    def process(self, imgs, Job, macro=None, ctx=None, device: DeviceAPI | None = None, nis_mod=None) -> dict:
        cfg = self.cfg
        img = imgs[0]
        frame = frame_from_image(img, cfg.z, cfg.component)
        t0 = time.perf_counter()
        res = self.detect_fn(frame)
        rt = (time.perf_counter() - t0) * 1e3
        dets = res["detections"]
        self.frames += 1
        for k, v in res["counts"].items():
            self.total[k] = self.total.get(k, 0) + v

        # stage coordinates for each detection centre  [DOC transformPxToStage]
        if dets:
            try:
                sx, sy = px_to_stage(img, [d["cx"] for d in dets], [d["cy"] for d in dets])
                sx = sx if isinstance(sx, (list, tuple)) else [sx]
                sy = sy if isinstance(sy, (list, tuple)) else [sy]
                for d, x, y in zip(dets, sx, sy):
                    d["stage_x_um"], d["stage_y_um"] = float(x), float(y)
            except Exception:
                pass

        # results -> task parameters (visible to other tasks / Expression / Condition)
        counts = res["counts"]
        for k in ("viable_embryo", "nonviable_embryo", "worm"):
            _safe(set_task_param, Job, cfg.task_name, f"n_{k}", int(counts.get(k, 0)))
            _safe(set_task_param, Job, cfg.task_name, f"total_{k}", int(self.total.get(k, 0)))
        _safe(set_task_param, Job, cfg.task_name, "last_result_json", json.dumps(res)[:60000])

        # detections -> point set (stage coordinates)
        if cfg.pointset_task:
            pts = [d for d in dets if d["label"] in cfg.pointset_classes and "stage_x_um" in d]
            _safe(append_points, Job, cfg.pointset_task, [d["stage_x_um"] for d in pts], [d["stage_y_um"] for d in pts])

        # optional ROI (unverified macro; disabled by default)
        for d in dets:
            _safe(add_roi_rect, nis_mod, cfg.roi, d["x1"], d["y1"], d["x2"], d["y2"])

        # results table on disk
        if cfg.csv_path:
            _append_csv(cfg.csv_path, self.frames, dets)

        actions = []
        # hardware trigger 1: centre the best detection of a class
        if cfg.center_class and device is not None:
            cand = [d for d in dets if d["label"] == cfg.center_class and d["conf"] >= cfg.center_min_conf
                    and "stage_x_um" in d]
            if cand:
                best = max(cand, key=lambda d: d["conf"])
                if center_on(device, best["stage_x_um"], best["stage_y_um"], cfg.dry_run_hw):
                    actions.append(f"XY_Move({best['stage_x_um']:.1f},{best['stage_y_um']:.1f})")
        # hardware trigger 2: stop on threshold
        if cfg.stop_count and self.total.get(cfg.stop_class, 0) >= cfg.stop_count and not self.stopped:
            _safe(request_stop, Job, cfg.task_name)
            self.stopped = True
            actions.append("StopFlag=1")

        html = (f"<b>frame {self.frames}</b> {counts} | total {self.total} | "
                f"rt {rt:.1f} ms (server {res['timings_ms'].get('total', float('nan')):.1f} ms) {' '.join(actions)}")
        set_progress_html(Job, html)
        print(html)  # [DOC] print() goes to the NIS log file
        return {"result": res, "actions": actions, "roundtrip_ms": rt}


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # never let a bookkeeping failure kill the acquisition
        print(f"[celegans] {fn.__name__} failed: {e!r}")


def _append_csv(path, frame_no, dets):
    import csv, os
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["frame", "label", "conf", "x1", "y1", "x2", "y2", "stage_x_um", "stage_y_um"])
        for d in dets:
            w.writerow([frame_no, d["label"], round(d["conf"], 4), round(d["x1"], 1), round(d["y1"], 1),
                        round(d["x2"], 1), round(d["y2"], 1), d.get("stage_x_um", ""), d.get("stage_y_um", "")])
