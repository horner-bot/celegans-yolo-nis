# GA3 Python node: YOLO11 C. elegans detector -> 3 binary layers + painted id binary + detections table.
#
# Node setup (GA3 editor, "Python" node in ND Processing & Conversions):
#   Inputs : inp[0] = Channel (brightfield or DIC channel)
#   Outputs: out[0] Binary "viable_embryo", out[1] Binary "nonviable_embryo", out[2] Binary "worm",
#            out[3] Binary "det_ids" (Int32 painted), out[4] Table "YoloDetections"
#   User parameters: P0 mode ("server"|"local") , P1 weights/URL (str, Path control), P2 conf (float)
#   Python: "Run out of process" with the workstation conda env (torch/TensorRT) when mode=local;
#           built-in Python is enough for mode=server (stdlib + numpy client only).
#
# API facts used (Nikon NIS-Elements AR help: "ND Processing & Conversions > Python" and GA3 Python
# integration examples; limnode.py published in Laboratory-Imaging/GA3-examples NIS_v6.20):
#   output(): out[i].makeNew(name, color) for binaries, .makeInt32(); tables .makeNew(name).withIntCol/
#             withFloatCol/withStringCol(title, unit)
#   run():    inp[0].data / out[i].data are 4D (z, y, x, c); binaries uint8 (0/1) or int32 (ids);
#             tables out[i].withColData([cols], [[col values]...])
#   child:    if __name__ == '__main__': limnode.child_main(run, output, build)
# VERIFY against NIS-Elements docs: function arity differs between versions. The v6.20 limnode.py
# calls output(inp, out), build(loops), run(inp, out, ctx); the current help text shows
# output(inp, out, par), build(par, loops), run(inp, out, par, ctx). The *args signatures below accept both.
# VERIFY: multi-row tables per frame (one row per detection) - confirm loop/object column semantics.

# IMPORTANT: 'limnode' must be imported like this (not from nor as)
import limnode

CLASSES = ["viable_embryo", "nonviable_embryo", "worm"]
COLORS = ["#00FF00", "#FF00FF", "#00C8FF"]
_det = None          # persistent detector / client (module state survives between run() calls)


def _par(args, i, default):
    try:
        par = args[0] if len(args) and not hasattr(args[0], "finalCall") else None
        v = par[i].value if hasattr(par[i], "value") else par[i]   # VERIFY UserPar access pattern
        return v if v not in (None, "") else default
    except Exception:
        return default


def output(inp, out, *args):
    for i, (n, c) in enumerate(zip(CLASSES, COLORS)):
        out[i].makeNew(n, c)
    out[3].makeNew("det_ids", "#FFFF00").makeInt32()
    unit_x = inp[0].units[0] if hasattr(inp[0], "units") else None
    (out[4].makeNew("YoloDetections").withStringCol("Class").withIntCol("ClassId").withFloatCol("Confidence")
        .withFloatCol("X1", unit_x).withFloatCol("Y1", unit_x).withFloatCol("X2", unit_x).withFloatCol("Y2", unit_x)
        .withFloatCol("CenterX", unit_x).withFloatCol("CenterY", unit_x))


def build(*args):
    return None   # one call per frame


def run(inp, out, *args):
    import numpy as np
    global _det
    ctx = args[-1]
    mode = _par(args, 0, "server")
    target = _par(args, 1, "http://127.0.0.1:8765")
    conf = float(_par(args, 2, 0.30))
    frame = inp[0].data            # (z, y, x, c); valid only during this call
    if _det is None:
        if mode == "server":
            from celegans_det.client import DetectClient   # repo src/ must be on sys.path / site-packages
            cl = DetectClient(target)
            _det = lambda fr: cl.detect(fr, conf=conf)
        else:
            from celegans_det.cache import get_detector
            d = get_detector(target, conf=conf)
            _det = lambda fr: d.predict(fr).to_dict()
    res = _det(np.copy(frame[0:1, :, :, 0:1]))
    h, w = frame.shape[1], frame.shape[2]
    ids = np.zeros((h, w), np.int32)
    cols = {k: [] for k in ("Class", "ClassId", "Confidence", "X1", "Y1", "X2", "Y2", "CenterX", "CenterY")}
    cal = 1.0
    try:
        cal = float(inp[0].calibration[0]) if inp[0].calibrated[0] else 1.0   # um/px
    except Exception:
        pass
    for i, d in enumerate(res["detections"], start=1):
        x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(np.ceil(d["x2"])), int(np.ceil(d["y2"]))
        ci = int(d["cls"])
        out[ci].data[0, y1:y2, x1:x2, 0] = 1
        ids[y1:y2, x1:x2] = i
        for k, v in (("Class", d["label"]), ("ClassId", ci), ("Confidence", float(d["conf"])),
                     ("X1", x1 * cal), ("Y1", y1 * cal), ("X2", x2 * cal), ("Y2", y2 * cal),
                     ("CenterX", d["cx"] * cal), ("CenterY", d["cy"] * cal)):
            cols[k].append(v)
    out[3].data[0, :, :, 0] = ids
    if res["detections"]:
        out[4].withColData(list(cols.keys()), [cols[k] for k in cols])


# child process initialization (when outproc is set)
if __name__ == '__main__':
    from limnode import print
    limnode.child_main(run, output, build)
