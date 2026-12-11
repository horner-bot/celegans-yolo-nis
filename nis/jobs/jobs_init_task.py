# ==== Paste into the FIRST "System > Python Script" task of the JOB (name it e.g. PyInit) ====
# Runs once before the acquisition loop. Puts the repo on sys.path and creates the persistent
# FrameProcessor (HTTP client to the out-of-process detector server) stored on the limjob module,
# following Nikon's "share state between Python tasks" pattern.
# IMPORTANT: 'limjob' must be imported like this (not from nor as)   [Nikon docs]
import limjob
import sys

REPO = r"C:\celegans-yolo-nis"          # <- clone location on the workstation
for p in (REPO + r"\src", REPO + r"\nis\jobs"):
    if p not in sys.path:
        sys.path.append(p)

import limjob_adapter as la


def run(imgs: tuple[limjob.Image], Job: limjob.JobParam, macro: limjob.MacroParam, ctx: limjob.RunContext):
    if getattr(limjob, "celegans_proc", None) is None:
        cfg = la.TaskConfig(
            task_name="PyDetect",                 # name of the per-frame task below
            server_url="http://127.0.0.1:8765",
            conf=0.30,
            stop_class="viable_embryo",
            stop_count=200,                       # stop when 200 viable embryos have been seen
            center_class=None,                    # 'worm' to recentre on worms
            pointset_task=None,                   # e.g. 'NewPointSet'
            csv_path=r"C:\celegans-runs\detections.csv",
        )
        proc = la.FrameProcessor(cfg)
        from celegans_det.client import DetectClient
        print("[celegans] server:", DetectClient(cfg.server_url).health())
        setattr(limjob, "celegans_proc", proc)
