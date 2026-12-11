# ==== Paste into the per-frame "System > Python Script" task (name it PyDetect) ====
# Place it in the same loop level as the Capture task and add that image in "Input Images" (#0).
# Task parameters to create in the task GUI (Name / Type / Initial value):
#   n_viable_embryo, n_nonviable_embryo, n_worm, total_viable_embryo, total_nonviable_embryo,
#   total_worm (Integer, 0); StopFlag (Integer, 0); last_result_json (String, "")
# Leave "Execute in the main thread" OFF (responsive UI, ctx.shouldAbort()) unless you enable ROI macros.
import limjob
import limjob_adapter as la


def run(imgs: tuple[limjob.Image], Job: limjob.JobParam, macro: limjob.MacroParam, ctx: limjob.RunContext):
    proc = getattr(limjob, "celegans_proc", None)
    if proc is None:
        print("[celegans] PyInit task did not run"); return
    if la.should_abort(ctx):
        return
    dev = la.DeviceAPI.from_globals(globals())   # XY_Move & co. are injected as task globals [Nikon docs]
    proc.process(imgs, Job, macro, ctx, device=dev)
