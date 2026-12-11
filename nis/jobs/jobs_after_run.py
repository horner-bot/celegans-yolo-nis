# ==== Paste into "System > Execute Python After Run" ====
import limjob


def run(is_aborted: bool, job_run_key: int, Job: limjob.JobParam, macro: limjob.MacroParam, ctx: limjob.RunContext):
    proc = getattr(limjob, "celegans_proc", None)
    if proc is not None:
        print("[celegans] run finished; frames:", proc.frames, "totals:", proc.total, "aborted:", is_aborted)
        delattr(limjob, "celegans_proc")      # Nikon: attributes persist until NIS exits unless deleted
