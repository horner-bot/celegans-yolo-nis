# NIS-Elements API verification status

Checked on 2026-12-11 against public Nikon / Laboratory Imaging sources (copies of the text in `docs/research/`).
**[DOC]** = found in public documentation. **VERIFY** = not found; isolated in `nis/jobs/limjob_adapter.py` or
`nis/ga3/ga3_yolo_node.py` and tagged `# VERIFY against NIS-Elements docs`.

## JOBS `limjob` (Python Script task)

| API / behaviour | Status | Source |
|---|---|---|
| `import limjob` (plain import, "not from nor as") | DOC | JOBS-examples v7.01 Python_in_JOBs README; NIS AR help "System > Python Script" |
| `def run(imgs: tuple[limjob.Image], Job: limjob.JobParam, macro: limjob.MacroParam, ctx: limjob.RunContext)` | DOC | same |
| `imgs[i]` follows the `#` column of the Input Images table; same loop level as the producing task | DOC | same |
| `Image.array()` returns a read-only 4D ndarray (Z, Y, X, Component) | DOC | same |
| `Image.componentCount, bitsPerComponent, size, calibration, alignment, calibrated, units` | DOC | README "Image" section (`size` is (W,H,D); the note writes `size()`; adapter accepts both) |
| `Image.transformPxToStage(x|list, y|list)` | DOC | README "Image" section and example |
| `Job.<Task>.<Param>` read/write; arrays must be assigned whole; numpy scalars must become python int/float | DOC | README "Task Parameters" + warning |
| `limjob.PointSetParam.append(x, y, z=None)` / `.set(...)`, `Job.<PointSetTask>.PointSet.Positions[i].Position.Stage` | DOC | README "PointSet" and examples |
| `XY_GetPosition, XY_Move, XY_MoveRelative, Z_GetPosition, Z_Move, Z_MoveRelative` (um, global functions inside `run`) | DOC (Nikon: *experimental, may change*) | README "DeviceManager API" |
| `ctx.shouldAbort()` (side-thread execution only) | DOC | README "Execute in the main thread"; NIS AR help |
| `ctx.savedFiles()` (Execute Python After Run) | DOC | README example |
| `macro.<global_var>` read/write | DOC | README |
| `nis.mac.<MacroFunction>(...)`, `nis.ptr.*` pointer wrappers | DOC | README "Using NIS macro in Python" |
| Module-level state persists; `setattr(limjob, ...)` sharing; `sys.path.append` for own modules | DOC | README "Python code execution model", sharing-state and dedicated-module examples |
| Install packages with `pip.bat`; torch in embedded Python may break NIS; run heavy packages out of process / REST server | DOC | README "Available built-in python modules" |
| `Job.ProgressHtml = html` | **VERIFY** (only seen in the v6.10 HW-control example, not in the task reference) | `set_progress_html()` |
| Writing a **binary layer** from a JOBS Python Script task | **VERIFY** (not documented) - use the GA3 node instead | `write_binary_layer()` raises |
| Creating **ROIs** from Python (`nis.mac.<ROI macro>`) | **VERIFY** macro name and arguments; disabled by default | `RoiConfig`, `add_roi_rect()` |
| Condition (If) expression syntax referencing `PyDetect.StopFlag` | **VERIFY** on the installed version | `request_stop()` |
| Whether `XY_Move` may be called from the side (JOBS) thread | **VERIFY** (docs say some macro functions need the main thread; DeviceManager not specified) | `center_on()` |
| Units of `Image.calibration` (assumed um/px) and sign/orientation of `transformPxToStage` | **VERIFY** with a stage-micrometer slide | `px_to_stage()` |

## GA3 Python node (`limnode`)

| API / behaviour | Status | Source |
|---|---|---|
| Three functions `output`, `build`, `run`; `limnode.child_main(run, output, build)` under `__main__` for out-of-process | DOC | NIS AR help "ND Processing & Conversions"; GA3 Python integration page |
| `out[i].makeNew(name, color)`, `.makeInt32()`, `.makeUInt8()` for binaries; `makeNewMono`, `assign` for channels | DOC | same + `limnode.py` (GA3-examples NIS_v6.20) |
| Table: `makeNew(name).withIntCol/withFloatCol/withStringCol(title, unit)`; `out[i].withColData(cols, data)` | DOC | same |
| Data arrays 4D (z, y, x, c); binaries uint8 (0/1) or int32 (object ids); arrays only valid during `run` | DOC | same |
| `ctx.finalCall`, `ctx.shouldAbort` (property), `ReduceProgram`, `TwoPassProgram` | DOC | same |
| Function arity: v6.20 `limnode.py` calls `output(inp,out)`, `build(loops)`, `run(inp,out,ctx)`; the current help text says `output(inp,out,par)`, `build(par,loops)`, `run(inp,out,par,ctx)` | **VERIFY** - node uses `*args` to accept both | `ga3_yolo_node.py` |
| How user parameters `par[i]` expose their value | **VERIFY** | `_par()` |
| One table row per detection per frame (loop/object column semantics) | **VERIFY** | `run()` |
| `.ga3` file format | **Not documented** (binary). No .ga3 file is generated; build the graph from `nis/ga3/GA3_RECIPE.md` and save it from the editor |  |
| JOBS `.bin` job file format | **Not documented**. Templates are given as task lists in `nis/jobs/JOBS_TEMPLATE.md` |  |
