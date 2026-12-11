# JOBS workflow templates

The JOBS `.bin` job format is not publicly documented, so these templates are task-by-task recipes to build in
the JOBS editor. Task names in **bold** are the ones the Python code refers to (`Job.<Name>`).

## Prerequisite: detector server (out of process)
Nikon warns against installing torch into the NIS-Elements Python and recommends an out-of-process REST server
for heavy packages. On the A4000 workstation, in a conda env with the CUDA build of torch, TensorRT and this repo:
```
celegans-serve --weights C:\celegans-models\best_640_fp16.engine --imgsz 640 --conf 0.3 --port 8765
```
The JOBS side only needs numpy + stdlib (`celegans_det.client`) - nothing is pip-installed into NIS.

## Template A - live acquisition with detection, recentre and stop-on-count
```
PROGRAM
 1  System > Python Script  **PyInit**      code: nis/jobs/jobs_init_task.py   (runs once)
 2  Acquisition > Capture Definition          brightfield or DIC optical configuration
 3  Time Lapse / Repeat loop  (or Loop over Points / Wells)
 4    Acquisition > Capture                   -> image #0 for the next task
 5    System > Python Script  **PyDetect**    code: nis/jobs/jobs_detect_task.py
        Input Images: #0 = image from task 4 (same loop level - Nikon requirement)
        Task parameters: n_viable_embryo, n_nonviable_embryo, n_worm, total_viable_embryo,
                         total_nonviable_embryo, total_worm, StopFlag (Integer 0), last_result_json (String "")
        Execute in the main thread: OFF (enables ctx.shouldAbort and keeps the UI responsive)
 6    Conditions > Condition (If)   PyDetect.StopFlag == 1     # VERIFY expression syntax
 7       System > Finish            (keeps images captured so far; System > Abort discards them)
 8  System > Execute Python After Run         code: nis/jobs/jobs_after_run.py
```
Hardware hooks (`TaskConfig` in PyInit):
* `center_class="worm"` - after each frame, `XY_Move` to the highest-confidence worm (DeviceManager API, experimental).
* `stop_count=200, stop_class="viable_embryo"` - sets `StopFlag`, which the Condition task turns into Finish.
* `pointset_task="NewPointSet"` - every detection is appended (stage um) to a point set for a later high-mag revisit job.

## Template B - full-plane slide scan, per-tile detection, global de-dup
```
PROGRAM
 1  Python Script **PyInit**                (as above; also creates ScanAccumulator, see slide_scan_tasks.py)
 2  Stage XY Points > New/Generated point set  **TileGrid**
 3  Python Script **PyMakeGrid**: slide_scan_tasks.make_grid(Job, "TileGrid", rect_um, fov_w_um, fov_h_um, 0.15)
        fov = camera px x um/px from the objective calibration; overlap 10-20 %
 4  Loop over Points [TileGrid]
 5    Autofocus (or Focus Surface, see JOBS-examples 10-Create_focus_surface_slide)
 6    Capture
 7    Python Script **PyTile**: limjob.celegans_scan.on_tile(imgs[0], f"tile{Job.<Loop>.Current}")  # loop index name VERIFY
 8  Execute Python After Run: summary = limjob.celegans_scan.finish(r"C:\celegans-runs\scan_unique.csv")
```
* Every tile detection is mapped with `Image.transformPxToStage` (documented) and de-duplicated in stage space with
  class-aware NMS (IoU 0.4) followed by intersection-over-smaller (0.7), so an embryo seen in two overlapping
  tiles - or a worm cut by a tile edge - is counted once.
* Variant B2: use the built-in **Scan Large Image** task (overlap + stitching, JOBS-examples 37-Scan_large_image)
  and run detection on the stitched image afterwards with SAHI slicing:
  `celegans-detect --weights best.onnx --source stitched.nd2 --tile 1024 --out runs/scan` or the GA3 recipe.
  B is better for real-time decisions; B2 gives a single stitched image with layers for review.
