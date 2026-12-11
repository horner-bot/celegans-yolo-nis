# celegans-yolo-nis: real-time C. elegans embryo and worm detection for NIS-Elements

Proof of concept for the BioNanomics imaging lab (Fort Wayne, IN). Status: **PoC**. The code runs on CPU and the
tests pass. It has only been trained on synthetic data. Nothing here has been run on an RTX A4000, in TensorRT,
or inside NIS-Elements yet.

## QUICKSTART (clone to your first annotated frame)

**Linux / macOS**
```bash
git clone https://github.com/horner-bot/celegans-yolo-nis.git
cd celegans-yolo-nis
bash scripts/quickstart.sh
```
**Windows (PowerShell)**
```powershell
git clone https://github.com/horner-bot/celegans-yolo-nis.git
cd celegans-yolo-nis
powershell -ExecutionPolicy Bypass -File scripts\quickstart.ps1
```
`quickstart.sh` / `quickstart.ps1` creates `.venv`, installs the package plus ONNX Runtime, OpenCV and `nd2`
(no torch needed for inference), then runs `celegans-quickstart`. That one command:
1. renders a synthetic 1024x1024 brightfield-like frame to `quickstart_out/synthetic_input.png`,
2. runs the bundled `models/celegans_synthetic_yolo11n.onnx` (ONNX Runtime; CUDA if available, else CPU),
3. writes `quickstart_out/synthetic_input_det.png` (annotated), `detections.csv` and `detections.json`.

**Manual setup** (conda or venv, any OS):
```bash
# venv:   python -m venv .venv   then  .venv\Scripts\activate  (Windows)  or  source .venv/bin/activate  (Linux/macOS)
# conda:  conda create -n celegans python=3.12 -y && conda activate celegans
python -m pip install -e .
python -m pip install onnxruntime          # CPU. GPU: pip install onnxruntime-gpu  (CUDA EP if usable, else CPU)
python -m pip install opencv-python-headless nd2
celegans-quickstart                        # same as the script above
```
For **training / TensorRT export** install the heavier stack: `pip install -r requirements.txt`, with the CUDA build
of torch from https://download.pytorch.org/whl/cu124 on the GPU workstation (or the CPU build on a laptop).

**Your own data** (after the quickstart):
```bash
celegans-quickstart --source path/to/image.tif          # or a folder of images, a video, or slide.nd2
celegans-detect --weights models/celegans_synthetic_yolo11n.onnx --source slide.nd2 --out runs/mine --tile 1024
celegans-detect --weights models/trained.onnx --source cam:0 --video --out runs/live
```

> **The bundled model is trained only on synthetic data** (5 epochs of YOLO11n on drawn frames). It shows that the
> pipeline runs end to end. **Its detections on real slides are meaningless until it is trained on annotated real
> data.** Training steps: annotate with LabelMe + SAM2 ([docs/ANNOTATION.md](docs/ANNOTATION.md)), convert with
> `celegans-labelme2yolo`, prepare tiles with `python -m celegans_det.prepare`, train with
> `celegans-train --data data/celegans_prep/dataset.yaml --model yolo11s.pt --device 0`, then
> `celegans-export --weights best.pt --format onnx --imgsz 640` (see [docs/EXPORT.md](docs/EXPORT.md) and
> [Training data plan](#training-data-plan)).

### GPU path and fallback
* **Supported default: ONNX Runtime.** It uses the CUDA execution provider if it is available and loads, and the
  CPU provider otherwise. Verified here on CPU only.
* The code falls back gracefully. If the CUDA provider is listed but fails to load (missing CUDA/cuDNN), it retries
  with the next provider. The TensorRT execution provider is used only if you set `CELEGANS_ORT_PROVIDER=tensorrt`.
  If you pass a `.engine` file and `tensorrt` is not installed, or you asked for `--device cpu`, the detector uses
  a sibling `.onnx` (then `.pt`) if one exists, and otherwise raises a clear error.
* **TensorRT on the RTX A4000 is not validated** (no GPU on the build machine). Treat TensorRT FP16/INT8 export
  ([docs/EXPORT.md](docs/EXPORT.md)) as an optional optimisation to try after the ONNX path works.
  ONNX Runtime's CUDA provider needs a CUDA 12.x / cuDNN 9 runtime matching the installed `onnxruntime-gpu` version.

### License
No LICENSE file is included: **the license for this repository is TBD by MIEweb.** Note that Ultralytics YOLO11
code and weights, and models derived from them (including `models/celegans_synthetic_yolo11n.onnx`), are
**AGPL-3.0** unless covered by an Ultralytics Enterprise license. Check this before distributing or deploying.

## Executive summary
* **What it does.** A YOLO11 (Ultralytics) detector with three classes: `viable_embryo`, `nonviable_embryo`, `worm`.
  It works on brightfield and DIC frames.
* **Where it runs.** Inside a NIS-Elements JOBS workflow. A *Python Script* task (`limjob`) gets each captured
  frame as numpy and sends it to a detector server that keeps the model loaded (TensorRT FP16 on the RTX A4000).
  Counts go back as JOBS task parameters, point sets in stage µm, and a CSV table. Binary layers and a table come
  from a GA3 Python node. Hardware hooks can recentre the stage (`XY_Move`) and stop the run once a count threshold
  is reached.
* **Standalone mode.** The same detector runs from a CLI on images, video, OpenCV or GenICam cameras, and `.nd2`
  files. It writes annotated output plus CSV/JSON for offline validation.
* **Slide scans.** Full-plane scanning uses tiles. Each tile is detected separately, boxes are mapped to global
  stage coordinates, and duplicates in overlap regions are removed.

## Evidence from published work

### 1. Peng et al., "From manual counting to YOLO" (Coevolving Lab, bioRxiv 2025; later PLOS ONE)
* **Problem it solved.** Automated counting of viable *offspring* (hatched progeny) on 35 mm NGM plates for
  fecundity assays. The images came from a low-cost monochrome GigE camera at 2592x1944.
* **Verified numbers from the bioRxiv v1 abstract and PDF:**
  * 9,972 brood images, but only **331 were annotated**: 231 train, 50 test/tuning, 50 final evaluation.
  * Eight L/X models were compared (YOLOv8 to v11), 50 epochs at 1344x1344, batch 1, on an RTX 2080 (8 GB).
  * Best model: **YOLOv11-L**, fine-tuned, with **92% recall and 94.6% precision**.
  * Mean count error was 0.95 for the model vs 2.65 for manual counting.
* **Mismatch to flag.** The peer-reviewed PLOS ONE version (DOI 10.1371/journal.pone.0354821) reports
  **92.6% recall, 94.9% precision, and 2.16** manual error. These differ from the preprint figures above.
* **Scope.** "Viable offspring" here means hatched larvae on plates. The paper does not classify embryos as
  viable or non-viable.
* **What we borrow:**
  * Ultralytics YOLO11 as the model family.
  * Evidence that a few hundred carefully boxed images can be enough to fine-tune a counting model.
  * One annotator plus a stratified split.
  * Preprocessing that crops to the region of interest.
* Code: the Coevolving-Lab/nematode-fecundity-computer-vision-counting repo (linked below).

### 2. Medewar et al., EmbryoMAE-Det (Scientific Reports, published 11 Sep 2026)
The paper exists. It is titled "Machine learning-accelerated analysis of in utero embryo phenotyping in
*C. elegans* for reproductive toxicity assessment".
* **Problem it solved.** Detecting **in utero** embryos inside worms that are immobilised in vivoChip-24x
  microfluidic chips, and classifying them as **early-stage vs late-stage**. It does not judge viability.
  Imaging was brightfield z-stacks: 10x/0.4 NA, 18 slices at 6 µm steps.
* **Verified numbers:**
  * "~48,000 manually segmented embryos from 1,547 worms"; the methods give 47,852 embryos in 1,547 worm channels.
  * 8:1:1 split.
  * A self-supervised MAE pretrained on 20,000 unlabelled channels.
  * **mAP@0.5 = 88.7%** (88.74%), with AP 92.8% for early-stage and 84.7% for late-stage embryos.
  * **~20 min per chip**, a 1,000x reduction in analysis time.
  * Trained on 2x A6000 (48 GB).
* **On "2.5D masked autoencoder plus detection".** This is accurate. It is a 2.5D MAE (F-ViT encoder) with
  centerness, box, and class heads. The 2.5D input is 2N+1 = 5 z-slices stacked as channels.
* **What we borrow:**
  * The optional **2.5D input**: three focal planes packed into YOLO's three channels (`preprocess.to_hwc3`).
  * Flip and contrast augmentation.
  * Splitting by experiment.
  * Their note that unlabelled data is plentiful, so self-supervised pretraining is a future option.
  * They used a YOLO model to find channels in 2x overview images, which is a good precedent for our tile-finding step.

## NIS-Elements integration

All APIs below come from the Nikon/LIM sources in the link table. Anything that is not documented is marked
**VERIFY** in [`docs/API_VERIFICATION.md`](docs/API_VERIFICATION.md) and kept inside
[`nis/jobs/limjob_adapter.py`](nis/jobs/limjob_adapter.py).

1. **Run the model outside NIS.**
   * Why: Nikon warns that installing large packages such as torch into the NIS Python can break NIS. It
     recommends running them in a separate process and talking to them over REST
     ([Python in JOBS README, "Available built-in python modules"](https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/README.md)).
   * How: `celegans-serve --weights best_640.engine`, run in its own conda env (`nis/ga3/environment.yaml`).
   * Effect: the model or session loads once and stays resident.
2. **Load the code once.**
   * Add a *System > Python Script* task named `PyInit` (`nis/jobs/jobs_init_task.py`).
   * It uses `import limjob`, appends the repo to `sys.path`, and stores the client on the `limjob` module.
   * This follows Nikon's pattern for sharing state between tasks
     ([sharing-state example](https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/sharing-state-example.md),
     [dedicated-module example](https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/dedicated-module-example.md)).
3. **Get frames as numpy.**
   * Add a per-frame task `PyDetect` (`jobs_detect_task.py`) with `def run(imgs, Job, macro, ctx)`.
   * Set Input Images #0 to the Capture output, at the same loop level.
   * `imgs[0].array()` returns a read-only (Z, Y, X, Component) array
     ([System > Python Script](https://www.nisoftware.net/NikonSaleApplication/Help/Docs-AR/eng_ar/task.system_section.html)).
4. **Send detections back.** For each frame:
   * Counts go into task parameters `Job.PyDetect.n_*` and `total_*`.
   * Detection centres are converted with `imgs[0].transformPxToStage` and appended to a point set with
     `PointSetParam.append`.
   * Rows are appended to a CSV results table, and a status line goes to the progress HTML (VERIFY).
   * **Binary and ROI layers:** there is no documented Python API for writing them from a JOBS task. They come
     from the **GA3 Python node** instead (`nis/ga3/ga3_yolo_node.py`, which uses documented
     `out[i].makeNew(...)` and `out[i].data`), run by the *General Analysis 3* task
     ([GA3 Python node reference](https://www.nisoftware.net/NikonSaleApplication/Help/Docs-AR/eng_ar/node.ndprocessingconversions_section.html),
     [GA3 in JOBS](https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/51-GA3_in_JOBs/README.md)).
   * ROI creation through a NIS macro is stubbed and disabled until the macro name is verified.
5. **Hardware triggers.**
   * **Stage move:** `XY_Move(x, y)` from Nikon's DeviceManager API, which Nikon marks as experimental
     ([README "DeviceManager API"](https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/README.md)).
   * **Stop on threshold:** set `StopFlag`, then a *Condition (If)* task runs *System > Finish*. The expression
     syntax is VERIFY.
6. **Clean up** with *Execute Python After Run* (`jobs_after_run.py`).

Full task-by-task templates for live acquisition and slide scanning are in
[`nis/jobs/JOBS_TEMPLATE.md`](nis/jobs/JOBS_TEMPLATE.md). The GA3 node graph is in
[`nis/ga3/GA3_RECIPE.md`](nis/ga3/GA3_RECIPE.md); it follows LIM's Cellpose, StarDist, and InstanSeg nodes in
[GA3-examples](https://github.com/Laboratory-Imaging/GA3-examples).

There are no `.ga3` or JOBS `.bin` files in the repo, because both formats are undocumented binaries. Build them
from these recipes in the NIS editors.

The [NIS.API](https://www.microscope.healthcare.nikon.com/products/software/nis-elements/nis-api) REST interface
(NIS 7.01 build 2222+, NIS.API licence) is a possible future way for an external scheduler, such as the Hamilton
STAR, to start jobs.

## Hardware: RTX A4000 and the TensorRT FP16 path
* **Specs.** Ampere GA104, 6,144 CUDA cores, 192 third-generation Tensor Cores, 16 GB GDDR6 with ECC, 448 GB/s,
  140 W ([NVIDIA datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a4000-datasheet.pdf)).
  NVIDIA lists it under compute capability **8.6 (sm_86)** ([CUDA GPUs](https://developer.nvidia.com/cuda/gpus)).
* **The "153 INT8 TOPS" claim is not worded that way by NVIDIA.** The datasheet lists **"Tensor performance
  153.4 TFLOPS"** with a footnote saying it is an effective figure "using the new sparsity feature". It does not
  say INT8 or TOPS. The number is a sparsity-assisted peak, not dense INT8 throughput.
* **Export path.** `.pt` → ONNX (opset 17, static) → TensorRT FP16 engine, built on the A4000 itself. INT8 is
  optional and needs a calibration set ([docs/EXPORT.md](docs/EXPORT.md),
  [Ultralytics TensorRT](https://docs.ultralytics.com/integrations/tensorrt)).
* **Latency target.** Sub-millisecond inference at 640x640 is **not supported by any public benchmark we found**,
  for any YOLO11 size. Ultralytics' own table lists TensorRT10 latency on a **T4** at 640
  ([YOLO11 docs](https://docs.ultralytics.com/models/yolo11)):
  YOLO11n 1.5 ms, s 2.5 ms, m 4.7 ms, l 6.2 ms, x 11.3 ms.
  We found no published A4000 figures.
  * **Estimate (unverified):** the A4000 has about 2.4x the T4's FP32 throughput and 1.4x its memory bandwidth,
    so A4000 FP16 inference for YOLO11n–s plausibly falls around **0.7–2.5 ms** and YOLO11l around **3–6 ms**.
  * Treat **< 1 ms** as a target to confirm with `celegans-bench`, and only for small models.
  * End-to-end JOBS latency also includes frame transfer and pre/post-processing (see the next section).

## Training data plan
Summary below; details are in [docs/TRAINING_DATA.md](docs/TRAINING_DATA.md) and [docs/ANNOTATION.md](docs/ANNOTATION.md).
* **Class definitions:**
  * Viable embryo: normal developing morphology.
  * Non-viable embryo: unfertilised, arrested, or collapsed. Confirm with a 24 h re-image, where unhatched means non-viable.
  * Worm: any larva or adult.
* **Annotation:** quick boxes or points in [LabelMe](https://github.com/wkentaro/labelme), refined with
  [SAM2](https://github.com/facebookresearch/sam2) (`scripts/sam2_propose.py`), reviewed by a person, then
  converted with `celegans-labelme2yolo`. After about 200 images, switch to model-assisted pre-labels.
* **Volumes:**
  * Pilot: 150–300 fields.
  * PoC: 600–1,000 fields, with ≥1,500 viable, ≥800 non-viable, and ≥500 worm instances.
  * One objective (10x) and one modality first. Add DIC or brightfield as ≥30% of the data, or train a second model.
* **Augmentation:**
  * Grayscale replicated to 3 channels. No hue or saturation jitter.
  * Brightness variation, plus contrast and gamma copies.
  * Flips on both axes, ±15° rotations, and exact 90° rotations done offline.
  * Mosaic on, mixup off.
  * SAHI-style training tiles ([Ultralytics SAHI guide](https://docs.ultralytics.com/guides/sahi-tiled-inference), [SAHI](https://github.com/obss/sahi)).

## Latency budget and slide-scan tiling
**Per-frame budget for live JOBS at 10x.** All values are estimates to confirm with `celegans-bench` and the
`roundtrip_ms` value written to the NIS log:

| Stage | Estimate |
|---|---|
| `array()` view + npy serialisation of a 2048² uint16 frame (8 MB) | 5–15 ms |
| localhost HTTP | 2–10 ms |
| percentile normalisation + letterbox | 5–15 ms on CPU |
| TensorRT FP16 inference at 640 | ≈1–6 ms depending on model size |
| NMS | <1 ms |

That puts the target at **under 50 ms per frame**, comfortably inside typical camera exposure plus stage-move
times. If the budget gets tight, a later optimisation is shared memory instead of HTTP.

**Full-plane slide scan (JOBS Template B):**
1. Generate a serpentine grid of stage points with 10–20% overlap (`stitch.tile_grid`), using FOV = camera px × µm/px.
2. Loop over the points: autofocus or focus surface, capture, then detect each tile. Inside each camera tile,
   SAHI slicing at 1024 with 20% overlap plus a full-frame pass catches small embryos and long worms.
3. Map every box to stage µm with `transformPxToStage`.
4. De-duplicate globally: class-aware NMS (IoU 0.4), then intersection-over-smaller (0.7), so a worm cut by a
   tile edge is counted once.
5. Write `scan_unique.csv` with global coordinates. Its point set can drive a high-magnification revisit job.
6. Alternative: use NIS *Scan Large Image* (stitched,
   [example](https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v6.10/37-Scan_large_image/README.md)),
   then run `celegans-detect --tile 1024` on the stitched `.nd2`, read with [`nd2`](https://pypi.org/project/nd2/)
   ([source](https://github.com/tlambert03/nd2)).

## Repo layout
```
src/celegans_det/   detector.py (ORT/Ultralytics backends + timings) · preprocess.py · nms.py · tiling.py (SAHI-style)
                    stitch.py (stage coords, grid, global dedupe) · layers.py (binaries/label image/table/overlay)
                    cache.py (persistent model) · server.py / client.py (out-of-process inference, stdlib client)
                    cli.py + sources.py (standalone: image/dir/video/cam/GenICam/nd2) · train.py · export.py
                    prepare.py (tiles, rot90, contrast) · labelme2yolo.py · synth.py · bench.py
nis/jobs/           limjob_adapter.py · jobs_init_task.py · jobs_detect_task.py · jobs_after_run.py
                    slide_scan_tasks.py · JOBS_TEMPLATE.md
nis/ga3/            ga3_yolo_node.py · GA3_RECIPE.md · environment.yaml
configs/            dataset.yaml · train_microscopy.yaml · slide_scan.yaml
scripts/            smoke_cpu.sh · sam2_propose.py · check_links.py
docs/               TRAINING_DATA · ANNOTATION · EXPORT · BENCHMARK · API_VERIFICATION · links.tsv/link_results.tsv · research/ (source copies)
tests/              CPU unit tests (synthetic images, fake limjob objects, ONNX + server round trip)
```
Quick start on CPU: `pip install -e .[train,ort,nd2,dev] && bash scripts/smoke_cpu.sh`

## Link verification
Every link was checked on **2026-12-11** with `scripts/check_links.py` (`curl -sIL`, then a GET with a keyword
check), plus WebFetch where curl was refused. Raw results are in `docs/link_results.tsv`. GitHub sometimes
answered the HEAD request with 429 or timed out (000); the GET returned 200 with the expected content in every
such case.

| URL | Status | Final URL | Checked |
|---|---|---|---|
| https://www.biorxiv.org/content/10.1101/2025.08.22.671778v1 | curl 403 (bot check); WebFetch 200, title and abstract match | same | 2026-12-11 |
| https://www.biorxiv.org/content/10.1101/2025.08.22.671778v1.full.pdf | 200, contains 9,972 / 92% / 94.6% | same | 2026-12-11 |
| https://doi.org/10.1371/journal.pone.0354821 | 200 after redirect (PLOS ONE version; numbers differ, see above) | https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0354821 | 2026-12-11 |
| https://github.com/Coevolving-Lab/nematode-fecundity-computer-vision-counting | 200 | same | 2026-12-11 |
| https://www.nature.com/articles/s41598-026-70459-9 | 200 (adds a cookie query string; same article) | https://www.nature.com/articles/s41598-026-70459-9?error=cookies_not_supported&code=… | 2026-12-11 |
| https://www.nature.com/articles/s41598-026-70459-9.pdf | 200 (same cookie query string), contains EmbryoMAE-Det | https://www.nature.com/articles/s41598-026-70459-9.pdf?error=cookies_not_supported&code=… | 2026-12-11 |
| https://github.com/Laboratory-Imaging/JOBS-examples | 200 | same | 2026-12-11 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/README.md | 200, contains limjob | same | 2026-12-11 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/sharing-state-example.md | 200 | same | 2026-12-11 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/61-Python_in_JOBs/dedicated-module-example.md | 200 | same | 2026-12-11 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.01/51-GA3_in_JOBs/README.md | HEAD 429, GET 200 | same | 2026-12-11 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v6.10/37-Scan_large_image/README.md | 200 | same | 2026-12-11 |
| https://github.com/Laboratory-Imaging/GA3-examples | 200 | same | 2026-12-11 |
| https://www.nisoftware.net/NikonSaleApplication/Help/Docs-AR/eng_ar/task.system_section.html | 200, contains Python Script | same | 2026-12-11 |
| https://www.nisoftware.net/NikonSaleApplication/Help/Docs-AR/eng_ar/node.ndprocessingconversions_section.html | 200, contains limnode | same | 2026-12-11 |
| https://www.microscope.healthcare.nikon.com/products/software/nis-elements/nis-api | 200 (NIS.API page) | same | 2026-12-11 |
| https://pypi.org/project/nd2/ | 200 (curl got a JS shell; WebFetch shows nd2 v0.12.1) | same | 2026-12-11 |
| https://github.com/tlambert03/nd2 | 200 | same | 2026-12-11 |
| https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a4000-datasheet.pdf | 200, contains 153.4 | same | 2026-12-11 |
| https://developer.nvidia.com/cuda-gpus | 200 after redirect (A4000 under 8.6) | https://developer.nvidia.com/cuda/gpus | 2026-12-11 |
| https://docs.ultralytics.com/models/yolo11/ | 200 after redirect (trailing slash dropped) | https://docs.ultralytics.com/models/yolo11 | 2026-12-11 |
| https://docs.ultralytics.com/integrations/tensorrt/ | 200 after redirect | https://docs.ultralytics.com/integrations/tensorrt | 2026-12-11 |
| https://docs.ultralytics.com/guides/sahi-tiled-inference/ | 200 after redirect | https://docs.ultralytics.com/guides/sahi-tiled-inference | 2026-12-11 |
| https://github.com/obss/sahi | 200 | same | 2026-12-11 |
| https://github.com/wkentaro/labelme | 200 | same | 2026-12-11 |
| https://github.com/facebookresearch/sam2 | 200 | same | 2026-12-11 |

The bioRxiv DOI `https://doi.org/10.1101/2025.08.22.671778` redirects (302) to `http://biorxiv.org/lookup/doi/...`
and then hits the same bot check. It is not used; the direct bioRxiv URL above is used instead.
