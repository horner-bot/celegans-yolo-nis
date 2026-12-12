# celegans-yolo-nis: real-time detection of early *C. elegans* embryos in NIS-Elements

## Goal

**Real-time detection, inside Nikon NIS-Elements JOBS / GA3 on the RTX A4000 workstation, of early *C. elegans*
embryos, especially the 1-cell (zygote) and 2-cell stages, distinguished from later embryos, with viable vs
non-viable where it can be determined, plus worms. Brightfield/DIC and confocal fluorescence are both in scope.**

What that means in practice:

| Need | Detail |
|---|---|
| **Targets** | 1-cell embryo (zygote, from fertilization through the first cleavage), 2-cell embryo (AB + P1), later embryos (3-cell and beyond, kept as one "later" group for now), non-viable embryos (unfertilized, arrested, dead), and worms (larva/adult). |
| **Proposed class scheme** (*not implemented yet*) | `embryo_1cell`, `embryo_2cell`, `embryo_later`, `nonviable_embryo`, `worm`. The bundled model and `configs/dataset.yaml` still use the legacy three classes `viable_embryo`, `nonviable_embryo`, `worm`; moving to the new scheme is a labelling and config change and needs real data (see Objective 2). |
| **Modalities** | Brightfield and DIC (Nikon NIS-Elements workstation), and **confocal fluorescence** (nuclear or membrane GFP/mCherry reporter strains, for example a histone marker that shows the pronuclei, spindle and 2 nuclei at the 2-cell stage). Fluorescence is **in scope**; nothing in the pipeline excludes it. The preprocessing percentile-normalises any 8 to 16-bit single channel (or three z-planes) into the network. It has only been exercised on synthetic brightfield-like images so far. |
| **Where it runs** | A JOBS *Python Script* task (`limjob`) hands each frame to a resident detector server (ONNX Runtime now, TensorRT FP16 optional) and gets back boxes, class labels, confidences, point sets in stage µm, and optional triggers. A GA3 Python node produces binaries/tables. The same detector runs standalone on images, video, cameras and `.nd2` files for offline validation. |
| **Hard parts** | (1) The 1-cell to 2-cell distinction is a small, subtle change inside an eggshell that looks nearly the same from outside; in DIC the cleavage furrow and 2 nuclei help, in brightfield it is harder. (2) Polar bodies can be mistaken for nuclei in fluorescence. (3) Almost all public embryo data starts at the 4-cell stage or later, or comes as cropped single-embryo movies. (4) There is **no public viability detector**. |

> **Status: proof of concept.** The code runs on CPU. Of the 19 tests, 17 pass without the training stack (verified 2026-12-12) and 2 more need `torch`/`ultralytics` (they passed earlier with it installed). The bundled model is trained only on
> **synthetic** data, so it demonstrates the pipeline and nothing else. Nothing here has been run on an RTX A4000,
> in TensorRT, or inside NIS-Elements yet. Details: [`models/README.md`](models/README.md).

## Two objectives

**Objective 1: evaluate pretrained models first.** Can anything already detect, segment or stage 1-cell and
2-cell embryos out of the box, or with light fine-tuning? Run each candidate below on a small set of Doug's own
images (about 50 1-cell, 50 2-cell, 50 later embryos, 50 non-viable, in each modality he cares about) before
building anything.

**Objective 2: in parallel, investigate image databases to train on**, in case no pretrained model fits.
We want early-embryo images (1-cell and 2-cell) in DIC/brightfield and in fluorescence, ideally with stage or
viability labels.

The full findings, with more detail on every item, are in
[`docs/OPEN_MODELS_SURVEY.md`](docs/OPEN_MODELS_SURVEY.md) (written 2026-12-11, re-ranked 2026-12-12).
Honest summary: **no public model detects 1-cell vs 2-cell embryos from a whole field of view.** One public model
classifies the *phase of the first division* in centred 1-cell DIC movies. Everything else public that covers early
embryos is data, not weights.

### Objective 1 ranking: pretrained models and tools

Links were checked 2026-12-12 (HTTP 200 unless noted). "Verified" means read from the primary page/API.

| # | Resource (link) | What it offers for 1-/2-cell embryos | Modality | Weights / data | License | Why this rank | Evaluation step |
|---|---|---|---|---|---|---|---|
| 1 | **EvoCellNet / nematode-Classification** ([repo](https://github.com/CyCelsLab/nematode-Classification), [paper](https://doi.org/10.1038/s41540-025-00566-2)) | The only pretrained model that knows the 1-cell stage. Classifies single DIC frames of the first division into 4 phases (pronuclear migration, centration/rotation, spindle displacement, cytokinesis). >=91% accuracy in the paper on test data from 23 nematode species. It is a classifier on centred embryos, not a detector, and has no 2-cell or "not an embryo" class. | DIC, 100x NA 1.4 oil, 0.5 s frames, mid-plane | Weights in the repo (`modelWeights/nematodeNet.pt`, 3.2 MB each, several variants). Training videos from a Lyon server (see Objective 2, #2). | Repo MIT; paper CC BY-NC-ND 4.0 | Directly relevant to the 1-cell stage, tiny, open and runnable now. | Crop 50 1-cell DIC embryos from Doug's frames, run the Colab notebook, check phase labels against eyeballing. Then run on 2-cell and empty crops to see how it fails. Expect a domain gap (100x vs 10-20x, different DIC optics). |
| 2 | **Cellpose-SAM (`cpsam`) and Cellpose generalist models** ([repo](https://github.com/MouseLand/cellpose), [Cellpose-SAM preprint](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1): bioRxiv returns 403 to curl, so read from the repo README) | Zero-shot cell/nucleus instance masks. Use on fluorescence nuclei or membrane to count nuclei/cells per embryo (1 vs 2), and on brightfield/DIC to mask embryos as objects. Not trained on early embryos. | Fluorescence and brightfield | Weights download on first use; fine-tuning notebooks in the repo | BSD-3-Clause | Best general tool for the fluorescence half of the goal and for pseudo-labels. | Run `cpsam` on 20 fluorescence 1- and 2-cell stacks (max projection) and on 20 DIC embryos. Count masks per embryo and compare to a manual 1/2-cell call. Watch for polar bodies counted as nuclei. |
| 3 | **SAM2 and micro-sam** ([SAM2](https://github.com/facebookresearch/sam2), [micro-sam](https://github.com/computational-cell-analytics/micro-sam)) | Promptable embryo masks (a click or box gives an eggshell/embryo mask). The practical way to turn a box or point into a mask and speed up annotation. No C. elegans-specific weights found. | Both | Generalist weights, downloadable | SAM2 Apache-2.0; micro-sam MIT | Not a detector, but removes most of the labelling cost for Objective 2 and is already wired into the repo (`scripts/sam2_propose.py`). | Prompt with a box on 30 embryos per modality, score mask quality by eye, record the share needing manual fixes. |
| 4 | **StarDist** ([repo](https://github.com/stardist/stardist)) | Fast fluorescence nucleus detector (2D versatile model); an alternative nucleus counter to Cellpose for 1 vs 2 nuclei. | Fluorescence nuclei | Pretrained 2D fluorescence model | BSD-3-Clause | Same job as #2 but nuclei only; ranked lower because #2 covers both modalities. | Same 20 fluorescence stacks as #2; compare nucleus counts. |
| 5 | **DevoLearn** ([repo](https://github.com/DevoLearn/devolearn)) | Pretrained *C. elegans* embryo membrane and nucleus segmentors and a "cells in embryo" regressor. Built from the 3DMMS and Cell Tracking Challenge data, which start at later stages, so 1-/2-cell performance is unknown. | Fluorescence (membrane/nucleus) | Pretrained; weight source not verified | MIT (repo) | Embryo-specific but trained on stages that probably exclude 1-2 cells. | Run its nucleus segmentor on fluorescence 2-cell images; see if it finds 2 nuclei. |
| 6 | **CShaper / CMap / EmbSAM** ([CShaper](https://github.com/cao13jf/CShaper), [CMap](https://github.com/cao13jf/CMap), [EmbSAM](https://www.nature.com/articles/s42003-025-09220-3)) | Membrane+nucleus 3D cell segmentation of embryos. **CShaper and CShaperApp cover the 4-cell to 350-cell stages; EmbSAM covers "<=4-cell" to >=24-cell.** So they do not target 1- or 2-cell embryos. Useful for "later embryo" negatives and for membrane-model initialisation. | Confocal fluorescence, ubiquitous membrane (mCherry) + nuclei (GFP) | CShaper pretrained model on Google Drive (linked from its README, not opened); CMap checkpoint via OneDrive/Colab; EmbSAM via figshare | CShaper GPL-3.0; CMap CC BY-NC-ND 4.0 (README); EmbSAM not checked | Closest to Doug's confocal setup, but wrong stage range. | Run CShaper on 1 of his 4-cell+ confocal stacks only to confirm the pipeline; do not expect results at 1-2 cells. |
| 7 | **embryomotility** ([org](https://github.com/embryomotility), [embryo-detection](https://github.com/embryomotility/embryo-detection)) | A complete brightfield multi-well embryo pipeline: Mask R-CNN embryo detection/masks, ResNet staging of the 1.5-fold transition, a TCP acquisition trigger. Not early-stage specific. | Brightfield | **No weights, no data published** | MIT (code) | Best architectural match, but nothing to run. | Email the authors for weights and labels (no message sent). |
| 8 | **EmbryoMAE-Det** ([paper](https://www.nature.com/articles/s41598-026-70459-9)) | Detects in-utero embryos and splits them into early vs late, where "early" means *before the 2-fold stage*. That is far coarser than 1/2-cell. | Brightfield 10x, z-stack, in worms | Code on request for academic use; data on request | Paper CC BY 4.0 | Does not separate 1-cell from 2-cell. | Only worth requesting if in-utero imaging becomes a use case. |
| 9 | **Deep-Pose-Tracker worms+eggs, WormSwin, WormYOLO, Deep-Worm-Tracker** (see survey) | Worm class only (DPT also has an unlabelled-by-viability "egg" class at 2x). | Plates, 2x-5x | Weights downloadable | MIT / CC BY 4.0 (varies) | Useful for `worm`, irrelevant for 1-2 cell embryos. | Optional baseline for `worm`. |

**Not found:** a bioimage.io model for early *C. elegans* embryos (the collection file I could read, 9 KB, has no
elegans/embryo/nematode entry, which is a weak check); a Hugging Face model for early embryos (API searches for
`elegans`, `nematode`, `embryo` return nothing relevant); any Roboflow Universe embryo set.

### Objective 2 ranking: image databases for training

| # | Resource (link) | What it offers for 1-/2-cell embryos | Modality | Weights / data | License | Why this rank | Evaluation step |
|---|---|---|---|---|---|---|---|
| 1 | **Arcadia Science embryo time-courses** ([data](https://zenodo.org/records/10211684), [code](https://github.com/Arcadia-Science/2023-nematode-embryo-classifier), [write-up](https://thestacks.org/publications/resource-nematode-classifier)). Zenodo returns 403 to curl; the API returns JSON. | Cropped single-embryo brightfield time-lapses with per-frame labels: proliferation, bean, comma, fold, hatch, **death, unfertilized**. **The only public dead/unfertilized embryo labels.** "Proliferation" lumps 1-cell through roughly pre-bean, so 1-/2-cell frames must be separated by hand (first frames likely include them: unverified). | Brightfield 20x 0.75 NA, Nikon Ti2-E, NIS-Elements JOBS used for acquisition | 19.7 GB OME-Zarr crops; labels as CSVs in the repo (about 124 training and 85 test embryos). No weights. | Data CC BY 4.0; code MIT | Same optics family as Doug's workstation, accessible now, and the only source of viability labels. | Download ONE well (not the full 19.7 GB), open the first 10 frames of 20 embryos, count how many are 1-cell/2-cell. |
| 2 | **First-division DIC movies of 21+ Caenorhabditis species** ([Valfort et al. 2018, PLoS Biol](https://doi.org/10.1371/journal.pbio.2005099); [video server](https://www.ens-lyon.fr/LBMC/NematodeCell/videos/); also [archived copy](http://web.archive.org/web/20231212201836/https://www.ens-lyon.fr/LBMC/NematodeCell/videos/)) | DIC time-lapses of the **1-cell embryo**, recording from pronuclear meeting through cytokinesis. EvoCellNet used 213 recordings from this set (169 for train+validation, 44 for test) with per-frame phase labels. | DIC, 100x NA 1.4, 0.5 s | Videos on the Lyon server (HTTPS 200); the labels are described in the npj paper, location not verified | Paper CC BY 4.0; **video license not stated** (ask the authors) | The cleanest public 1-cell DIC set, with frame-level phase labels. Only 1-cell stage; no viability; 100x. | List the server, check the file count/format, confirm label availability from the authors. |
| 3 | **PhenoBank early embryonic cell division (Sonnichsen 2005)** ([portal](https://phenobank.mpi-cbg.de/embdProjectDescription), [Nature paper](https://doi.org/10.1038/nature03353)) | Over 40,000 DIC recordings from more than 19,000 experiments of the **first two cell divisions** (about 20 min after fertilization to the 4-cell stage), each annotated for 45 defect categories, with a progeny test for lethality. Exactly 1- to 4-cell, with phenotypes and a viability link. | DIC | Viewable per gene on the portal (the portal needs JavaScript; I could not read its content). A secondary summary says raw recordings are not archived publicly and available on request: **unverified** | Not stated | Best match to the goal biologically, but bulk access is unclear. | Ask MPI-CBG whether the DIC recordings can be shared, and in what format. Meanwhile browse a few genes in the portal. |
| 4 | **Green et al. 2024, "Automated profiling of gene function during embryonic development"** ([Zenodo 7761843](https://zenodo.org/records/7761843), [paper](https://doi.org/10.1016/j.cell.2024.04.012)) | 4D embryogenesis for 500 gene knockdowns, germ-layer nuclear and morphogenesis membrane/junction reporter strains. Composite max-projection time-lapse movies. First imaged stage not verified. | Spinning-disc/confocal fluorescence | 10 files, 19.4 GB total | CC BY 4.0 | Large, fluorescence, with viability-relevant phenotypes. Whether 1-2 cell frames exist is unknown. | Download one small movie, check the first frames. |
| 5 | **Green et al. 2019, high-content embryonic imaging** ([Zenodo 4970164](https://zenodo.org/records/4970164), [Zenodo 3235681](https://zenodo.org/records/3235681)) | Example mp4 movies and the embryo-cropping tool/GUI, fluorescent germ-layer and morphogenesis strains. | Fluorescence | 0.09 GB movies; 0.8 GB tool | CC0 / CC BY 4.0 | Small but easy sample of fluorescent embryo movies. | Open 3 movies, check start stages. |
| 6 | **CShaper dataset** ([figshare 12839315](https://doi.org/10.6084/m9.figshare.12839315)) | Raw membrane confocal stacks of embryos plus segmentation and morphological atlas, **4-cell to 350-cell**. | Confocal fluorescence (membrane + nucleus) | Figshare (the DOI returned 202 to curl; content not opened) | Paper CC BY 4.0; figshare record license not read | Good for later stages and membrane masks, wrong for 1-2 cell. | None until 1-2 cell data is in hand. |
| 7 | **EmbSAM dataset** ([figshare 29064530](https://doi.org/10.6084/m9.figshare.29064530), [online viewer](https://bcc.ee.cityu.edu.hk/cmos/embsam)) | 10-second 3D membrane time-lapses, nine wild-type embryos, "<=4-cell" up to >=24-cell. May include the earliest cleavages (unverified). | Confocal fluorescence | Raw, annotated, processed images plus 3D shapes | Not read | Closest published data to the 2- to 4-cell range at high temporal resolution. | Open the viewer and check whether any 2-cell frames exist. |
| 8 | **3DMMS dataset** ([figshare 7781777](https://figshare.com/articles/dataset/Dataset_for_MMS/7781777); curl 403, license from search snippet) | Raw membrane and nucleus stacks plus segmentation, 170 MB. Start stage not verified. | Confocal fluorescence | 170 MB | MIT (per the search snippet) | Small and permissively licensed. | Open one stack and check the stage. |
| 9 | **Cell Tracking Challenge Fluo-N3DH-CE** ([page](https://celltrackingchallenge.net/3d-datasets/); [Hirsch et al. data, Zenodo 4630933](https://zenodo.org/records/4630933)) | Waterston-lab nuclear *C. elegans* embryo time-lapse (Zeiss LSM 510, 63x). Hirsch et al. notes polar bodies that are easily mistaken for nuclei. Start stage not verified. | Confocal nuclei | 3.1 GB training; Zenodo copy 2.1 to 4.8 GB per file | **Restrictive**: CTC needs explicit permission for non-CTC use; Zenodo copy is CC BY-NC-ND 4.0 | Useful as an academic benchmark, but the license blocks product use. | Do not use for training without permission. |
| 10 | **StarryNite / AceTree / WormGUIDES lineage data** | Nucleus lineage data from the Waterston/Bao lineage tools. I did not locate a downloadable early-stage image set. | Fluorescence nuclei | not located | not checked | Included for completeness. | Ask the lineage groups if 1-2 cell images exist. |

Not located: WormBase or WormAtlas image galleries as a bulk dataset (WormBase returned 403 to curl, content not
checked); an IDR study of early *C. elegans* embryos (the IDR search-engine API for `organism=Caenorhabditis
elegans` returned zero results, and its project names do not reveal topics, so this is **not exhaustively
checked**); the Hyman-lab temperature-dependence movies (Begasse et al. 2015, [paper](https://doi.org/10.1016/j.celrep.2015.01.016)) are used in the npj paper but their download location is unverified.

### Recommended order of work (no code or training in this commit)
1. **Objective 1 smoke tests** (a day): run #1 EvoCellNet on Doug's DIC 1-cell crops; run #2 Cellpose-SAM on his
   fluorescence 1/2-cell stacks. This answers whether anything works out of the box.
2. **Objective 2 in parallel**: pull one well from Arcadia and check for early frames; ask the Lyon and MPI-CBG
   groups about data and licenses.
3. **Collect 200 to 500 of Doug's own frames** per modality, covering 1-cell, 2-cell, later, non-viable and worm,
   pre-labelled with SAM2/Cellpose, corrected in LabelMe, then fine-tune YOLO11. Public data will not match his
   optics, so his own data will decide accuracy.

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
These docs still describe the legacy three-class scheme; update them when the early-embryo classes are adopted.
* **Class definitions (legacy, shipped):**
  * Viable embryo: normal developing morphology.
  * Non-viable embryo: unfertilised, arrested, or collapsed. Confirm with a 24 h re-image, where unhatched means non-viable.
  * Worm: any larva or adult.
* **Class definitions (target, see Goal):** `embryo_1cell` (zygote, before the first cleavage furrow completes),
  `embryo_2cell` (AB and P1 separate), `embryo_later` (3-cell and beyond), `nonviable_embryo`, `worm`. A 1-cell vs
  2-cell label needs a DIC or fluorescence view, or a time-lapse frame sequence to confirm.
* **Modalities:** train brightfield/DIC and confocal fluorescence either as separate models or as one model with
  modality balanced in the batch. For z-stacks use a max projection, the best plane, or 3 planes as channels
  (`preprocess.to_hwc3`). Do not mix 100x and 10x images without rescaling to a common pixel size.
* **Annotation:** quick boxes or points in [LabelMe](https://github.com/wkentaro/labelme), refined with
  [SAM2](https://github.com/facebookresearch/sam2) (`scripts/sam2_propose.py`), Cellpose-SAM, or micro-sam,
  reviewed by a person, then converted with `celegans-labelme2yolo`. After about 200 images, switch to
  model-assisted pre-labels.
* **Volumes:**
  * Pilot: 150-300 fields.
  * PoC: 600-1,000 fields, with at least 500 instances of each embryo class and 500 worm instances.
  * One objective (10x) and one modality first, then add the second modality.
* **Augmentation:**
  * Grayscale replicated to 3 channels. No hue or saturation jitter.
  * Brightness variation, plus contrast and gamma copies.
  * Flips on both axes, +-15 deg rotations, and exact 90 deg rotations done offline.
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
docs/               OPEN_MODELS_SURVEY · PUBLISHED_WORK · TRAINING_DATA · ANNOTATION · EXPORT · BENCHMARK · API_VERIFICATION · links.tsv/link_results.tsv · research/ (source copies)
tests/              CPU unit tests (synthetic images, fake limjob objects, ONNX + server round trip)
```
Quick start on CPU: `pip install -e .[train,ort,nd2,dev] && bash scripts/smoke_cpu.sh`

## Provenance of the bundled model
`models/celegans_synthetic_yolo11n.onnx` (10.7 MB) is **YOLO11n trained for 5 epochs on synthetic frames drawn by
`src/celegans_det/synth.py`**, with no real images. It is reproducible from the repo
(see [`models/README.md`](models/README.md)). It is meant to prove the pipeline, not to detect real embryos.

## Link verification
Every link in the first table was checked on **2026-12-11** with `scripts/check_links.py` (`curl -sIL`, then a GET with a keyword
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

### Added 2026-12-12 (early-embryo resources)
`scripts/check_links.py` was rerun on every URL in this README (`docs/links.tsv` → `docs/link_results.tsv`).
URLs not already in the table above are listed here. Zenodo records answer 403 to curl HEAD but return JSON to
a GET, which is how licences and file sizes were read. PhenoBank and IDR need JavaScript; their content was not
read, and the claims about them are marked unverified in the tables above.

| URL | Status | Checked |
|---|---|---|
| https://github.com/CyCelsLab/nematode-Classification | 200 HEAD / 200 GET | 2026-12-12 |
| https://doi.org/10.1038/s41540-025-00566-2 | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://github.com/MouseLand/cellpose | 200 HEAD / 200 GET | 2026-12-12 |
| https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1 | 403 to curl; content read through search/WebFetch, not by curl | 2026-12-12 |
| https://github.com/computational-cell-analytics/micro-sam | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/stardist/stardist | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/DevoLearn/devolearn | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/cao13jf/CShaper | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/cao13jf/CMap | 200 HEAD / 200 GET | 2026-12-12 |
| https://www.nature.com/articles/s42003-025-09220-3 | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://github.com/embryomotility | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/embryomotility/embryo-detection | 200 HEAD / 200 GET | 2026-12-12 |
| https://zenodo.org/records/10211684 | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/Arcadia-Science/2023-nematode-embryo-classifier | 200 HEAD / 200 GET | 2026-12-12 |
| https://thestacks.org/publications/resource-nematode-classifier | 200 HEAD / 200 GET | 2026-12-12 |
| https://doi.org/10.1371/journal.pbio.2005099 | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://www.ens-lyon.fr/LBMC/NematodeCell/videos/ | 200 HEAD / 200 GET | 2026-12-12 |
| http://web.archive.org/web/20231212201836/https://www.ens-lyon.fr/LBMC/NematodeCell/videos/ | HTTP form timed out; HTTPS form returns 200 (rechecked) | 2026-12-12 |
| https://phenobank.mpi-cbg.de/embdProjectDescription | 200 HEAD / 200 GET | 2026-12-12 |
| https://doi.org/10.1038/nature03353 | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://zenodo.org/records/7761843 | 200 HEAD / 200 GET | 2026-12-12 |
| https://doi.org/10.1016/j.cell.2024.04.012 | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://zenodo.org/records/4970164 | 200 HEAD / 200 GET | 2026-12-12 |
| https://zenodo.org/records/3235681 | 200 HEAD / 200 GET | 2026-12-12 |
| https://doi.org/10.6084/m9.figshare.12839315 | DOI resolves (202 to curl, bot gate); figshare page contents not opened | 2026-12-12 |
| https://doi.org/10.6084/m9.figshare.29064530 | DOI resolves (202 to curl, bot gate); figshare page contents not opened | 2026-12-12 |
| https://bcc.ee.cityu.edu.hk/cmos/embsam | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://figshare.com/articles/dataset/Dataset_for_MMS/7781777 | 403 to curl; MIT/size taken from a search-result snippet, not opened | 2026-12-12 |
| https://celltrackingchallenge.net/3d-datasets/ | 200 HEAD / 200 GET | 2026-12-12 |
| https://zenodo.org/records/4630933 | 200 HEAD / 200 GET | 2026-12-12 |
| https://doi.org/10.1016/j.celrep.2015.01.016 | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://github.com/horner-bot/celegans-yolo-nis.git | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://api.biorxiv.org/details/biorxiv/10.1101/2025.08.22.671778 | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v7.10/61-Python_in_JOBs/README.md | 200 HEAD / 200 GET | 2026-12-12 |
| https://raw.githubusercontent.com/Laboratory-Imaging/JOBS-examples/main/NIS_v7.01/61-Python_in_JOBs/README.md | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/Laboratory-Imaging/JOBS-examples/blob/main/NIS_v6.10/61-JOBs-Python-3-HW_control/README.md | 429 rate limit on first pass; rechecked 200 | 2026-12-12 |
| https://github.com/Laboratory-Imaging/GA3-examples/blob/main/NIS_v6.20/52-Python_cellpose/README.md | 429 rate limit on first pass; rechecked 200 | 2026-12-12 |
| https://github.com/Laboratory-Imaging/GA3-examples/blob/main/NIS_v6.20/53-Python_stardist/README.md | 200 HEAD / 200 GET | 2026-12-12 |
| https://github.com/Laboratory-Imaging/GA3-examples/blob/main/NIS_v7.01/50-Troubleshooting_pyenvs/README.md | 429 rate limit on first pass; rechecked 200 | 2026-12-12 |
| https://github.com/Laboratory-Imaging/GA3-examples/blob/main/NIS_v6.20/00-Fixing_Python_Issues/limnode.py | 200 HEAD / 200 GET | 2026-12-12 |
| https://www.nisoftware.net/NikonSaleApplication/Help/Docs-AR/eng_ar/ga3.workflow.pythonintegration.html | 200 HEAD / 200 GET | 2026-12-12 |
| https://docs.ultralytics.com/modes/export/ | 200 HEAD / 200 GET (redirects) | 2026-12-12 |
| https://github.com/Laboratory-Imaging/scheduler-api | 200 HEAD / 200 GET | 2026-12-12 |

The bioRxiv DOI `https://doi.org/10.1101/2025.08.22.671778` redirects (302) to `http://biorxiv.org/lookup/doi/...`
and then hits the same bot check. It is not used; the direct bioRxiv URL above is used instead.
