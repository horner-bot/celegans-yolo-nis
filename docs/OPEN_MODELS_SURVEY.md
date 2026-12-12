# Open models and datasets survey: C. elegans worms / eggs / embryos

*Status: research notes. First written 2026-12-11; **revised 2026-12-12** for Doug's actual target (single-cell and two-cell embryos; fluorescence and brightfield/DIC both in scope). See section 8 for the early-embryo re-ranking, which supersedes the worm-centric ranking in section 2 for that goal.*
*Question from Doug: "Is there really no comprehensive open-weight model for C. elegans and embryo detection?"*

## 1. Bottom line

**Correct: no public, comprehensive, open-weight detector exists for our 3 classes
(`worm`, `viable_embryo`, `nonviable_embryo`) on brightfield/DIC.** But the landscape is
better than "Coevolving + EmbryoMAE-on-request". Public pieces that exist:

| Need | Best public piece | Weights? | Data? |
|---|---|---|---|
| worm boxes/masks (plates) | WormSwin (masks), WormYOLO weights, Deep-Worm-Tracker YOLOv5, Generalist YOLOv5/7/8 | **Yes** | **Yes** (large) |
| worms **and eggs** boxes (YOLOv8) | Deep-Pose-Tracker "worms and eggs" | **Yes** (Google Drive) | **Yes**, 1,051 imgs (Google Drive) |
| embryo **viability** (death / unfertilized / hatch) on **Nikon Ti2-E brightfield 20x** | Arcadia embryo stage classifier | Code only (no checkpoint published) | **Yes**, 19.7 GB CC BY 4.0 + per-embryo labels |
| embryo detection / masks (brightfield) | embryomotility/embryo-detection (Mask R-CNN) | **No** (code only) | **No** (private) |
| embryo **detector with viable/non-viable boxes** | none | none | none |

**There is no public viability *detection* model or box-annotated viable/non-viable embryo set.**
The only public source of dead-vs-alive embryo ground truth is the Arcadia dataset, which has
*per-embryo, per-frame stage labels* on single-embryo crops (not boxes on full fields).
Everything else for embryo viability is either private (EmbryoMAE-Det "on request",
embryomotility training data) or fluorescence (CShaper/EmbSAM/CMap), which **is in scope** since Doug has a
confocal, but those sets start at the 4-cell stage (CShaper/CMap) or at "<=4-cell" (EmbSAM), so they do not cover
1-/2-cell embryos either. See section 8.

Domain caveat for all worm datasets below: they are mostly **adult/larval worms on whole plates
at 2x-5x stereo or low-mag camera**, not 10x-20x DIC/brightfield of embryos. They are good for
pretraining the `worm` class and plate-level robustness, not for embryo appearance.

## 2. Ranked shortlist (what to use)

1. **Arcadia nematode embryo dataset + labels** (the only viability ground truth). Use as *data*:
   derive embryo boxes from the crops/FOV segmentation, map `death`+`unfertilized` -> `nonviable_embryo`,
   `proliferation/bean/comma/fold` (and pre-hatch frames) -> `viable_embryo`, `hatch` -> ignore/worm.
   Same hardware family as Doug's (Nikon Ti2-E, Plan Apo 20x 0.75 NA, NIS-Elements JOBS). MIT code, CC BY 4.0 data.
2. **Deep-Pose-Tracker worms+eggs set and YOLOv8 weights** (only public *eggs* boxes + weights).
   Use as: fine-tuning initialization for `worm` and as a source of egg-class boxes. Low magnification
   (Leica stereo 2x), so eggs are tiny; expect domain gap. MIT code; the Drive weights/data have no
   separate license statement.
3. **WormSwin checkpoints + datasets** (largest, cleanest worm instance masks; CC BY 4.0). Use as a
   *teacher / pseudo-labeler* for the worm class and as data (masks -> boxes). Not directly deployable on
   our ONNX/TensorRT path: HTC + Swin-L via MMDetection, ~3 GB checkpoints.
4. **WormYOLO (Sci Rep 2025) weights + data on Zenodo** (CC BY 4.0, `Weightsfiles.zip` 178 MB). The only
   YOLO-family weights that are already CC BY with the datasets alongside; custom modules (RepLKNet etc.)
   in a custom Ultralytics fork, so not a drop-in for stock `ultralytics`.
5. **Deep-Worm-Tracker YOLOv5 weights (MIT, in-repo, 4-15 MB) + 3,000-image worm set** (Google Drive).
   Small, permissive, easy to fetch; YOLOv5 (not YOLO11), so use for labels/pretraining, or as a
   baseline, rather than as init for YOLO11.

(Generalist YOLO weights and BBBC010/011/012 are useful as extra domain-diversity data; see below.)

## 3. Models and code

All links below returned HTTP 200 to `curl -sIL` or WebFetch on 2026-12-11 unless noted.
Roboflow Universe pages return 403 to curl but loaded via WebFetch (200). Zenodo HTML/API URLs return 403 to a HEAD request from this box but return JSON to a GET, which is how
file lists, licenses and sizes below were read.

### 3.1 Arcadia Science nematode embryo classifier
- Code: <https://github.com/Arcadia-Science/2023-nematode-embryo-classifier> (MIT, 200). Pub page: <https://thestacks.org/publications/resource-nematode-classifier> (200).
- Task: **classification** of cropped single-embryo time-lapse into 7 classes: `proliferation, bean, comma, fold, hatch, death, unfertilized` (read from `src/embryostage/models/constants.py`). **Includes embryonic lethality and unfertilized.**
- Modality: **brightfield widefield, Nikon Ti2-E, Plan Apo 20x 0.75 NA, ORCA-Fusion BT**, 384-well glass-bottom plates, hypochlorite-isolated embryos. ND2 -> OME-Zarr pipeline. Acquisition used **NIS-Elements JOBS** for object-detection-gated tiling (the repo ships `microscopy/ObjectDetection_Timelapse.bin`).
- Model: ResNet-18 (ImageNet init, 5-frame moving mean/std input), ~80% stage accuracy; >77% reported for death/hatch (per the pub; a secondary-source summary, verify in the pub's confusion matrices).
- Weights: **no checkpoint is published** in the repo or Zenodo software record (README tells you to train; Zenodo software record is a 1.6 MB code zip). So: code + data, not weights.
- Data: Zenodo "Time-course imaging data of nematode embryos" <https://zenodo.org/records/10211684>, **CC BY 4.0**, `cropped_embryos.zip` = **19,713,144,289 bytes (19.7 GB)**, OME-Zarr crops. Ground truth in repo `ground_truth/training_annotations.csv` (~124 embryos) and `test_annotations.csv` (~85 embryos) (row counts from CSV line counts; includes header). From the pub: 95 C. elegans movies in train/val/test splits; death examples were induced by osmotic shock (0.5 M / 0.75 M NaCl) because wild-type lethality is rare; two other species (C. portoensis, O. tipulae) added.
- Fit: **best available source of viability labels**; *not* boxes. Fine-tune/derive path only. Caveat: lethality induced by osmotic stress may look different from other causes; crops are pre-cropped, so detection on whole fields requires re-embedding crops into FOVs or using their FOV segmentation.

### 3.2 Deep-Pose-Tracker (DPT), worms + eggs
- Code: <https://github.com/cebpLab/Deep-Pose-Tracker> (MIT, 200). Paper: Saha et al., Sci Rep 16:27796 (2026), <https://doi.org/10.1038/s41598-026-63642-5> (200).
- Detects: pose (11 keypoints, YOLOv8-pose, 3,018 training imgs in the paper) **and a separate multi-class "worms and eggs" detector** (README feature 8: "Multi-class (worms and eggs) detection and counting").
- Data: "worms and eggs" set train 963 / val 49 / test 39 images = **1,051 images**; Roboflow-annotated; pose set 7,383/400/157. Drive folders: weights <https://drive.google.com/drive/folders/1ch3JN_IY-rmQ4s9Vm4pVGKK-ZEkv61Bl> (200), training data <https://drive.google.com/drive/folders/1Pc6U4-j09g7r7iSmUjc2XC4AXS1i_N6U> (200). I did **not** download or open the Drive contents (out of scope), so the exact egg-class names, file sizes and any viability distinction are **unverified**. Treat as live/unhatched eggs without viability labels.
- Imaging: Leica S9i / M165 FC stereomicroscope, **2x**, plates (paper). Eggs will be a few px at that scale.
- License: repo MIT; no separate license on Drive assets.
- Fit: fine-tune init for worm+egg (Ultralytics YOLOv8, ONNX export trivial); relabel to our class names. Need to check mapping of egg labels.

### 3.3 WormSwin
- Code: <https://github.com/bozeklab/worm-swin> (MIT, 200); paper <https://www.nature.com/articles/s41598-023-38213-7> (200).
- Detects: worm **instance segmentation** (HTC + Swin-L in MMDetection; also gives boxes). Adults on plates, incl. overlap/mating. No eggs, no viability.
- Weights: Zenodo <https://zenodo.org/records/8254728> (CC BY 4.0), `synthetic_csb-1_epoch_36.pth`, `bbbc010_epoch_36.pth`, `md_epoch_36.pth`, **3.035 GB each**.
- Data: Zenodo <https://zenodo.org/records/7456803> (CC BY 4.0): CSB-1 (2.9 GB; 56 videos, 10 annotated, 912x736 @ 5 Hz), Synthetic (7.5 GB, cut-and-paste worms on real backgrounds), MD mating set (197 MB; 450 patches 1012x1012). COCO JSON + binary masks.
- Fit: borrow data/masks, use as pseudo-labeler. Cannot run in our ONNX/TRT path as-is.

### 3.4 WormYOLO (Dong & Chen 2025)
- Paper <https://www.nature.com/articles/s41598-025-93533-0> (200). Code <https://github.com/1490560350/WormYOLO-Count> (200; **no license file**; custom Ultralytics fork with `yolov8/11-wormyolo.yaml`).
- Detects worm detection+segmentation, behavior features. Trained on CSB-1, Mating dataset, single-worm dataset.
- Weights+data: Zenodo record 13990566 "Weightsfiles.zip" (178.2 MB), `CSB-1_dataset.zip`, `MD_dataset.zip`, `Synthetic_dataset.zip`, `BBBC010_dataset.zip`; Zenodo license **CC BY 4.0** (the Zenodo API file list confirms). Paper's data-availability also lists a Google Drive.
- Fit: worm class only. The code-license gap (no LICENSE) is a risk for reuse of code; weights/data are CC BY.

### 3.5 Deep-Worm-Tracker
- <https://github.com/knaticat/Deep-Worm-Tracker> (MIT, 200). YOLOv5n/s at 640/832/1024 (`worm_yolov5{n,s}_{640,832,1024}.pt`, 3.9 to 14.8 MB, **in the repo**), StrongSORT re-ID. 3,000 annotated worm images + re-ID set (Google Drive, README link; not opened). Worms only; images include eggs as *background distractors*, not labeled.
- Fit: quick worm baseline and data; YOLOv5 format.

### 3.6 Generalist C. elegans detection (Escobar-Benavides et al.)
- <https://github.com/SantiagoEscobarBenavides/GeneralistCelegansDetection> (200). Paper <https://pmc.ncbi.nlm.nih.gov/articles/PMC10589765/> (200).
- Weights **in repo**: `YOLOv5s_General.pt` (58 MB), `YOLOv7t_General.pt` (49 MB), `YOLOv8n_General.pt` (24.9 MB), `YOLOv8s_General.pt` (89.9 MB). Worms on plates, trained for cross-domain generalization (style-transfer augmentation). **Repo has no license file**; images are not redistributed (only a list of source videos, `imgs.md`).
- Fit: worm class baseline for plates; license is unclear, so use for evaluation only until clarified.

### 3.7 embryomotility org (C. elegans embryo brightfield pipeline)
- Org <https://github.com/embryomotility> (200); repos (all MIT, updated 2026): `embryo-detection` <https://github.com/embryomotility/embryo-detection>, `embryo-stage`, `embryo-motility`, `acq-trigger` (a TCP daemon where the microscope client signals acquisition-complete and the server runs analysis).
- `embryo-detection`: **Mask R-CNN (torchvision ResNet50-FPN) for embryo boxes+masks**, `EmbryoDetector(weights, num_classes=2)` (so background + `embryo`; no viability class). **No weights published; training data path is a private symlink.**
- `embryo-stage`: ResNet18 + ResNet1D temporal model for the 1.5-fold transition; README: "Trained checkpoints are not included".
- `embryo-motility` includes hatching detection from pixel-change; end-to-end brightfield multi-well plate, imaged on a motorized microscope via Pycro-Manager (not NIS).
- Fit: the closest published *architecture* to Doug's use case; worth contacting the authors (contact via the org; repo author in code header is C. Brittin) for weights/labels. Nothing downloadable today.

### 3.8 Roboflow Universe (checked by fetching the pages)
- XenoK "C. elegans worm detection": <https://universe.roboflow.com/xenok/c-elegans-worm-detection-x9oah> (200 via WebFetch). 107 images, classes `line, worm`, **CC BY 4.0**, hosted "Roboflow Instant" model (mAP@50 78.9%, P 53.7%, R 96.4% as shown on the page). Weights are not downloadable (hosted only).
- awtrain "C. elegans" instance segmentation: <https://universe.roboflow.com/awtrain/c.-elegans> (200). 1.8k images, 1 class, **CC BY 4.0**, no model.
- c-elegans-project: <https://universe.roboflow.com/c-elegans-project> (200); "C. elegans Tracker V2" dataset v1 = 85 images (73/8/4), YOLO exports available incl. YOLO11 format; a hosted model exists. License not shown on the page I fetched.
- Roboflow "egg" searches return poultry eggs; I found **no C. elegans egg/embryo dataset on Roboflow Universe**.
- Fit: tiny sets; marginal beyond what the above provide.

### 3.9 Segmentation tools that are not detectors for our classes
- **Omnipose** worm models: <https://github.com/kevinjohncutler/omnipose-models> (200) has `worm_omni`, `worm_high_res_omni`, `worm_bact_omni` (26 MB each); data on OSF <https://osf.io/xmury/> (200). **License: "Omnipose NonCommercial License" (UW)**, so it is not suitable for a commercial product without a UW license. Worms only (adults, BBBC-like images).
- **Cellpose**: <https://github.com/MouseLand/cellpose> (BSD-3). General models only, no worm/egg specialist model that I could verify.
- **micro-sam**: <https://github.com/computational-cell-analytics/micro-sam> (MIT). Generalist light/EM SAM; I did not find a worm- or embryo-specific fine-tune. Useful as an **annotation tool** (box-prompt -> mask) rather than as a source of weights.
- **SegBio** (bioRxiv 2026): <https://github.com/zaslab/SegBio> (200; no license field). Crowded brightfield adult worms U-Net; weights `.pth` via Dropbox link in README (not downloaded). Worms only.
- **WormPose**: <https://github.com/iteal/wormpose> (BSD-3) + <https://github.com/iteal/wormpose_data> (BSD-3). Pose regression for single-worm Tierpsy videos; not a detector.
- **Tierpsy Tracker**: <https://github.com/Tierpsy/tierpsy-tracker> (MIT). Classical segmentation+tracking for single/multi-worm; the repo contains trained nets for some steps (I did not dig into them); no eggs/embryos. Tierpsy 2.0 fork <https://github.com/WeheliyeHashi/tierpsy_tracker_2.0> (200, no license field).
- **Worm-Yolo (YOLOv3, 2020)**: <https://github.com/paolobif/Worm-Yolo> (GPL-3.0, archived; README: ~1,068 imgs 1080x1920, 56,047 worms; weights via Google Drive link, not opened). Dated.
- **PLOS ONE fecundity YOLO (Coevolving)**: already in our repo docs; worms (larvae to young adults) on whole plates, not eggs. Paper <https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0354821> (200).
- **CShaper / CMap / EmbSAM**: confocal fluorescence membrane+nuclear channels, cell-level segmentation. **In scope for the fluorescence half of the goal**, but the stage range is 4-cell to 350-cell (CShaper, CShaperApp), up to the 550-cell stage (CMap), and "<=4-cell" to >=24-cell (EmbSAM), not 1-/2-cell. Details and licenses in section 8.
- **Hugging Face hub** (API search `elegans`, `nematode`, `c-elegans`, `worm-detection` on 2026-12-11): nothing usable. Hits were a Keras model `sjtans/Elegans_pytorch`, a ViT classifier `lillyguisnet/celegans-classifier-vit-h-14-finetuned` (undocumented, no card), plant-parasitic-nematode corm segmentation (`mujerry/*`, MIT), a soil nematode cyst dataset, and proteomics / connectome datasets. No worm/egg detector.
- **bioimage.io**: searched; no C. elegans worm/egg/embryo detection model surfaced in my search. I could not run the site's own filter (JS app), so treat as "none found", not "none exist".
- **Not verified / not found**: DeepLabCut C. elegans model (I did not find a published worm model in the DLC Model Zoo), "DeepWorm" (name used for neural-simulation projects, not a detector; not verified), WorMachine (classical ML feature classifier for fluorescence/brightfield worm phenotypes, MATLAB; PMC5769209; not a pretrained detector), lifespan machine and WormBot (hardware + classical image analysis; no public DL weights found).

## 4. Image databases and repositories

Flag key: **[VIABILITY]** = dead/alive, lethal/hatch or lifespan-outcome labels exist.

| Source | Link (status) | Content | Modality | Count | Annotation | License | Flag |
|---|---|---|---|---|---|---|---|
| **BBBC010** live/dead | <https://bbbc.broadinstitute.org/BBBC010> (200) | Adult worms, 384-well plate controls (ampicillin-treated = mostly **alive**, untreated = mostly **dead**) | Brightfield + GFP, 696x520, Molecular Devices Discovery-1 | 100 fields / 200 images | Per-image live/dead via well position (columns 1-12 alive, 13-24 dead); human-corrected foreground masks + per-worm masks | BBBC site-wide CC0 waiver (page footer text) | **[VIABILITY]** (worms, plate-level; not embryos) |
| BBBC011 metabolism | <https://bbbc.broadinstitute.org/BBBC011> (200) | Oil-red-O stained adults (+ stained eggs visible in worms), RNAi controls | Brightfield + fluorescent | 50 images | Phenotype (WT vs daf-2) | CC0 | no |
| BBBC012 infection | <https://bbbc.broadinstitute.org/BBBC012> (200) | clec-60p::GFP worms | Brightfield + GFP + mCherry | 120 fields, 360 images | Phenotype controls | CC0 | no |
| **BioImage Archive S-BIAD300** | <https://www.ebi.ac.uk/biostudies/BioImages/studies/S-BIAD300> (200) | "C. elegans microscopy dataset with lifespan, movement and segmentation annotations": adults, days 1 to 3 of life, from Pincus lab | Widefield brightfield, 8-bit PNG crops | 36,247 files (API `recordsFiltered`) | Folder-structured labels: `lifespan/<day>/<split>/<short|long>`; movement classes; body-part segmentation masks; train/val/test holdouts | Not stated in the study record I could read; check before use | **[VIABILITY-adjacent]** (lifespan outcome class, not dead/alive per frame; adult worms) |
| BioImage Archive S-BIAD1563 | <https://www.ebi.ac.uk/biostudies/BioImages/studies/S-BIAD1563> (200) | Raw+analysed motility data N2 vs pdl-1 | Video | 1,401 files | None for detection | CC BY 4.0 | no |
| BioImage Archive S-BIAD11 (WorMotel) | <https://www.ebi.ac.uk/biostudies/BioImages/studies/S-BIAD11> (200) | Lifespan/healthspan WorMotel | Imaging | 7,152 files | Lifespan data | not checked | possible lifespan data; not detection labels |
| **WormSwin datasets** | <https://zenodo.org/records/7456803> | Adult worms (CSB-1, Mating, Synthetic) | Brightfield-like gray plate videos | 10.6 GB total | COCO + binary masks | CC BY 4.0 | no (note: BBBC010 images used in paper) |
| WormYOLO data/weights | Zenodo 13990566 | Same datasets + BBBC010 + weights | | 10.1 GB | COCO/YOLO | CC BY 4.0 | no |
| **Arcadia embryos** | <https://zenodo.org/records/10211684> | C. elegans embryo single-embryo time-lapse crops (+2 other species) | Brightfield 20x, Nikon Ti2-E | 19.7 GB OME-Zarr | Per-embryo per-frame stage labels incl. **death, unfertilized, hatch** (GitHub CSVs) | CC BY 4.0 | **[VIABILITY]** (embryos; the only one) |
| Open Worm Movement Database | <https://zenodo.org/communities/open-worm-movement-database/> (via Zenodo, 15,001 results listed on the community page at search time) | Single-worm tracking videos, 386 genotypes, aging series to death | Brightfield, Tierpsy/MWT | 14,874 experiments (paper); HDF5 + WCON | Skeleton/outline from Tierpsy (auto), not hand labels | CC BY (stated in paper) | aging-to-death series exist, but **no dead/alive frame labels** (infer from movement/time); worms only |
| Zenodo 3235681 / 4970164 (high-content embryonic dev.) | <https://zenodo.org/records/3235681>, <https://zenodo.org/records/4970164> | Tool for cropping fluorescent embryo stacks; 40-gene RNAi phenotype movies | **Fluorescence** (germ layer / morphogenesis strains) | small (0.8 GB / 0.09 GB) | Phenotype signatures | CC BY 4.0 / CC0 | fluorescence data **is in scope** (see section 8); start stage not verified |
| Image Data Resource (IDR) | <https://idr.openmicroscopy.org/> (200) | Public API reachable (147 projects, 105 screens listed) | | | | per study | I could not find a brightfield worm/egg/embryo study by name (IDR study names are `idrNNNN-author-topic`, so name search is weak); **not exhaustively checked** |
| Cell Image Library / WormBase / WormAtlas | not verified (WormBase returned 403 to curl) | Reference anatomy/gallery images | | | | | not training sets; **not checked in depth** |
| Kaggle `kmader/high-content-screening-celegans` | <https://www.kaggle.com/datasets/kmader/high-content-screening-celegans> (listed by the Kaggle dataset-list API and a search result; a plain `curl` of the page returned 404, so page status not confirmed by curl) | Re-upload of BBBC010 (136 MB, license "Unknown" on Kaggle) | Brightfield/GFP | 384 images per description | live/dead by name | upstream CC0 | **[VIABILITY]** (duplicate of BBBC010; prefer BBBC) |
| Kaggle other | (API search `elegans`, `worm`, `nematode`) | `amitspiegel/nematodes-classification-on-food-type` (2.4 GB, CC BY-SA 4.0), `markbarsoummarkarian/c-elegans-copper-boundary` (MIT), `antonioccosta/markovian-c-elegans-behavior-across-scales` (56 GB, CC BY-NC-ND), behavior/connectome tables | mostly tracking/behavior | | no detection labels | mixed | no (contents not opened) |
| Hugging Face datasets | search `elegans`, `nematode` | none relevant (proteomics, connectome, FIB-SEM `gsstephenson/celegans-fibsem`, soil nematode cysts `Emulated-Inc/sci-nematode-cyst-count-soil`) | | | | | no |
| Roboflow Universe | see 3.8 | worms only (107 / 1.8k / 85 imgs) | | | boxes/masks | CC BY 4.0 (first two) | no |
| EmbryoMAE-Det (Sci Rep) | on request only (per earlier audit) | embryo detection | | | | | unknown; ask authors |

## 5. Gap analysis
- **No box-annotated embryo detection set is public.** The best embryo imagery is Arcadia's crops.
- **No public egg *viability* labels.** DPT eggs have no viable/dead split (unverified; contents not opened).
- **No public weights for any embryo model** (Arcadia, embryomotility: code only).
- Public worm data are mostly adult plate images; our target is 10x-20x brightfield/DIC through NIS-Elements.
- Weight licensing is messy: several repos (WormYOLO-Count, Generalist, SegBio) carry no license; Ultralytics YOLO11 stays AGPL-3.0 anyway; Omnipose is non-commercial.

## 6. Recommended upgrade path for the shipped model
(No work done; for Doug's go-ahead.)
1. **Start from stock YOLO11 COCO weights** (no public YOLO11 worm/egg weights exist to start from), then **stage-1 fine-tune the `worm` class** on public worm data: WormSwin CSB-1 + MD masks converted to boxes, plus DPT worms-and-eggs, Deep-Worm-Tracker 3k, XenoK/awtrain (CC BY). This fixes the worm class and gives plate robustness.
2. **Embryo classes from Arcadia**: build a converter `scripts/arcadia_to_yolo.py` that (a) reads FOV-level frames/crops, (b) re-embeds each crop at its tile coordinates or composes synthetic FOVs from crops on real empty backgrounds, (c) maps `death`/`unfertilized` -> `nonviable_embryo`, `proliferation..fold` -> `viable_embryo`. License CC BY 4.0 requires attribution. This is the only public route to non-viable embryo examples with real optics.
3. **Collect ~200-500 of Doug's own NIS-Elements frames** (viable/non-viable, worm), pre-label with the stage-1/2 model, correct in LabelMe/SAM2 (or micro-sam box->mask), and fine-tune last. Expect this step to dominate real-world accuracy; public data will not match his optics/sample prep.
4. **Contact embryomotility (C. Brittin) and the Arcadia authors** for weights/labels and permission; Arcadia's repo already uses NIS-Elements JOBS for acquisition.
5. Use WormSwin / WormYOLO only as **teachers** for pseudo-labels (heavy, non-ONNX).
6. Keep BBBC010 (CC0) as a **held-out worm viability sanity test** (whole-worm dead vs alive classification, not embryo).

## 7. Method and verification notes
- GitHub licenses read from `api.github.com/repos/<repo>` `license.spdx_id`; Zenodo license/size/files from `zenodo.org/api/records/<id>` (GET); BioStudies via the EBI API; Hugging Face via `huggingface.co/api/{models,datasets}?search=`; Kaggle via its public dataset-list endpoint. Roboflow pages fetched with WebFetch.
- I did not download any training data or weights. Google Drive links were only checked for HTTP 200 (folder titles `weights` and `training_dataset`).
- Items marked "not verified" were not confirmed from primary sources.

## 8. Early embryos (1-cell and 2-cell): re-ranking for the actual goal (2026-12-12)

Goal restated by Doug: detect **1-cell (zygote) and 2-cell** *C. elegans* embryos, on his confocal (fluorescence)
and the NIS-Elements brightfield/DIC workstation. Fluorescence data and models are therefore **in scope**.
The README carries the two-objective, ranked version of this section.

### 8.1 Findings
- **No public model detects 1-cell vs 2-cell embryos in a field of view.** The nearest thing is a
  *classifier* of the first-division phase for centred 1-cell DIC embryos (EvoCellNet).
- **CShaper, CMap, EmbSAM and 3DMMS start at roughly the 4-cell stage.** The CShaperApp paper states its dataset
  "covers *C. elegans* embryogenesis from the 4-cell to 350-cell stages"; EmbSAM's data run from "<=4-cell" to
  >=24-cell (the exact earliest stage is not stated; I could not tell whether a 2-cell frame exists). CMap
  segments up to 550 cells. None document 1- or 2-cell frames.
- **The only public data that is explicitly 1-cell** are the DIC first-division movies from the Delattre lab
  (Valfort et al. 2018; Lyon video server), which start when the male and female pronuclei meet. PhenoBank holds
  the Sonnichsen 2005 DIC movies from ~20 min after fertilization to the 4-cell stage (>40,000 recordings), but I
  could not confirm bulk access (portal needs JavaScript; a secondary summary says raw recordings are on request).
- **Arcadia's embryos** (brightfield 20x, Nikon) are the only open set with death/unfertilized labels. Their
  "proliferation" class spans 1-cell to just before bean, so 1-/2-cell frames need relabelling.
- **EmbryoMAE-Det** "early-stage" means *before the 2-fold stage*; it does not split 1-cell from 2-cell, and its
  code/data are on request.
- **Polar bodies** are a known confounder in nuclear-fluorescence early embryos (a polar-body detector is mentioned in
  the Hirsch et al. linajea work per a search-result summary; the source page could not be opened to confirm). Any fluorescence 1/2-cell counter has to handle them.

### 8.2 Additional candidates checked in this pass
| Item | Link | Status |
|---|---|---|
| EvoCellNet / nematode-Classification (weights in repo, MIT) | <https://github.com/CyCelsLab/nematode-Classification> | 200; `modelWeights/nematodeNet.pt` 3.17 MB; Colab notebook; paper CC BY-NC-ND 4.0 |
| First embryonic division classification paper | <https://doi.org/10.1038/s41540-025-00566-2> | 200 (cookie-query redirect); 4 phases; >=91% accuracy; 21-23 species, 213 recordings; DIC 100x NA 1.4, 0.5 s |
| Valfort 2018 PLoS Biol | <https://doi.org/10.1371/journal.pbio.2005099> | 200; CC BY 4.0 per Crossref |
| Lyon DIC video server | <https://www.ens-lyon.fr/LBMC/NematodeCell/videos/> | 200 over HTTPS (HTTP version timed out); Wayback copy exists |
| PhenoBank | <https://phenobank.mpi-cbg.de/> | 200; page needs JavaScript so content not read by fetch |
| Sonnichsen 2005 Nature | <https://doi.org/10.1038/nature03353> | 200 |
| Green et al. 2024 (Cell) + Zenodo 7761843 | <https://doi.org/10.1016/j.cell.2024.04.012>, <https://zenodo.org/records/7761843> | Zenodo API: CC BY 4.0, 10 files, 19.4 GB; Zenodo HTML 403 to curl |
| CShaper | <https://github.com/cao13jf/CShaper> | 200; GPL-3.0; pretrained model on Google Drive (not opened); 4-cell to 350-cell |
| CMap | <https://github.com/cao13jf/CMap> | 200; no license field in GitHub API, README says CC BY-NC-ND 4.0; checkpoint `CMap_model_epoch_50.pth` via OneDrive/Colab |
| CShaperApp | <https://github.com/cao13jf/CShaperApp> | GPL-3.0 |
| CShaper figshare | <https://doi.org/10.6084/m9.figshare.12839315> | 202 to curl (valid DOI, content not opened) |
| EmbSAM paper and data | <https://www.nature.com/articles/s42003-025-09220-3>, <https://doi.org/10.6084/m9.figshare.29064530>, <https://bcc.ee.cityu.edu.hk/cmos/embsam> | 200 / 202 / 200; license of the figshare deposit not read |
| 3DMMS data | <https://figshare.com/articles/dataset/Dataset_for_MMS/7781777> | 403 to curl; MIT, 170.68 MB, from a search-result snippet |
| Cell Tracking Challenge Fluo-N3DH-CE | <https://celltrackingchallenge.net/3d-datasets/> | 200; Zeiss LSM 510, 63x/1.4 oil; **non-CTC use needs explicit permission** |
| Hirsch et al. nuclei tracking data/weights | <https://zenodo.org/records/4630933>, <https://github.com/funkelab/linajea> | Zenodo license CC BY-NC-ND 4.0; includes pretrained `Fluo-N3DH-CE_seg.pth`/`flow.pth` (23.6 MB / 23.7 MB) for nuclei; linajea repo MIT |
| DevoLearn | <https://github.com/DevoLearn/devolearn> | 200; MIT; membrane/nucleus segmentors and lineage-population regressor; source stages not verified |
| Cellpose / Cellpose-SAM | <https://github.com/MouseLand/cellpose> | 200; BSD-3-Clause (the README badge says GPL-3 but the LICENSE file is BSD-style and GitHub reports BSD-3) |
| StarDist | <https://github.com/stardist/stardist> | 200; BSD-3-Clause |
| SAM2, micro-sam | <https://github.com/facebookresearch/sam2>, <https://github.com/computational-cell-analytics/micro-sam> | 200; Apache-2.0, MIT |
| Begasse et al. 2015 (temperature, first division) | <https://doi.org/10.1016/j.celrep.2015.01.016> | 200; movies' download location not verified |

### 8.3 Could not verify / not found
- **bioimage.io**: the collection file I could read (9 KB) has no elegans/embryo/nematode entry; the full
  collection API could not be reached, so this is a weak negative.
- **IDR**: no early-embryo study located. The search-engine API with `organism=Caenorhabditis elegans` returned
  zero results (key may differ), and project names are `idrNNNN-author-topic`, so a name search cannot reveal
  topics. Not exhaustively checked.
- **WormBase phenotype images / WormAtlas / Cell Image Library**: not checked in depth (WormBase refused curl).
- **StarryNite / AceTree / WormGUIDES / EPIC lineage images**: no downloadable early-stage image set located.
- **Roboflow, Kaggle, Hugging Face**: no early-embryo or embryo detection dataset or model found.
- **Roboflow Universe** pages could only be read through a fetch tool, not curl (403).
- Google Drive weight/data folders (Deep-Pose-Tracker, CShaper) were not opened.
