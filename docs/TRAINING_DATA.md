# Training data requirements

## Class definitions (annotation guide)
| Class | Include | Exclude / edge cases |
|---|---|---|
| `viable_embryo` | Laid (ex utero) embryo with intact eggshell and normal developing morphology: cleaving cells, gastrula, comma/1.5-/2-/3-fold, pretzel. | Hatched L1 -> `worm`. Embryos *inside* a worm are not labelled in v1 (in utero detection is a separate problem; see EmbryoMAE-Det). |
| `nonviable_embryo` | Embryo that will not hatch: unfertilised oocyte (uniform, no cleavage), arrested/disorganised mass, collapsed/misshapen shell, no progression across a time series. | If unsure from a single frame, mark `nonviable_candidate` in LabelMe and resolve with the 24 h re-image (unhatched = non-viable). The converter refuses unknown labels until you decide. |
| `worm` | Any larva (L1-L4) or adult, one box around the whole body, including curled worms. | Worm tracks in the lawn, debris, bubbles. |

Ground truth for viability should come from **time-resolved scoring** (re-image the same plate/slide 24 h later:
hatched = viable, unhatched = non-viable), not from single-frame appearance alone. Single-frame morphology is what
the model learns; the hatch outcome is what makes the label correct.

## How much data (planning targets, not guarantees)
These are starting targets from general detection practice, sized against the two papers below:
the fecundity paper fine-tuned YOLOv11-L on only **331 annotated images (231 train / 50 / 50)**, while EmbryoMAE-Det
used **1,547 annotated worm channels with 47,852 embryos** plus 20,000 unlabelled channels for pretraining.

| Phase | Images (camera fields) | Instances per class | Purpose |
|---|---|---|---|
| Pilot | 150-300 | >= 300 viable, >= 150 non-viable, >= 150 worm | Prove the pipeline, first mAP, find label ambiguity |
| PoC demo | 600-1,000 | >= 1,500 viable, >= 800 non-viable, >= 500 worm | Demo-quality counts at one magnification + one modality |
| Robust | 2,000+ across >= 5 sessions | >= 5,000 / 2,000 / 1,500 | Session/illumination robustness, both BF and DIC |

* **Class balance:** non-viable embryos are usually rarer. Do not discard viable examples - instead oversample
  non-viable images (duplicate list entries in a train txt) or collect from treatments that raise lethality
  (e.g. RNAi/known embryonic-lethal conditions) so non-viable is >= 25 % of embryo instances.
* **Background images:** add 5-10 % frames with no objects (empty agar, debris, bubbles) to cut false positives.
* **Splits by session/slide, never by tile.** Tiles from one field leak between train and val otherwise
  (`labelme2yolo --group-regex`).
* **Magnification:** pick one primary objective for the PoC (10x is the sweet spot for embryos ~50 x 30 um: roughly
  75 x 45 px at 0.65 um/px, depending on camera). Record um/px per image. If 4x and 20x are needed, include all
  of them in training (>= 20 % each) or train one model per objective - YOLO's scale augmentation does not fully
  cover a 2-5x change in optical resolution.
* **Brightfield vs DIC:** they look different (DIC has directional relief/shadow-cast edges). Either collect both
  (>= 30 % of the minority modality) or train one model per modality. Keep the DIC prism/shear orientation fixed,
  or add rotations (done: rot90 offline + flips), because relief direction rotates with the image.
* **Bit depth:** store raw 12/16-bit TIFF/ND2; conversion to 8-bit happens in `preprocess.normalize_to_uint8`
  (percentile stretch) identically for training and inference.
* **2.5D option:** if Z stacks are acquired, three planes (best focus +- 1 step) can be packed into the 3 input
  channels (`to_hwc3` on a (3,Y,X,1) array) - the idea comes from EmbryoMAE-Det's 5-slice 2.5D input.

## Augmentation (configs/train_microscopy.yaml + prepare.py)
* grayscale -> 3 channels (replicated), **hue/saturation jitter off** (`hsv_h=0, hsv_s=0`)
* brightness `hsv_v=0.35`; contrast/gamma copies offline (`prepare.py --contrast-copies N`)
* flips both axes, small online rotations (`degrees=15`), exact 90-degree rotations offline (`--rot90`)
* mosaic on (small objects), mixup off (blending transmitted-light frames is unrealistic), moderate scale (0.3)
* tiles for large frames: `prepare.py --tile 1024 --overlap 0.2` keeps boxes with >= 50 % visible area
