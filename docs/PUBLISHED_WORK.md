# Published work this project borrows from

*Moved out of the README on 2026-12-12 so the README can open with the early-embryo goal. Content unchanged.*

## Overview

## 1. Peng et al., "From manual counting to YOLO" (Coevolving Lab, bioRxiv 2025; later PLOS ONE)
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

## 2. Medewar et al., EmbryoMAE-Det (Scientific Reports, published 11 Sep 2026)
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

