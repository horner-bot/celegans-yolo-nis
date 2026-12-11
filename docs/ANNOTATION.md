# Annotation workflow: LabelMe + SAM2

1. **Export frames** from NIS (ND2 -> 16-bit TIFF per field) or read ND2 directly; keep um/px in a sidecar CSV.
   `celegans-detect ... --source x.nd2` can also dump frames with model pre-labels once a first model exists.
2. **Quick prompts in LabelMe** (`pip install labelme`, https://github.com/wkentaro/labelme): one rectangle (or
   one point) per object, label `viable_embryo` / `nonviable_embryo` / `worm` (aliases such as `viable`, `dead_embryo`,
   `larva` are mapped by the converter).
3. **SAM2 refinement**: `python scripts/sam2_propose.py <labelme_dir> --model facebook/sam2.1-hiera-small`
   converts each prompt into a SAM2 mask -> polygon (flag `sam2: true`). Tight polygons give tight boxes for
   curled worms and allow switching to YOLO11-seg later.
4. **Review** every image in LabelMe: fix polygons, delete false objects, resolve `nonviable_candidate` using
   the 24 h re-image. A second person reviews 10 % of images; track disagreement per class.
5. **Model-assisted loop** (after ~200 images): run the current model, convert detections to LabelMe JSON, and
   only correct. This is how annotation time drops from minutes to seconds per image.
6. **Convert**: `celegans-labelme2yolo <labelme_dir> data/celegans --val-frac 0.2 --group-regex "^session\d+"`
   (rectangles and polygons -> YOLO boxes; unknown labels raise an error).
7. **Prepare** (tiles, rot90, contrast copies): `python -m celegans_det.prepare data/celegans data/celegans_prep --tile 1024 --rot90`.
