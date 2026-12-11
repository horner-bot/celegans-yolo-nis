# GA3 recipe: YOLO11 C. elegans detection -> binary layers + table

The `.ga3` format is binary and undocumented, so build this graph in the GA3 editor (5 minutes) and save it as
`celegans_yolo.ga3`. Patterned on Laboratory-Imaging GA3-examples (Cellpose / StarDist / InstanSeg Python nodes).

```
[Channels: BF or DIC] --inp[0]--> [Python (2D) node: ga3_yolo_node.py]
                                   out[0] Binary viable_embryo    --> [SaveBinaries]      --> layers in ND2
                                   out[1] Binary nonviable_embryo --> [SaveBinaries]
                                   out[2] Binary worm             --> [SaveBinaries]
                                   out[3] Binary det_ids (Int32)  --> [Object Measurement (area, length)] --> [SaveTables]
                                   out[4] Table YoloDetections    --> [SaveTables]  (JOBS table / Custom GA3)
```
Steps
1. Insert *Python* node (ND Processing & Conversions). Add 1 channel input, 4 binary outputs, 1 table output.
2. Paste `nis/ga3/ga3_yolo_node.py`.
3. User parameters: P0 `mode` Selection {server, local}; P1 `target` Path/Text (server URL or weights path); P2 `conf` Slider 0-1.
4. Python interpreter
   * `mode=server`: Built-in Python is enough (client = numpy + urllib). Add the repo `src` to `sys.path` or copy
     `celegans_det/client.py` next to the recipe.
   * `mode=local`: *Run out of process* (or *Managed environment* with `nis/ga3/environment.yaml`), pointing at
     the conda env's `pythonw.exe`; copy `limnode.py` and `limtabledata.py` into that env's site-packages (Nikon docs).
5. Connect outputs to SaveBinaries / SaveTables. In JOBS use the *General Analysis 3* task during acquisition
   (tables accessible to the JOB for decisions) or *Execute GA3 After Run* (see JOBS-examples 51-GA3_in_JOBs).
