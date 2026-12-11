import json
import numpy as np
import pytest
from celegans_det.preprocess import to_hwc3, normalize_to_uint8, letterbox
from celegans_det.nms import nms, box_iou, batched_nms
from celegans_det.tiling import tile_windows, merge_detections, slice_yolo_dataset
from celegans_det.types import Detection, DetectionResult
from celegans_det.synth import render_frame, make_dataset
from celegans_det.layers import binary_masks, label_image, table_rows
from celegans_det.stitch import TileInfo, px_to_stage, to_stage_detections, dedupe_global, tile_grid
from celegans_det.labelme2yolo import convert_one
from celegans_det.prepare import rot90_labels
from celegans_det.detector import decode_yolo_output


def test_to_hwc3_layouts():
    g16 = (np.random.default_rng(0).integers(0, 4095, (50, 60))).astype(np.uint16)
    assert to_hwc3(g16).shape == (50, 60, 3)
    assert to_hwc3(g16[None, :, :, None]).shape == (50, 60, 3)          # NIS (Z,Y,X,C)
    z3 = np.stack([g16] * 3)[..., None]
    assert to_hwc3(z3).shape == (50, 60, 3)                              # 2.5D
    assert normalize_to_uint8(g16).dtype == np.uint8


def test_letterbox():
    img = np.zeros((300, 600, 3), np.uint8)
    out, r, (px, py) = letterbox(img, 640)
    assert out.shape == (640, 640, 3) and abs(r - 640 / 600) < 1e-6 and px == 0 and py > 0


def test_nms_basic():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    s = np.array([0.9, 0.8, 0.7], np.float32)
    assert list(nms(b, s, 0.5)) == [0, 2]
    assert box_iou(b[:1], b[:1])[0, 0] == pytest.approx(1.0)
    assert len(batched_nms(b, s, np.array([0, 1, 0]), 0.5)) == 3


def test_tiles_cover_image():
    wins = list(tile_windows(1000, 1500, 640, 0.2))
    cov = np.zeros((1000, 1500), bool)
    for x0, y0, x1, y1 in wins:
        cov[y0:y1, x0:x1] = True
    assert cov.all()


def test_merge_split_worm():
    a = Detection(0, 0, 100, 20, 0.9, 2, "worm")
    b = Detection(60, 0, 100, 20, 0.8, 2, "worm")   # fragment fully inside a -> IoS 1
    assert len(merge_detections([a, b])) == 1


def test_slice_dataset_labels_valid():
    img, lab = render_frame(800, 800, 5, 2, 1, seed=3)
    for t, l, _ in slice_yolo_dataset(img, lab, 512, 0.2):
        assert t.shape[0] <= 512 and ((l[:, 1:] >= 0) & (l[:, 1:] <= 1)).all()


def test_rot90_labels_roundtrip():
    lab = np.array([[0, 0.2, 0.3, 0.1, 0.05]], np.float32)
    assert np.allclose(rot90_labels(lab, 4), lab)
    r = rot90_labels(lab, 1)
    assert np.allclose(r[0, 1:], [0.3, 0.8, 0.05, 0.1])


def test_layers_and_table():
    res = DetectionResult([Detection(10, 10, 30, 20, 0.9, 0, "viable_embryo"),
                           Detection(40, 5, 90, 25, 0.8, 2, "worm")], (64, 100))
    m = binary_masks(res)
    assert m["viable_embryo"].sum() == 200 and m["worm"].sum() == 1000 and m["nonviable_embryo"].sum() == 0
    lab = label_image(res)
    assert lab.dtype == np.int32 and set(np.unique(lab)) == {0, 1, 2}
    assert len(table_rows(res)) == 2


def test_stage_mapping_and_dedupe():
    t1 = TileInfo("a", 0, 0, 100, 100, 1.0)
    t2 = TileInfo("b", 80, 0, 100, 100, 1.0)        # 20 px overlap
    d1 = to_stage_detections([Detection(85, 40, 99, 60, 0.9, 0, "viable_embryo")], t1)
    d2 = to_stage_detections([Detection(5, 40, 19, 60, 0.8, 0, "viable_embryo")], t2)
    assert d1[0].stage_x_um == pytest.approx(42) and d2[0].stage_x_um == pytest.approx(42)
    assert len(dedupe_global(d1 + d2)) == 1
    assert len(tile_grid(0, 0, 1000, 500, 300, 300, 0.1)) == 4 * 2


def test_labelme_convert():
    js = {"imageWidth": 100, "imageHeight": 50, "shapes": [
        {"label": "viable", "shape_type": "rectangle", "points": [[10, 10], [30, 20]]},
        {"label": "worm", "shape_type": "polygon", "points": [[50, 5], [90, 10], [70, 40]]}]}
    lab = convert_one(js)
    assert lab.shape == (2, 5) and lab[0, 0] == 0 and lab[1, 0] == 2
    assert lab[0, 1] == pytest.approx(0.2) and lab[1, 4] == pytest.approx(35 / 50)
    with pytest.raises(ValueError):
        convert_one({"imageWidth": 1, "imageHeight": 1, "shapes": [{"label": "cat", "points": [[0, 0], [1, 1]]}]})


def test_decode_yolo_output():
    out = np.zeros((1, 7, 3), np.float32)
    out[0, :4, 0] = [320, 320, 40, 20]; out[0, 4, 0] = 0.9           # viable
    out[0, :4, 1] = [322, 320, 40, 20]; out[0, 4, 1] = 0.6           # duplicate
    out[0, :4, 2] = [100, 100, 30, 30]; out[0, 6, 2] = 0.1           # below conf
    d = decode_yolo_output(out, 0.25, 0.5, 300, 1.0, 0, 0, (640, 640), ["viable_embryo", "nonviable_embryo", "worm"])
    assert len(d) == 1 and d[0].label == "viable_embryo" and d[0].x1 == pytest.approx(300)


def test_synthetic_dataset(tmp_path):
    y = make_dataset(tmp_path / "syn", 3, 1, 320)
    assert y.exists() and len(list((tmp_path / "syn" / "labels" / "train").glob("*.txt"))) == 3
