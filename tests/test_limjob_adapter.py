"""Exercise the JOBS adapter with fake limjob objects that mimic the documented API."""
import numpy as np
import limjob_adapter as la


class FakeImage:
    bitsPerComponent = 12
    componentCount = 1
    calibration = (0.65, 0.65, 1.0)

    def __init__(self, arr):
        self._a = arr; self._a.setflags(write=False)

    def array(self):
        return self._a                                    # read-only (Z,Y,X,C) like limjob

    def transformPxToStage(self, x, y):
        return [1000 + 0.65 * v for v in x], [2000 + 0.65 * v for v in y]


class FakePointSet:
    def __init__(self):
        self.x, self.y = [], []

    def append(self, x, y, z=None):
        self.x += list(x); self.y += list(y)


class NS:
    pass


def _job():
    job = NS(); job.PyDetect = NS(); job.NewPointSet = NS(); job.NewPointSet.PointSet = FakePointSet()
    return job


def fake_detect(frame):
    assert frame.ndim == 4 and frame.shape[0] == 1
    d = {"x1": 10.0, "y1": 10.0, "x2": 30.0, "y2": 20.0, "cx": 20.0, "cy": 15.0, "conf": 0.9, "cls": 0, "label": "viable_embryo"}
    return {"detections": [d], "counts": {"viable_embryo": 1, "nonviable_embryo": 0, "worm": 0}, "timings_ms": {"total": 1.0}}


def test_frame_processor_end_to_end(tmp_path):
    moves = []
    dev = la.DeviceAPI(XY_Move=lambda x, y: moves.append((x, y)))
    cfg = la.TaskConfig(task_name="PyDetect", stop_count=2, center_class="viable_embryo", pointset_task="NewPointSet",
                        csv_path=str(tmp_path / "d.csv"))
    proc = la.FrameProcessor(cfg, detect_fn=fake_detect)
    job = _job()
    img = FakeImage(np.zeros((1, 64, 64, 1), np.uint16))
    r1 = proc.process((img,), job, device=dev)
    assert job.PyDetect.n_viable_embryo == 1 and not hasattr(job.PyDetect, "StopFlag")
    r2 = proc.process((img,), job, device=dev)
    assert job.PyDetect.total_viable_embryo == 2 and job.PyDetect.StopFlag == 1 and "StopFlag=1" in r2["actions"]
    assert moves[0] == (1013.0, 2009.75) and len(job.NewPointSet.PointSet.x) == 2
    assert (tmp_path / "d.csv").read_text().count("viable_embryo") == 2


def test_set_task_param_converts_numpy():
    job = _job()
    la.set_task_param(job, "PyDetect", "arr", np.arange(3))
    la.set_task_param(job, "PyDetect", "n", np.int64(4))
    assert job.PyDetect.arr == (0, 1, 2) and type(job.PyDetect.n) is int


def test_roi_disabled_by_default():
    assert la.add_roi_rect(None, la.RoiConfig(), 0, 0, 1, 1) is False
