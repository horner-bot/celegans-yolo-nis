"""Optional smoke test with a trained ONNX model (set CELEGANS_ONNX=path). Skipped otherwise."""
import os
import numpy as np
import pytest
from celegans_det.synth import render_frame

ONNX = os.environ.get("CELEGANS_ONNX")


@pytest.mark.skipif(not ONNX or not os.path.exists(ONNX or ""), reason="no CELEGANS_ONNX model")
def test_ort_detector_runs_and_tiles():
    from celegans_det.detector import Detector
    det = Detector(ONNX, backend="ort", imgsz=640, conf=0.05)
    img, _ = render_frame(640, 640, 4, 2, 1, seed=7)
    r = det.predict(img)
    assert set(r.timings_ms) >= {"preprocess", "inference", "postprocess", "total"}
    big, _ = render_frame(1400, 1400, 10, 4, 2, seed=8)
    r2 = det.predict(big, tile=640)
    assert r2.timings_ms["n_tiles"] >= 4


@pytest.mark.skipif(not ONNX or not os.path.exists(ONNX or ""), reason="no CELEGANS_ONNX model")
def test_server_client_roundtrip():
    import threading, socket, time
    from celegans_det import server
    from celegans_det.client import DetectClient
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    th = threading.Thread(target=server.serve, args=(ONNX, "127.0.0.1", port), kwargs={"conf": 0.05}, daemon=True)
    th.start()
    cl = DetectClient(f"http://127.0.0.1:{port}")
    for _ in range(100):
        try:
            cl.health(); break
        except Exception:
            time.sleep(0.1)
    img, _ = render_frame(512, 512, 3, 1, 1, seed=9)
    res = cl.detect(img.astype(np.uint16)[None, :, :, None])
    assert "detections" in res and "counts" in res
