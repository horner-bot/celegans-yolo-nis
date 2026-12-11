import os
import numpy as np
import pytest
from celegans_det.detector import select_ort_providers, Detector


def test_ort_providers_default_and_cpu(monkeypatch):
    monkeypatch.delenv("CELEGANS_ORT_PROVIDER", raising=False)
    p = select_ort_providers()
    assert p[-1] == "CPUExecutionProvider" and "TensorrtExecutionProvider" not in p
    assert select_ort_providers("cpu") == ["CPUExecutionProvider"]


def test_engine_without_tensorrt_falls_back(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "tensorrt":
            raise ImportError("no tensorrt")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    eng = tmp_path / "m.engine"; eng.write_bytes(b"x")
    with pytest.raises(RuntimeError):
        Detector(str(eng))
    onnx = os.environ.get("CELEGANS_ONNX")
    if onnx and os.path.exists(onnx):
        (tmp_path / "m.onnx").write_bytes(open(onnx, "rb").read())
        d = Detector(str(eng))
        assert d.backend_name == "ort"
