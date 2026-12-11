"""Out-of-process inference server (the Nikon-recommended pattern for heavy packages like torch/TensorRT).

Nikon's JOBS Python docs warn that installing torch into the NIS-Elements Python can break NIS and
recommend running such code out of process and talking to it over HTTP (FastAPI/httpx in their
examples). This server uses only the stdlib so it has no extra dependencies; the model is loaded
once at start-up (persistent session).

Protocol: POST /detect with body = raw .npy bytes of the frame (any NIS layout: (Z,Y,X,C), (Y,X), ...).
Query params: conf, iou, tile. Response: JSON DetectionResult. GET /health -> {"ok": true, ...}.
"""
from __future__ import annotations
import argparse, io, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import threading
import numpy as np

from .cache import get_detector

_STATE = {"det": None, "lock": threading.Lock(), "n": 0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        det = _STATE["det"]
        if urlparse(self.path).path == "/health":
            self._send(200, {"ok": True, "weights": det.weights, "backend": det.backend_name,
                             "names": det.names, "frames": _STATE["n"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/detect":
            return self._send(404, {"error": "not found"})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        t0 = time.perf_counter()
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        frame = np.load(io.BytesIO(body), allow_pickle=False)
        t1 = time.perf_counter()
        det = _STATE["det"]
        with _STATE["lock"]:  # one GPU stream; serialise requests
            old = det.conf, det.iou
            det.conf = float(q.get("conf", det.conf)); det.iou = float(q.get("iou", det.iou))
            res = det.predict(frame, tile=int(q["tile"]) if q.get("tile") else None)
            det.conf, det.iou = old
            _STATE["n"] += 1
        out = res.to_dict()
        out["timings_ms"]["decode_request"] = (t1 - t0) * 1e3
        self._send(200, out)


def serve(weights, host="127.0.0.1", port=8765, **kw):
    _STATE["det"] = get_detector(weights, **kw)
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"celegans-det server on http://{host}:{port} weights={weights}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tile", type=int, default=None)
    a = ap.parse_args(argv)
    serve(a.weights, a.host, a.port, imgsz=a.imgsz, conf=a.conf, backend=a.backend, device=a.device, tile=a.tile)


if __name__ == "__main__":
    main()
