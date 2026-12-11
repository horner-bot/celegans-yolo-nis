# Windows PowerShell: create a venv, install the lightweight runtime (ONNX Runtime, no torch needed), run the quickstart.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\quickstart.ps1          (CPU / default ONNX Runtime)
#        $env:GPU=1; powershell -ExecutionPolicy Bypass -File scripts\quickstart.ps1   (onnxruntime-gpu)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path ".venv")) { py -3 -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install -q --upgrade pip
python -m pip install -q -e .
if ($env:GPU -eq "1") { python -m pip install -q onnxruntime-gpu } else { python -m pip install -q onnxruntime }
python -m pip install -q opencv-python-headless nd2
celegans-quickstart @args
