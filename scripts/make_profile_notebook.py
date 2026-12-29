"""Generate notebooks/convnet_profile_colab.ipynb (where the T4 time of our convolutional network goes).

    python scripts/make_profile_notebook.py notebooks/convnet_profile_colab.ipynb [branch]
"""

import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}  # noqa: E731
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                  "source": s.strip("\n").splitlines(True)}
BRANCH = sys.argv[2] if len(sys.argv) > 2 else "claude/project-thread-e12h1n"

cells = [
    md("""
# Where does our network spend its time on the T4?

Speed only: random weights, no dataset, no training. Same timing rules as Gate 1.

1. PyTorch: time of every part of the network at 640 and 896 high.
2. PyTorch: five variants (smaller last stage, narrower decoder, cheaper output, extra 1/4 branch).
3. PyTorch: the whole network at 13 input heights.
4. TensorRT: the network and its variants, with TensorRT's own time per layer. Slow part: a few minutes per build.

**How to run:** *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*, and accept the Google Drive request.
Results are saved in `avrh_convnet_profile/`. After a stop, *Run all* again: finished steps are skipped.
"""),
    code(f"""
SESSION = "prof-s1"
SAVE_TO_DRIVE = True
BRANCH = "{BRANCH}"
"""),
    code("""
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:", gpu)
assert gpu and "T4" in gpu, "Switch the runtime to a T4 GPU (Runtime -> Change runtime type)."
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/avrh_convnet_profile"
else:
    OUT = "/content/avrh_convnet_profile"
!mkdir -p "$OUT"
"""),
    code("""
%%bash -s "$BRANCH"
set -e
cd /content && rm -rf /content/avrh
git clone -q --depth 1 -b "$1" https://github.com/AntoineBesson/Active-Vision-on-reduced-hardware.git avrh
git -C avrh log --oneline -1
"""),
    code("""
%%bash
set -e
cd /content/avrh
pip install -q -e . "timm>=1.0.20" nvidia-ml-py pytest onnx onnxsim onnxruntime 2>&1 | grep -iE "^error" || true
pip install -q --extra-index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.13.3.9 tensorrt-cu12-bindings==10.13.3.9 tensorrt-cu12==10.13.3.9 2>&1 | grep -iE "^error" || true
python - <<'PY'
import torch, onnx, tensorrt, timm
print("torch", torch.__version__, "| tensorrt", tensorrt.__version__, "| onnx", onnx.__version__, "| timm", timm.__version__)
assert torch.cuda.is_available(), "an install replaced torch: Runtime -> Disconnect and delete runtime, then run again"
PY
python -m pytest -q tests/test_profile_convseg.py
"""),
    code("""
# One process per step: a crash loses that step only, and the next Run all tries it again.
import os, subprocess, sys, time
os.chdir("/content/avrh")
base = [sys.executable, "-m", "scripts.profile_convseg", "--out", OUT, "--session", SESSION]
steps = subprocess.run(base + ["--list"], capture_output=True, text=True, check=True).stdout.split()
t0, failed = time.time(), []
os.makedirs(f"{OUT}/logs", exist_ok=True)
for s in steps:
    if os.path.exists(f"{OUT}/{SESSION}/{s}.json"):
        print(f"{s}: already done"); continue
    print(f"{s}  ({(time.time() - t0) / 60:.0f} min so far)")
    with open(f"{OUT}/logs/{SESSION}_{s}.log", "w") as log:
        proc = subprocess.Popen(base + ["--steps", s, "--strict-t4"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in proc.stdout:
            log.write(line)
            if " ms" in line and line.startswith("  ") and "%" not in line[:40]: print(line, end="")
    if proc.wait() != 0:
        failed.append(s); print(f"   {s} FAILED, see {OUT}/logs")
print("\\nFAILED, run this cell again: " + ", ".join(failed) if failed else f"\\nSESSION COMPLETE: {SESSION}")
print("\\n" + subprocess.run(base[:3] + ["--report", f"{OUT}/{SESSION}"], capture_output=True, text=True).stdout)
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
