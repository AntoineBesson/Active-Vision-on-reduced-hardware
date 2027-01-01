"""Generate notebooks/convnet_gate1_colab.ipynb (Gate 1 of the convolutional network plan, on a Colab T4).

    python scripts/make_convnet_notebook.py notebooks/convnet_gate1_colab.ipynb [branch]
"""

import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}  # noqa: E731
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                  "source": s.strip("\n").splitlines(True)}
BRANCH = sys.argv[2] if len(sys.argv) > 2 else "claude/project-thread-e12h1n"

cells = [
    md("""
# Gate 1: speed of our convolutional network on a T4

Times `ConvSegNet` with five encoders, two decoder widths (128, 96), with (`W1`) and without (`U`) the horizon warp,
at 640, 768 and 896 high. Batch 1, FP16, from a 1024x2048 frame on the GPU to 1024x2048 labels, random weights.
No dataset and no training.

1. PyTorch times for all 20 networks at 3 sizes.
2. TensorRT engines only for the cases fast enough in PyTorch, because both engines must pass.
   Width 96 is built only where width 128 does not already pass.
3. YOLO26s in both engines, as a check against our earlier session.

| point | height | PyTorch | TensorRT |
|---|---|---|---|
| A | 640 or more | 11.3 ms | 7.75 ms |
| B | 768 or more | 18.1 ms | 11.4 ms |

**How to run:** *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*, and accept the Google Drive
request (results are saved in `avrh_convnet_gate1/`, so nothing is lost if Colab stops). To continue after a stop,
*Run all* again: finished parts are skipped. Set `SAVE_TO_DRIVE = False` to run without Drive.

The TensorRT part takes about 4 minutes per case, so the total depends on how many cases pass PyTorch.
"""),
    code(f"""
SESSION = "conv-s1"
QUICK = False          # True: short check with 2 networks, not results
SAVE_TO_DRIVE = True
BRANCH = "{BRANCH}"
"""),
    code("""
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:", gpu)
assert gpu and "T4" in gpu, "Switch the runtime to a T4 GPU (Runtime -> Change runtime type)."
!nvidia-smi --query-gpu=driver_version,clocks.max.sm,power.limit,temperature.gpu --format=csv
name = "avrh_convnet_gate1" + ("_quick" if QUICK else "")
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/" + name
else:
    OUT = "/content/" + name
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
pip install -q --no-deps ultralytics==8.4.251 2>&1 | grep -iE "^error" || true
pip install -q --extra-index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.13.3.9 tensorrt-cu12-bindings==10.13.3.9 tensorrt-cu12==10.13.3.9 2>&1 | grep -iE "^error" || true
python - <<'PY'
import torch, onnx, tensorrt, timm, ultralytics
print("torch", torch.__version__, "| tensorrt", tensorrt.__version__, "| onnx", onnx.__version__, "| timm", timm.__version__)
assert torch.cuda.is_available(), "an install replaced torch: Runtime -> Disconnect and delete runtime, then run again"
PY
python -m pytest -q tests/test_convseg.py tests/test_envelope_latency.py
"""),
    code("""
# One process per network and engine: a crash loses that part only, and the next Run all tries it again.
import os, subprocess, sys, time
os.chdir("/content/avrh")
sys.path[:0] = ["/content/avrh", "/content/avrh/src"]
from scripts.envelope_latency import conv_parts
env = {**os.environ, "YOLO_OFFLINE": "false", "YOLO_AUTOINSTALL": "false", "PYTHONUNBUFFERED": "1"}
t_all, failed = time.time(), []
os.makedirs(f"{OUT}/logs", exist_ok=True)

def run(part, level, sizes=None):
    tag = f"{level}/{part}"
    if os.path.exists(f"{OUT}/{SESSION}/{tag}.json"):
        print(f"{tag}: already done"); return
    print(f"{tag}  ({(time.time() - t_all) / 60:.0f} min so far)")
    cmd = [sys.executable, "-m", "scripts.envelope_latency", "--session", f"{SESSION}/{level}", "--parts", part,
           "--levels", level, "--out", OUT, "--engine-dir", f"{OUT}/engines", "--strict-t4"]
    cmd += (["--sizes", sizes] if sizes else []) + (["--quick"] if QUICK else [])
    with open(f"{OUT}/logs/{SESSION}_{level}_{part}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            log.write(line)
            if line.startswith("  "): print(line, end="")
    if proc.wait() != 0:
        failed.append(tag); print(f"   {tag} FAILED, see the log in {OUT}/logs")

def gate(*args):
    r = subprocess.run([sys.executable, "-m", "scripts.convnet_gate1", f"{OUT}/{SESSION}", *args],
                       capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[-1500:])
    return r.stdout

nets = ["conv_U_hgnetv2_b2_128", "conv_W1_hgnetv2_b2_128"] if QUICK else conv_parts()
for part in nets:
    run(part, "torch")
run("yolo26s_sem", "torch", "0.75,1.0")
print("\\n" + gate())
"""),
    code("""
# TensorRT, only where PyTorch is within 3% of a bar or better
run("yolo26s_sem", "trt", "0.75,1.0")
for width in ("128", "96"):  # 96 only where 128 does not already pass
    todo = [line.split() for line in gate("--survivors", "--width", width).splitlines()]
    print(f"\\ndecoder width {width}: {sum(len(s.split(',')) for _, s in todo)} cases to build, about 4 minutes each")
    for part, sizes in todo:
        run(part, "trt", sizes)
print("\\nFAILED, run this cell again: " + ", ".join(failed) if failed else f"\\nSESSION COMPLETE: {SESSION}")
print("\\n" + gate())
"""),
    code("""
# One zip with all results to send back
import shutil
from pathlib import Path
R = Path("/content/convnet_results"); shutil.rmtree(R, ignore_errors=True)
shutil.copytree(f"{OUT}/{SESSION}", R / SESSION); shutil.copytree(f"{OUT}/logs", R / "logs")
z = shutil.make_archive("/content/convnet_gate1_results", "zip", R)
shutil.copy(z, OUT)
from google.colab import files
files.download(z)
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
