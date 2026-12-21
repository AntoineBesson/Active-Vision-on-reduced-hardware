"""Generate notebooks/envelope_t4_colab.ipynb (every envelope model on a Colab T4, PyTorch and TensorRT).

    python scripts/make_envelope_notebook.py notebooks/envelope_t4_colab.ipynb [branch]
"""

import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}  # noqa: E731
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                  "source": s.strip("\n").splitlines(True)}
BRANCH = sys.argv[2] if len(sys.argv) > 2 else "claude/project-thread-98xpn9"

cells = [
    md("""
# T4 latency of every model: PyTorch and TensorRT

Times the 25 public baselines (5 input sizes each) and our U / W1 / W2 (5 heights) on a Tesla T4, batch 1,
FP16, from a 1024x2048 frame on the GPU to 1024x2048 labels. No dataset and no token needed.

**How to run**

1. *Runtime -> Change runtime type -> T4 GPU*, then *Runtime -> Run all*, and accept the Google Drive request.
2. The first session takes about 8-9 hours: TensorRT optimises every model and size once (about 4 minutes each).
   If Colab stops, open the notebook again with the **same** `SESSION` and *Run all*: finished models are skipped.
   `QUICK = True` runs a short check on 6 models instead (not results).
3. When it prints `SESSION COMPLETE`, use *Runtime -> Disconnect and delete runtime*, set `SESSION = "env-s2"`,
   run again, then the same with `env-s3`. Later sessions reuse the TensorRT engines saved in Drive when Colab
   gives the same driver, so they are much shorter than the first.

Results are saved in Drive, in `avrh_envelope_t4/`.
"""),
    code(f"""
SESSION = "env-s1"   # then "env-s2" and "env-s3", each in a new Colab session
QUICK = False        # True: short check (6 models, 2 sizes, few iterations; not results)
PARTS = "pidnet_s,sctnet_b_seg50,yolo26n_sem,efficientvit_seg_b0,ours_U,ours_W2" if QUICK else (
    # every model, the ones that decide first
    "yolo26n_sem,ours_U,ours_W2,yolo26s_sem,yolo26m_sem,sctnet_b_seg50,pidnet_s,ours_W1,efficientvit_seg_b2,dfine_s,"
    "segformer_b2,efficientvit_seg_b1,efficientvit_seg_b0,dfine_n,ddrnet23,ddrnet23_slim,sctnet_s_seg50,pidnet_l,"
    "pidnet_m,gcnet_m,gcnet_s,rdrnet_s_simple,bisenetv2,segformer_b0,eomt_dinov3_vits16,sctnet_b_seg75,"
    "sctnet_b_seg100,sctnet_s_seg75")
BRANCH = "{BRANCH}"
"""),
    code("""
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:", gpu)
assert gpu and "T4" in gpu, "Switch the runtime to a T4 GPU (Runtime -> Change runtime type)."
!nvidia-smi --query-gpu=driver_version,clocks.max.sm,power.limit,temperature.gpu --format=csv
from google.colab import drive
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/avrh_envelope_t4" + ("_quick" if QUICK else "")
!mkdir -p "$OUT"
"""),
    code("""
%%bash -s "$BRANCH"
set -e
rm -rf /content/avrh /content/ext && mkdir -p /content/ext && cd /content
git clone -q --depth 1 -b "$1" https://github.com/AntoineBesson/Active-Vision-on-reduced-hardware.git avrh
git -C avrh log --oneline -1
# the baselines' own model code, pinned to the commits their accuracy was measured with
get() { git init -q "ext/$1" && git -C "ext/$1" fetch -q --depth 1 "$2" "$3" && git -C "ext/$1" checkout -q FETCH_HEAD; }
get GCNet https://github.com/gyyang23/GCNet.git __GCNET__
get SCTNet https://github.com/xzz777/SCTNet.git __SCTNET__
get efficientvit https://github.com/mit-han-lab/efficientvit.git de7d7733cc0329f391b33f1f459271562ec27bd5
get sam https://github.com/facebookresearch/segment-anything.git __SAM__
ln -sfn /content/ext/sam/segment_anything /content/ext/efficientvit/segment_anything
"""),
    code("""
%%bash
set -e
cd /content/avrh
pip install -q -e . timm transformers nvidia-ml-py pytest onnx onnxsim omegaconf hydra-core loguru faster-coco-eval lightly-train 2>&1 | grep -iE "^error" || true
pip install -q --no-deps dfine-seg==0.9.2 ultralytics==8.4.251 2>&1 | grep -iE "^error" || true
pip install -q --extra-index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.13.3.9 tensorrt-cu12-bindings==10.13.3.9 tensorrt-cu12==10.13.3.9 2>&1 | grep -iE "^error" || true
python - <<'PY'
import torch, onnx, tensorrt, timm, dfine_seg, ultralytics, lightly_train, transformers
print("torch", torch.__version__, "| tensorrt", tensorrt.__version__, "| onnx", onnx.__version__)
assert torch.cuda.is_available(), "an install replaced torch: Runtime -> Disconnect and delete runtime, then run again"
PY
python -m pytest -q tests/test_envelope_latency.py
"""),
    code("""
# One process per model: a crash loses that model only, and the next Run all tries it again.
import os, subprocess, sys, time
os.chdir("/content/avrh")
env = {**os.environ, "YOLO_OFFLINE": "false", "YOLO_AUTOINSTALL": "false", "PYTHONUNBUFFERED": "1"}
names = subprocess.run([sys.executable, "-m", "scripts.envelope_latency", "--list"], capture_output=True, text=True,
                       check=True).stdout.split()
todo = names if PARTS == "all" else PARTS.split(",")
failed, t_all = [], time.time()
for i, part in enumerate(todo, 1):
    if os.path.exists(f"{OUT}/{SESSION}/{part}.json"):
        print(f"[{i}/{len(todo)}] {part}: already done"); continue
    print(f"[{i}/{len(todo)}] {part}  ({(time.time() - t_all) / 60:.0f} min so far)")
    cmd = [sys.executable, "-m", "scripts.envelope_latency", "--session", SESSION, "--parts", part, "--out", OUT,
           "--ext", "/content/ext", "--strict-t4"] + (["--quick"] if QUICK else [])
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    with open(f"{OUT}/logs/{SESSION}_{part}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            log.write(line)
            if line.startswith("  "): print(line, end="")
    if proc.wait() != 0:
        failed.append(part); print(f"   {part} FAILED, see {OUT}/logs/{SESSION}_{part}.log")
missing = [p for p in todo if not os.path.exists(f"{OUT}/{SESSION}/{p}.json")]
print(f"\\nSESSION COMPLETE: {SESSION}" if not missing else f"\\nNOT COMPLETE, run this cell again. Missing: {missing}")
"""),
    code("""
# The table over every session done so far, and one zip with all results to send back
import shutil
from pathlib import Path
R = Path("/content/envelope_results"); shutil.rmtree(R, ignore_errors=True); R.mkdir()
for f in [*Path(OUT).glob("env-s*/*.json"), *Path(OUT).glob("logs/*.log")]:
    (R / f.parent.name).mkdir(exist_ok=True); shutil.copy(f, R / f.parent.name / f.name)
!python -m scripts.envelope_latency --report /content/envelope_results
z = shutil.make_archive("/content/envelope_results", "zip", R)
shutil.copy(z, OUT)
from google.colab import files
files.download(z)
"""),
]
pins = {"__GCNET__": "GCNet", "__SCTNET__": "SCTNet", "__SAM__": "sam"}
PINS = json.loads(open("configs/envelope_code_pins.json", encoding="utf-8").read())
for c in cells:
    c["source"] = [line if not any(k in line for k in pins) else
                   line.replace(next(k for k in pins if k in line), PINS[pins[next(k for k in pins if k in line)]])
                   for line in c["source"]]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
