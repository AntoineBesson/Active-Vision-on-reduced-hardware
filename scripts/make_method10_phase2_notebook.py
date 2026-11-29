"""Generate notebooks/method10_phase2_timing_colab.ipynb (Method 10 Phase 2: streamed T4 timing, 3 sessions).

    python scripts/make_method10_phase2_notebook.py notebooks/method10_phase2_timing_colab.ipynb
"""

import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

cells = [
    md("""
# Method 10, Phase 2: streamed T4 timing of the finalists (3 sessions, ~5 min each)

Spec: `docs/superpowers/specs/2026-11-23-method10-slow-branch-reuse-design.md` (Phase 2).

Gate 1 passed for PIDNet-S at scale 0.5 with a key frame every 2 or 3 frames. This notebook
prices those two schedules on **real streamed frames in their real order**: one call takes K
different 1024 x 2048 frames, runs the key frame (full model, keeps the slow-branch tensors), then
K-1 fresh frames reading them, each frame to its own full-resolution argmax. Per-frame mean =
call time / K. In the same interleaved rounds: both models' full frame at the 11 envelope scales,
and the key / fresh passes alone (fp16, CUDA graphs, random weights, no dataset).

**Runtime → Change runtime type → T4 GPU**, then *Runtime → Run all*. Do **3 sessions**:
`SESSION = "s1"`, then `"s2"`, `"s3"`, with *Runtime → Disconnect and delete runtime* in
between (a new machine each time). Results go to `MyDrive/avrh/method10/`; the last cell
summarises every session found there and prints it for pasting back.
"""),
    code("""
SESSION = "s1"        # s1, s2, s3: one per separate Colab session
BRANCH = "claude/project-thread-pbd01q"
DRIVE = "/content/drive/MyDrive/avrh"
STREAM = "pidnet_s:0.5:2,pidnet_s:0.5:3"
"""),
    code("""
!nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,temperature.gpu --format=csv
import torch
name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("torch", torch.__version__, "| GPU:", name)
assert name and "T4" in name, "Switch the runtime to a T4 GPU (Runtime -> Change runtime type)."
"""),
    code("""
import os, shutil
from google.colab import drive
drive.mount("/content/drive")
OUT = f"{DRIVE}/method10"
os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(f"{OUT}/phase2_{SESSION}.json"), f"phase2_{SESSION}.json is already on Drive: set SESSION to the next one"
"""),
    code("""
!rm -rf /content/avrh && git clone -q --depth 1 -b $BRANCH https://github.com/AntoineBesson/Active-Vision-on-reduced-hardware.git /content/avrh
%cd /content/avrh
!git log --oneline -1
!pip install -q -e . nvidia-ml-py
!python -m pytest -q tests/test_method10_split.py tests/test_method10_cli.py
"""),
    md("""
## 1. Timing (this session)
"""),
    code("""
import subprocess, sys
def run(cmd, log):
    with open(log, "a") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        while chunk := proc.stdout.read(200):
            f.write(chunk)
            print(chunk, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"{cmd[3:5]} failed (exit {proc.returncode}); full log: {log}")

run([sys.executable, "-u", "-m", "scripts.method10", "gate0", "--session", SESSION, "--scales", "0.5",
     "--stream", STREAM, "--prefix", "phase2", "--out", "/content/method10"], f"/content/method10_phase2_{SESSION}.log")
shutil.copy(f"/content/method10/phase2_{SESSION}.json", OUT)
print("saved", f"{OUT}/phase2_{SESSION}.json")
"""),
    md("""
## 2. Summary over every session on Drive
"""),
    code("""
run([sys.executable, "-u", "-m", "scripts.method10", "phase2", "--timing", f"{OUT}/phase2_*.json",
     "--out", f"{OUT}/phase2_report.json"], "/content/method10_phase2_report.log")
print("sessions on Drive:", sorted(p for p in os.listdir(OUT) if p.startswith("phase2_s")))
"""),
    md("""
The cell below prints this session's file and the summary compressed (gzip + base64) between
markers, to paste back into the thread (or attach the files from `MyDrive/avrh/method10/`).
"""),
    code("""
import base64, gzip
for path in (f"{OUT}/phase2_report.json", f"{OUT}/phase2_{SESSION}.json"):
    raw = open(path, "rb").read()
    b64 = base64.b64encode(gzip.compress(raw, 9)).decode()
    tag = os.path.basename(path).replace(".json", "").upper()
    print(f"METHOD10_{tag}_BEGIN"); print(b64); print(f"METHOD10_{tag}_END")
    print(len(raw), "bytes ->", len(b64), "chars")
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, indent=1) + "\n")
