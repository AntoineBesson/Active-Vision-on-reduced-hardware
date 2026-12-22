#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
# Envelope baselines on official val, FP32 (plan section 8, criterion 2). Baselines only: none of our models.
#   sbatch --export=ALL,REPO=$HOME/avrh-ws6,GROUP=a,ONLY=pidnet_s+bisenetv2 scripts/cluster/baseline_curves.sh
# ONLY is joined with "+" (sbatch splits --export on commas). Each GROUP writes its own folder, so jobs can run
# at the same time. SMOKE=1: every model in ONLY builds and predicts on one synthetic frame, no val read.
set -euo pipefail
: "${ONLY:?}" "${GROUP:?}" "${OUT:=$HOME/avrh_results/warp_seg/baselines}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-base-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
cd "${REPO:?}"
git log --oneline -1
if [[ -n "${SMOKE:-}" ]]; then
    python - "$ONLY" <<'PY'
import json, sys, traceback
sys.path[:0] = [".", "src"]
import torch
from scripts.baseline_val_curves import BUILDERS, SCALES
bad = 0
for e in json.load(open("configs/envelope_baselines.json"))["models"]:
    if e["name"] not in sys.argv[1].split("+"):
        continue
    try:
        make, info = BUILDERS[e["kind"]](e, "cuda")
        with torch.no_grad():
            out = [tuple(make(s)(torch.rand(1, 3, 1024, 2048, device="cuda")).shape) for s in SCALES]
        assert set(out) == {(1024, 2048)}, out
        print("SMOKE_OK", e["name"], info.get("params"), info.get("weights", ""), flush=True)
    except Exception as err:
        bad += 1
        print("SMOKE_BAD", e["name"], type(err).__name__, str(err)[:500], flush=True)
        traceback.print_exc(limit=-3)
    torch.cuda.empty_cache()
sys.exit(bad > 0)
PY
    echo JOB_OK
    exit 0
fi
CS=/tmp/avrh_val_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT TERM INT
mkdir -p "$CS"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$HOME/avrh_data/cityscapes_val.zip" "$CS"
python -m scripts.baseline_val_curves run --models configs/envelope_baselines.json --cityscapes "$CS" \
    --out "$OUT/$GROUP" --only "${ONLY//+/,}" ${EXTRA:-}
echo JOB_OK
