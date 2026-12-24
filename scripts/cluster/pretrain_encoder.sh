#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=36:00:00
# Copy DINOv3 into our encoder on one 3090 (scripts/pretrain_encoder.py). Resumable per epoch: submit again.
#   sbatch --job-name=ws_pre --output=$HOME/avrh_jobs/%x_%j.out \
#       --export=ALL,REPO=$HOME/avrh-ws20,NAME=P1 scripts/cluster/pretrain_encoder.sh
# DATA = folder made by `pretrain_encoder pack` (copied to local /tmp). EXTRA = more `train` arguments; smoke:
#   NAME=P1_smoke EXTRA="--max-steps 600 --epochs 1", which reports images/s, the share of time waiting for data and
#   the memory. Give the smoke its own NAME: it writes encoder_e001.pt and log.jsonl into its run folder.
set -euo pipefail
: "${NAME:?}" "${REPO:?}" "${DATA:=$HOME/avrh_data/pretrain288}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TMPD=/tmp/avrh_pre_$SLURM_JOB_ID
trap 'rm -rf "$TMPD"' EXIT TERM INT
mkdir -p "$TMPD"
df -h /tmp | tail -1
cp -r "$DATA" "$TMPD/data"
cd "$REPO"
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q tests/test_pretrain.py
python -m scripts.pretrain_encoder train --data "$TMPD/data" --run-dir "$HOME/avrh_results/warp_seg/pretrain/$NAME" \
    --workers "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA:-}
echo JOB_OK
