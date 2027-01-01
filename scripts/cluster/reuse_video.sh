#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
# scripts/reuse_video.py on one finished run (inference only, dev cities only, any GPU):
#   sbatch --job-name=ws_reuse --output=$HOME/avrh_jobs/%x_%j.out --export=ALL,REPO=$HOME/avrh-wsNN,NAME=X2 \
#       scripts/cluster/reuse_video.sh
# The ~1,200 earlier frames (about 3 GB) go to the node's /tmp only: home has no room for them. They need a Cityscapes login,
# made by the account's owner just before submitting, or within half an hour of the log saying WAITING_FOR_LOGIN:
#   bash $HOME/avrh-wsNN/scripts/cluster/trainextra_login.sh
# Writes ~/avrh_results/warp_seg/runs/<NAME>/reuse_video.json and .npz. Official val is not read.
set -euo pipefail
: "${NAME:?}" "${REPO:?}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
TMP=/tmp/avrh_reuse_$SLURM_JOB_ID
trap 'rm -rf "$TMP"' EXIT TERM INT
mkdir -p "$TMP/cs"
cd "$REPO"
git log --oneline -1
nvidia-smi --query-gpu=name --format=csv,noheader
python -m pytest -q tests/test_reuse_video.py
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$HOME/avrh_data/cityscapes_train.zip" "$TMP/cs"
python -m scripts.reuse_video fetch --cityscapes "$TMP/cs" --out "$TMP/frames"
RUN=$HOME/avrh_results/warp_seg/runs/$NAME
python -m scripts.reuse_video score --run-dir "$RUN" --cityscapes "$TMP/cs" --frames "$TMP/frames" \
    --out "$RUN/reuse_video.json" --workers "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA:-}
echo JOB_OK
