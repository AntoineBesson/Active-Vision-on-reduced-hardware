#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# scripts/second_look.py on one finished run (inference only, dev cities only, any GPU):
#   sbatch --job-name=ws_look --output=$HOME/avrh_jobs/%x_%j.out --export=ALL,REPO=$HOME/avrh-wsNN,NAME=X2 \
#       scripts/cluster/second_look.sh
# Writes ~/avrh_results/warp_seg/runs/<NAME>/second_look.json. cityscapes_train.zip holds no val image.
set -euo pipefail
: "${NAME:?}" "${REPO:?}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
CS=/tmp/avrh_look_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT TERM INT
mkdir -p "$CS/cs"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$HOME/avrh_data/cityscapes_train.zip" "$CS/cs"
cd "$REPO"
git log --oneline -1
nvidia-smi --query-gpu=name --format=csv,noheader
python -m pytest -q tests/test_second_look.py
RUN=$HOME/avrh_results/warp_seg/runs/$NAME
python -m scripts.second_look --run-dir "$RUN" --cityscapes "$CS/cs" --out "$RUN/second_look.json" \
    --workers "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA:-}
echo JOB_OK
