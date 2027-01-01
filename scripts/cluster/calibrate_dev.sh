#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# scripts/calibrate_dev.py: three retired networks on official val, inference only. Needs Antoine's go (reads val).
#   sbatch --job-name=ws_calib --output=$HOME/avrh_jobs/%x_%j.out --export=ALL,REPO=$HOME/avrh-ws24 \
#       scripts/cluster/calibrate_dev.sh
set -euo pipefail
: "${REPO:?}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
CS=/tmp/avrh_calib_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT TERM INT
mkdir -p "$CS"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$HOME/avrh_data/cityscapes_val.zip" "$CS"
cd "$REPO"
git log --oneline -1
python -m scripts.calibrate_dev --runs "$HOME/avrh_results/warp_seg/runs" --cityscapes "$CS" \
    --out "$HOME/avrh_results/warp_seg/dev_calibration.json"
echo JOB_OK
