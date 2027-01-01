#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
# scripts/diagnose_run.py on finished runs (inference only, any GPU). RUNS = "name=heights" pairs, spaces between:
#   sbatch --job-name=ws_diag --output=$HOME/avrh_jobs/%x_%j.out \
#       --export=ALL,REPO=$HOME/avrh-ws18,RUNS="C1=640:896 U-Distill=512" scripts/cluster/diagnose_run.sh
# WEIGHTS=weights_ema.pt: the averaged weights of an --ema run (writes diagnosis_ema.json)
set -euo pipefail
: "${RUNS:?}" "${REPO:?}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
CS=/tmp/avrh_diag_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT TERM INT
mkdir -p "$CS/cs"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$HOME/avrh_data/cityscapes_train.zip" "$CS/cs"
cd "$REPO"
git log --oneline -1
nvidia-smi --query-gpu=name --format=csv,noheader
for pair in $RUNS; do
    heights="${pair#*=}"
    python -m scripts.diagnose_run --run-dir "$HOME/avrh_results/warp_seg/runs/${pair%%=*}" --cityscapes "$CS/cs" \
        --heights "${heights//:/,}" --workers "${SLURM_CPUS_PER_TASK:-4}" --weights "${WEIGHTS:-weights.pt}"
done
echo JOB_OK
