#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Smoke test of scripts/envelope_latency.py before a Colab session (not a T4: the times mean nothing).
#   sbatch --export=ALL,REPO=$HOME/avrh-ws11,PARTS=pidnet_s+ours_U,LEVELS=torch+trt scripts/cluster/envelope_smoke.sh
set -uo pipefail
: "${PARTS:?}" "${LEVELS:=torch}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-base-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false
cd "${REPO:?}"
git log --oneline -1
W=/tmp/avrh_env_$SLURM_JOB_ID; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT TERM INT
cp ~/avrh_data/weights/yolo26*-sem.pt . 2>/dev/null   # YOLO() looks in the working folder first
bad=0
for p in ${PARTS//+/ }; do
    timeout 900 python -m scripts.envelope_latency --session "$SLURM_JOB_ID" --parts "$p" --levels "${LEVELS//+/,}" \
        --quick --out ~/avrh_results/warp_seg/envelope_smoke --engine-dir "$W/engines" --work "$W" || { echo "PART_BAD $p"; bad=1; }
done
echo "JOB_END bad=$bad"
