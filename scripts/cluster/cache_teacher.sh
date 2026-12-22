#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Teacher cache (plan Task 6), inference only. One shard per job, then `finalize` in the last one:
#   sbatch --job-name=ws_teacher --output=$HOME/avrh_jobs/%x_%j.out --export=ALL,REPO=$HOME/avrh-ws6,SHARD=0/2 \
#       scripts/cluster/cache_teacher.sh
# ~/avrh-teacher-venv = transformers on top of ~/avrh-venv, so the training environment is never modified.
set -euo pipefail
: "${SHARD:?}" "${OUT:=$HOME/avrh_data/teacher_m2f_swinl_top4}" "${TEACHER_DIR:=$HOME/avrh_data/weights/teacher}"
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-teacher-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
CS=/tmp/avrh_teacher_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT TERM INT
mkdir -p "$CS"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$HOME/avrh_data/cityscapes_train.zip" "$CS"
cd "${REPO:?}"
git log --oneline -1
python -m scripts.cache_teacher run --cityscapes "$CS" --teacher "$TEACHER_DIR" --out "$OUT" --shard "$SHARD" ${EXTRA:-}
if [[ -n "${FINALIZE:-}" ]]; then
    python -m scripts.cache_teacher finalize --cityscapes "$CS" --teacher "$TEACHER_DIR" --out "$OUT"
fi
echo JOB_OK
