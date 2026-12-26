#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# Extra Cityscapes images: fetch, label, index (results/warp_seg/TRIES.md, "X1"). Submit in this order; STEP=fetch waits
# for the login (trainextra_login.sh, by the account's owner), and for a new one if the site closes the session.
# With afterok a failed step never starts the next one.
#   S="sbatch --parsable --kill-on-invalid-dep=yes --output=$HOME/avrh_jobs/%x_%j.out"; J=scripts/cluster/trainextra.sh
#   F=$($S --job-name=xt-fetch --partition=CPU --time=12:00:00 --cpus-per-task=2 --mem=6G --export=ALL,REPO=$PWD,STEP=fetch $J)
#   for i in 0 1 2; do $S --job-name=xt-label$i --partition=P100 --gres=gpu:1 --time=08:00:00 \
#       --dependency=afterok:$F --export=ALL,REPO=$PWD,STEP=label,SHARD=$i/3 $J; done          # -> L0 L1 L2
#   $S --job-name=xt-index --partition=CPU --time=01:00:00 --dependency=afterok:$L0:$L1:$L2 \
#       --export=ALL,REPO=$PWD,STEP=index $J
# Every step is resumable: submit it again.
set -euo pipefail
: "${STEP:?}" "${REPO:?}" "${DATA:=$HOME/avrh_data/trainextra}" "${TEACHER_DIR:=$HOME/avrh_data/weights/teacher}"
module purge
module load python/3.12.3
unset PYTHONPATH
if [[ "$STEP" == fetch ]]; then source ~/avrh-venv/bin/activate; else source ~/avrh-teacher-venv/bin/activate; fi
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$REPO"
git log --oneline -1
case "$STEP" in
    fetch) python -m scripts.get_trainextra fetch --out "$DATA" --wait-hours 12 ;;
    label) if [[ "${SHARD:?}" == 0/* ]]; then  # how good these labels are on real frames, for the log
               python -m scripts.pseudo_label check --teacher "$TEACHER_DIR" --train-zip "$HOME/avrh_data/cityscapes_train.zip"
           fi
           python -m scripts.pseudo_label run --data "$DATA" --teacher "$TEACHER_DIR" \
               --train-zip "$HOME/avrh_data/cityscapes_train.zip" --shard "${SHARD:?}" ;;
    index) python -m scripts.pseudo_label finalize --data "$DATA" --teacher "$TEACHER_DIR" ;;
    *) echo "unknown STEP $STEP"; exit 2 ;;
esac
echo JOB_OK
