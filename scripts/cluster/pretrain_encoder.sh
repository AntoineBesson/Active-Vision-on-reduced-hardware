#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=36:00:00
# Copy DINOv3 into our encoder on one 3090 (scripts/pretrain_encoder.py), without anyone watching. One job:
#   1. tests, then a 600-step speed test (NAME-speed);
#   2. only if it is under MAX_HOURS for all epochs and under MAX_GIB of GPU memory: the real run, in the same job, so
#      that it does not queue again. Otherwise it stops, with exit code 3;
#   3. when the epoch-10 weights exist: submits the Cityscapes check run C1-P10 (if CHECK_TEACHER is set).
# Resumable per epoch. Submit twice from the gateway, the second one to resume after the 36 h limit:
#   A=$(sbatch --parsable --job-name=ws_pre --output=$HOME/avrh_jobs/%x_%j.out \
#       --export=ALL,REPO=$HOME/avrh-ws23,NAME=P1,CHECK_TEACHER=$HOME/avrh_data/teacher_m2f_swinl_top4 scripts/cluster/pretrain_encoder.sh)
#   sbatch --dependency=afterany:$A <the same>     # ends at once if the first job finished or was refused
# DATA = folder made by `pretrain_encoder pack`, read where it is: /tmp on the 3090 nodes is memory, charged to the job.
set -euo pipefail
: "${NAME:?}" "${REPO:?}" "${DATA:=$HOME/avrh_data/pretrain288}" "${EPOCHS:=50}" "${MAX_HOURS:=60}" "${MAX_GIB:=22}"
: "${CHECK_TEACHER:=}" "${SPEED_STEPS:=600}" "${KEEP_EVERY:=10}" "${POLL:=60}"
if [[ -n "$CHECK_TEACHER" && "${EXTRA:-}" == *--encoder* ]]; then
    echo "CHECK_TEACHER submits C1-P10 with repvgg_a1: leave it unset for another encoder"; exit 3
fi
OUT=$HOME/avrh_results/warp_seg/pretrain
GO=$OUT/$NAME/speed_ok
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
LAST=$(printf "%s/encoder_e%03d.pt" "$OUT/$NAME" "$EPOCHS")
if [[ -f "$LAST" ]]; then echo "already finished: $LAST"; echo JOB_OK; exit 0; fi

train() { # name, then more arguments
    local name=$1; shift
    python -m scripts.pretrain_encoder train --data "$DATA" --run-dir "$OUT/$name" --epochs "$EPOCHS" \
        --keep-every "$KEEP_EVERY" --workers "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA:-} "$@"
}

if [[ ! -f "$GO" ]]; then
    if [[ -d "$OUT/$NAME" ]]; then echo "the speed test was refused or did not end: see $OUT/$NAME-speed"; exit 3; fi
    mkdir -p "$OUT/$NAME"
    python -m pytest -q tests/test_pretrain.py
    train "$NAME-speed" --max-steps "$SPEED_STEPS"
    python - "$OUT/$NAME-speed/log.jsonl" "$DATA/manifest.json" "$EPOCHS" "$MAX_HOURS" "$MAX_GIB" <<'PY' | tee "$OUT/$NAME/speed.txt"
import json, sys
row = json.loads(open(sys.argv[1]).read().splitlines()[-1])
images, epochs = json.load(open(sys.argv[2]))["images"], int(sys.argv[3])
hours = images * epochs / row["images_per_s"] / 3600
ok = hours < float(sys.argv[4]) and row["peak_gib"] < float(sys.argv[5])
print(f"SPEED TEST {'PASS' if ok else 'FAIL'}: {row['images_per_s']:.0f} images/s, data_wait {row['data_wait']:.2f}, "
      f"peak {row['peak_gib']:.2f} GiB, {hours:.1f} h for {epochs} epochs of {images} images")
sys.exit(0 if ok else 3)
PY
    touch "$GO"
fi

if [[ -n "$CHECK_TEACHER" && ! -f "$OUT/$NAME/check_submitted" ]]; then
    W=$OUT/$NAME/encoder_e010.pt
    ( until [[ -f "$W" ]]; do sleep "$POLL"; done
      if id=$(sbatch --parsable --job-name="ws_C1-P10" --output="$HOME/avrh_jobs/%x_%j.out" \
          --export="ALL,NAME=C1-P10,MODE=U,HEIGHTS=512:640:768:896,REPO=$REPO,TEACHER=$CHECK_TEACHER,EXTRA=--encoder repvgg_a1 --dec-ch 128 --encoder-weights $W" \
          "$REPO/scripts/cluster/train_warp_seg.sh"); then
          echo "$id" > "$OUT/$NAME/check_submitted"; echo "C1-P10 submitted: $id"
      else echo "C1-P10 could not be submitted from this node: submit it from the gateway"; fi ) &
    WAITER=$!
fi
train "$NAME"
# the epoch-10 file exists by now: let the check run be submitted before the job ends
[[ -n "${WAITER:-}" ]] && wait "$WAITER"
echo JOB_OK
