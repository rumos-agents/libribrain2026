#!/bin/bash
# Real d'Ascoli run on rumo-server: all sub-0 runs (Sherlock1 ses-11 r2 val, ses-12 r2 test), 1 subject slot,
# original recipe (TRUNC_AUG off), training guard 9 h.
# Shares the GPU with other jobs (user-approved): refuses only if
#   - another d'Ascoli run.py is running, or
#   - a previous run in $OUTD finished with status=ok, or
#   - the GPU has < 6.0 GB free (d'Ascoli: peak 5.32 GB allocated at batch 128 + CUDA context;
#     expandable segments keep the reserved pool close to the allocated peak).
# Reuses the downloaded data (libribrain100/), the HF cache and the preprocessed-MEG/T5/events caches
# (temp/runs/cache); only the code dir and the per-run results folder (checkpoints) are reset.
D=$HOME/dascoli
OUTD=$D/out_all_sub0
if ps -eo args | grep -q '^[^ ]*python[^ ]* .*[d]ascoli/run\.py'; then
  echo "another d'Ascoli run.py is running, not launching"; exit 1
fi
if grep -aq "REF_DONE .*status=ok" "$OUTD/ref_log.txt" 2>/dev/null; then
  echo "$OUTD already finished with status=ok, not launching"; exit 1
fi
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${FREE:-0}" -lt 6000 ]; then echo "GPU has only ${FREE} MiB free (< 6000), not launching"; exit 1; fi
if [ -d "$OUTD" ]; then mv "$OUTD" "$OUTD.prev-$(date +%Y%m%dT%H%M%S)"; fi   # keep the failed attempt's log
rm -rf "$D/temp/dascoli" "$D/temp/runs/results"   # code is re-extracted; no resume from old checkpoints
mkdir -p "$OUTD" "$D/temp"
cd "$D"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HOME=$D/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DASCOLI_SKIP_PIP=1 DASCOLI_TEMP=$D/temp DASCOLI_OUT=$OUTD DASCOLI_LB100_PATH=$D/libribrain100
export DASCOLI_ALL_SUB0=1 DASCOLI_N_SUBJECTS=1 DASCOLI_MAX_TRAIN_HOURS=9 DASCOLI_TRUNC_AUG=0
setsid nohup $HOME/envs/dascoli/bin/python -W ignore::DeprecationWarning $D/run.py > "$OUTD/run.log" 2>&1 < /dev/null &
echo "launched pid $! (GPU free before launch: ${FREE} MiB)"
