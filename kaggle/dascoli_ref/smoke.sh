#!/bin/bash
# Local CPU smoke test of run.py (memory-capped). Usage: ./smoke.sh [timeout_sec]
cd "$(dirname "$0")"
W=$PWD/smoke_work
rm -rf "$W/out" "$W/temp/dascoli" "$W/temp/runs/results"
mkdir -p "$W/out" "$W/temp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export DASCOLI_SMOKE=1 DASCOLI_SKIP_PIP=${SKIP_PIP:-1} DASCOLI_TEMP="$W/temp" DASCOLI_OUT="$W/out" \
       DASCOLI_LB100_PATH="$W/libribrain100" HF_HOME="$W/hf"
# optional: smaller text model for the smoke test only (t5-large training OOMs at the 8G cap)
[ -n "$SMOKE_TEXT_MODEL" ] && export DASCOLI_SMOKE_TEXT_MODEL="$SMOKE_TEXT_MODEL"
[ -n "$SMOKE_N_SUBJECTS" ] && export DASCOLI_SMOKE_N_SUBJECTS="$SMOKE_N_SUBJECTS"
# local copies of the competition holdout npz files (Kaggle downloads them from HF)
export DASCOLI_HOLDOUT_DIR="${SMOKE_HOLDOUT_DIR:-$(cd ../../data/work/holdout && pwd)}"
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  timeout "${1:-5400}" .venv/bin/python -W ignore::DeprecationWarning run.py
echo "EXIT CODE: $?"
