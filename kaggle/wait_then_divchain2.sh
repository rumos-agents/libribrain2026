#!/bin/bash
# Waits until the nonlinear_wo round 2 is COMPLETE (its own definition:
# "PIPELINE2 DONE" in pipeline2.log and 18 + 18 result JSONs) and no GPU job is running; then generates the corrected
# chain configs and runs it. Does NOT resume tichubot (it was stopped by someone else). Log: runs/divd/wait.log
cd /home/agent/libribrain2026
mkdir -p runs/divd runs/divd1 runs/divd2
L=runs/divd/wait.log
PY=$HOME/envs/libribrain/bin/python
echo "$(date -u) waiter start" >> $L
NW=$HOME/nonlinear_wo
until grep -q "PIPELINE2 DONE" $NW/pipeline2.log 2>/dev/null \
   && [ "$(ls $NW/runs4x/*.json 2>/dev/null | wc -l)" -ge 18 ] \
   && [ "$(ls $NW/runs16x/*.json 2>/dev/null | wc -l)" -ge 18 ]; do sleep 600; done
echo "$(date -u) nonlinear_wo round 2 complete" >> $L
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 300; done
echo "$(date -u) GPU free, generating configs" >> $L
$PY kaggle/make_divchain2.py >> $L 2>&1 || { echo "$(date -u) CONFIG FAILED" >> $L; exit 1; }
$HOME/llm/gpu-run --name libribrain-divchain --mib 8000 -- $PY -m lb.kernel_main configs/server_divd1.json > runs/divd1/stdout.txt 2>&1
echo "$(date -u) phase-1 chain exit $?" >> $L
$HOME/llm/gpu-run --name libribrain-divchain --mib 8000 -- $PY -m lb.kernel_main configs/server_divd2.json > runs/divd2/stdout.txt 2>&1
echo "$(date -u) phase-2 chain exit $?" >> $L
echo "DIVCHAIN2_DONE $(date -u)" >> $L
