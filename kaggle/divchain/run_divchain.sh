#!/bin/bash
# Disagreement-trained curriculum chain (LibriBrain portfolio study), then resume the paused tichubot MMD run.
cd /home/agent/libribrain2026/
mkdir -p runs/divc runs/divc1 runs/divc2
PY=$HOME/envs/libribrain/bin/python
echo "$(date -u) start phase-1 chain" >> runs/divc/chain.log
$HOME/llm/gpu-run --name libribrain-divchain --mib 8000 -- $PY -m lb.kernel_main configs/server_divc1.json > runs/divc1/stdout.txt 2>&1
echo "$(date -u) phase-1 chain exit $?" >> runs/divc/chain.log
$HOME/llm/gpu-run --name libribrain-divchain --mib 8000 -- $PY -m lb.kernel_main configs/server_divc2.json > runs/divc2/stdout.txt 2>&1
echo "$(date -u) phase-2 chain exit $?" >> runs/divc/chain.log
echo "DIVCHAIN_DONE $(date -u)" >> runs/divc/chain.log
cd $HOME/mmd_runs && setsid nohup ./launch.sh > launch_resume.log 2>&1 < /dev/null &
echo "$(date -u) tichubot MMD resume launched" >> /home/agent/libribrain2026/runs/divc/chain.log
