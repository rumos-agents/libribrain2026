#!/usr/bin/env bash
# Fired by a systemd user timer at the Kaggle quota reset. Pushes the given bundles (T4, 7 h timeout),
# registers them in kaggle/runs.json, logs to kaggle/push_at_reset.log. Retries each push up to 5x (1 min apart).
ROOT=/home/rumo/Work/python/competitions/libribrain2026
KAGGLE=/home/rumo/Work/python/rl_env/bin/kaggle
LOG=$ROOT/kaggle/push_at_reset.log
echo "$(date) start; quota: $($KAGGLE quota 2>&1 | sed -n 3p)" >> "$LOG"
for slug in "$@"; do
  for try in 1 2 3 4 5; do
    out="$(cd "$ROOT/kaggle/bundles/$slug" && "$KAGGLE" kernels push -p . --accelerator NvidiaTeslaT4 --timeout 25200 2>&1 | tail -1)"
    echo "$(date) PUSH $slug try $try: $out" >> "$LOG"
    if grep -q "successfully pushed" <<< "$out"; then
      "$ROOT/.venv/bin/python" "$ROOT/kaggle/status.py" add "rumoschilling/$slug" "$ROOT/kaggle_runs/${slug#libribrain-}" "LONG run pushed at quota reset" 420 >> "$LOG" 2>&1
      break
    fi
    sleep 60
  done
done
echo "$(date) done" >> "$LOG"
