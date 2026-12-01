#!/usr/bin/env bash
# Usage: launch_when_free.sh <blocking-slug> [<blocking-slug> ...] -- <bundle-slug>:<expected_min>:<purpose> ...
# Waits until none of the blocking kernels is RUNNING/QUEUED (checked every 60 s, max 3 h), then pushes
# each bundle (kaggle/bundles/<bundle-slug>) on a T4, registers it in kaggle/runs.json, and exits.
# Env: ANY=1 -> proceed as soon as ANY blocking kernel is free (default: all); TIMEOUT=<s> kernel timeout.
set -u
ROOT=/home/rumo/Work/python/competitions/libribrain2026
KAGGLE=/home/rumo/Work/python/rl_env/bin/kaggle
PY=$ROOT/.venv/bin/python
blocking=()
while [[ $# -gt 0 && "$1" != "--" ]]; do blocking+=("$1"); shift; done
shift
for ((i = 0; i < 180; i++)); do
  busy=0; nfree=0
  for b in "${blocking[@]}"; do
    st="$("$KAGGLE" kernels status "$b" 2>&1 | grep -v outdated | tail -1)"
    if grep -qE "RUNNING|QUEUED" <<< "$st"; then busy=1; else nfree=$((nfree + 1)); fi
  done
  if [[ "${ANY:-0}" == 1 && $nfree -gt 0 ]]; then busy=0; fi
  echo "$(date +%H:%M:%S) busy=$busy"
  if [[ $busy == 0 ]]; then
    for spec in "$@"; do
      slug="${spec%%:*}"; rest="${spec#*:}"; mins="${rest%%:*}"; purpose="${rest#*:}"
      out="$(cd "$ROOT/kaggle/bundles/$slug" && "$KAGGLE" kernels push -p . --accelerator NvidiaTeslaT4 --timeout "${TIMEOUT:-21600}" 2>&1 | tail -1)"
      echo "PUSH $slug: $out"
      if grep -q "successfully pushed" <<< "$out"; then
        "$PY" "$ROOT/kaggle/status.py" add "rumoschilling/$slug" "$ROOT/kaggle_runs/${slug#libribrain-}" "$purpose" "$mins"
      fi
    done
    exit 0
  fi
  sleep 60
done
echo "TIMEOUT: blocking kernels still running after 3 h"
exit 1
