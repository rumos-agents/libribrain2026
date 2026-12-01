#!/usr/bin/env bash
# Usage: wait_fetch.sh <kernel-slug> <dest-dir> [max-minutes]
# Polls kaggle kernel status until a terminal state (seen twice in a row, status can be stale),
# then downloads outputs + log into <dest-dir>.
set -u
KAGGLE=/home/rumo/Work/python/rl_env/bin/kaggle
SLUG="$1"; DEST="$2"; MAXMIN="${3:-60}"
mkdir -p "$DEST"
prev=""
for ((i = 0; i < MAXMIN * 2; i++)); do
  st="$("$KAGGLE" kernels status "$SLUG" 2>&1 | grep -v outdated | tail -1)"
  echo "$(date +%H:%M:%S) $st"
  term=""
  case "$st" in
    *COMPLETE*|*complete*) term=complete ;;
    *ERROR*|*error*|*CANCEL*|*cancel*) term=error ;;
  esac
  if [[ -n "$term" && "$term" == "$prev" ]]; then
    "$KAGGLE" kernels output "$SLUG" -p "$DEST" --force > "$DEST/fetch.txt" 2>&1
    echo "FETCHED $term -> $DEST"
    exit 0
  fi
  prev="$term"
  sleep 30
done
echo "TIMEOUT waiting for $SLUG"
exit 1
