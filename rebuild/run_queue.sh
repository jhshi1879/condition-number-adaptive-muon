#!/usr/bin/env bash
# Runs the named 124M runs of rebuild/train_rebuilt.py one after another on one GPU.
# Usage (repo root, FineWeb shards in data/fineweb10B/): bash rebuild/run_queue.sh NAME:ARGS ...
# Each NAME writes rebuild/results/gpu/NAME.stdout and logs/NAME.txt (+ logs/NAME/alpha_kappa.jsonl);
# a finished run leaves NAME.done and is skipped if the queue is started again.
set -uo pipefail
OUT=rebuild/results/gpu
mkdir -p "$OUT" logs
SHORT="--num-iterations 500 --warmdown-iters 150 --val-loss-every 125"
for spec in "$@"; do
  name=${spec%%:*}; args=${spec#*:}
  if [ -f "$OUT/$name.done" ]; then echo "skip $name"; continue; fi
  echo "=== $name: $args ($(date -u +%FT%TZ))"
  # shellcheck disable=SC2086
  if torchrun --standalone --nproc_per_node=1 rebuild/train_rebuilt.py $SHORT --run-name "$name" $args \
      > "$OUT/$name.stdout" 2>&1; then
    touch "$OUT/$name.done"
  else
    echo "FAILED $name"
  fi
done
echo "queue done $(date -u +%FT%TZ)"
