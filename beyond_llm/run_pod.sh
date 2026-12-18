#!/usr/bin/env bash
# Runs beyond_llm sweeps one after another on one GPU pod, then the analysis.
# Usage (repo root): bash beyond_llm/run_pod.sh OUT "cifar10" "finetune --opt dataset=cub" ...
# Each spec's console output goes to OUT/logs/<spec>.log. Finished trials are skipped on a rerun.
# OUT/DONE is written at the end.
set -uo pipefail
OUT=$1; shift
mkdir -p "$OUT/logs"
for spec in "$@"; do
  name=$(echo "$spec" | tr -c 'A-Za-z0-9_\n-' '_')
  echo "=== $spec ($(date -u +%FT%TZ))"
  # shellcheck disable=SC2086
  if ! python -m beyond_llm.sweep --out "$OUT" --task $spec >> "$OUT/logs/$name.log" 2>&1; then
    echo "FAILED $spec (see $OUT/logs/$name.log)"
  fi
done
python -m beyond_llm.analyze --out "$OUT" > "$OUT/logs/analyze.log" 2>&1 || echo "analysis FAILED"
date -u +%FT%TZ > "$OUT/DONE"
