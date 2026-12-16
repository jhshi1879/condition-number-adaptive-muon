#!/usr/bin/env bash
# Runs the GPU part of the adaptive-Muon diagnostics on one GPU, in order.
# Usage (from the repo root, with FineWeb shards in data/fineweb10B/):
#   bash diagnostics/run_all.sh 2>&1 | tee diagnostics/results/run_all.log
set -euo pipefail
OUT=diagnostics/results
mkdir -p "$OUT" logs
run() {  # name, script, args...
  local name=$1; shift
  if [ -f "$OUT/$name.done" ]; then echo "skip $name"; return; fi
  echo "=== $name: $* ($(date -u +%FT%TZ))"
  torchrun --standalone --nproc_per_node=1 "$@" > "$OUT/$name.stdout" 2>&1
  touch "$OUT/$name.done"
}
SHORT="--num-iterations 500 --warmdown-iters 150 --val-loss-every 125"
# Smoke test of every diagnostic path (tiny validation set).
SMOKE=${SMOKE:-1}
[ "$SMOKE" = 1 ] && run smoke diagnostics/train_adaptive_diag.py --num-iterations 30 --warmdown-iters 10 \
  --val-loss-every 0 --val-tokens 655360 --save-every 0 --diag-every 5 --svd-diag-every 10 \
  --spectra-steps 20 --run-name smoke
# Experiment 1: does fixed alpha=1 reproduce vanilla Muon? (same 500-step schedule for all)
run exp1_muon train_gpt2.py $SHORT
run exp1_alpha1_recorded diagnostics/train_adaptive_diag.py $SHORT --save-every 0 \
  --fixed-alpha 1 --diag-every 50 --svd-diag-every 250 --run-name exp1_alpha1_recorded
run exp1_alpha1_muoncompat diagnostics/train_adaptive_diag.py $SHORT --save-every 0 \
  --fixed-alpha 1 --muon-compat --diag-every 50 --svd-diag-every 250 --run-name exp1_alpha1_muoncompat
# Experiments 2-4: recorded adaptive optimizer, warmdown matched to Muon (1,800 of 6,200 steps),
# with per-layer kappa-hat/alpha logging and exact-SVD checks.
run exp4_adaptive_wd1800 diagnostics/train_adaptive_diag.py --warmdown-iters 1800 --save-every 0 \
  --diag-every 25 --svd-diag-every 250 --spectra-steps 1,500,1000,2000,3000,4400,6200 \
  --run-name exp4_adaptive_wd1800
# Optional extra (run last, only if budget allows): estimated alpha with Muon's momentum and scale.
if [ "${RUN_EXTRA:-0}" = 1 ]; then
run extra_adaptive_muoncompat diagnostics/train_adaptive_diag.py $SHORT --save-every 0 \
  --muon-compat --diag-every 50 --svd-diag-every 250 --run-name extra_adaptive_muoncompat
fi
echo "all done $(date -u +%FT%TZ)"
