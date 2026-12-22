# Adaptive-Exact: rebuilt adaptive Muon (December 2026)

The report calls this optimizer Adaptive-Exact and the original rule Adaptive-Moment. The final report names the methods differently from the code; its notation table (paper.pdf Table 1, also in submission/final/SUMMARY.md) maps them.

The diagnostics in `diagnostics/` showed that Adaptive-Moment, the recorded adaptive optimizer, was never a
fair test of the idea: at fixed α=1 it was far from Muon (4.87 vs 3.97 at 500 steps), its
polynomial zeroed small singular values, and its κ̂ proxy was capped at α ≤ 0.457. This
folder rebuilds the optimizer on Muon's own update path, so that α=1 *is* Muon and any
remaining gap measures the idea itself.

## The optimizer (`train_rebuilt.py`, class `RebuiltAdaptiveMuon`)

`train_rebuilt.py` is `train_gpt2.py` (vanilla Muon trainer) plus the new optimizer and a few
flags. Per weight block (Q, K, V split as in Muon):

1. **Muon unchanged:** Nesterov momentum (`buf = 0.95 buf + g`, `u = g + 0.95 buf`), the
   compiled bf16 Newton–Schulz (NS5) output `O`, and Muon's step scale √max(m, n).
2. **Partial whitening:** `O` is replaced by `p(G) O`, rescaled to `‖O‖_F`, where `G` is the
   Gram matrix of the block normalized to spectrum [0, 1] and `p(λ) = λ^((1−α)/2)`. Each
   direction's gain is Muon's NS gain times `(σ/σ_max)^(1−α)`. α=1 skips this step and is
   Muon bit for bit. α<1 damps weak directions. Because of the rescale, every α takes the
   same RMS step as Muon.
   - `--transform eigh` (default) computes `p(G)` exactly with an eigensolve of the m×m Gram.
   - `--transform cheb` uses a degree-32 Chebyshev polynomial. It is cheaper but flattens at
     p(0) for λ ≲ 1e-3, so the weakest 10% of directions get about 4× their target gain
     (`results/offline_check.json`). It replaces the recorded polynomial, which went the
     other way and zeroed them.
3. **κ̂ fixed:** κ = σ95%/σ5% of the block's momentum from an exact float64 eigensolve, every
   `--kappa-every` steps (default 25; α changes slowly). α keeps the recorded rule,
   α = 1 − ln κ0 / ln κ, with κ0 = 10. On saved live spectra, the recorded moment proxy
   gives a median κ of 32 against an exact 233. It undershoots about 10× on attention blocks,
   *overshoots* on MLP blocks (23–41 vs 13–14), and caps α at 0.457.

Note on the target: NS5 itself damps directions with σ ≲ 1e-2·‖G‖_F (its gain there is roughly
proportional to σ). So the α→0 end of this family is *not* the raw momentum direction: it is
Muon's output further damped by σ/σ_max. Here "partial whitening" means "on Muon's path".

## Flags

`--optimizer {muon,rebuilt}` (`muon` = `train_gpt2.py`'s class unchanged), `--alpha
{adaptive,<float>}`, `--kappa0`, `--kappa-every`, `--transform {eigh,cheb}`, `--degree`,
`--matrix-lr-mult` (scales only the matrix learning rate 0.1×0.0036), `--seed` (model
initialization only; the data order is fixed), `--run-name`, `--save-checkpoint`.
In adaptive mode, rank 0 writes the per-block α and κ to `logs/<run>/alpha_kappa.jsonl`.

## Files

- `train_rebuilt.py`: the trainer.
- `offline_check.py`: CPU check against an exact SVD on the saved live spectra
  (`results/offline_check.json`).
- `run_queue.sh`: runs named 500-step runs one after another on one GPU.
- `analyze.py`: parses `results/gpu/*.stdout` and `results/gpu/alpha_kappa/*.jsonl`. Writes
  `results/summary.json` (runs, sweep, best rates, paired seeds and CI, α by block type, α=1 equivalence)
  and `results/figures/rebuild_lr_sweep.png` and `rebuild_alpha_by_type.png`.
- `build_notebook_section.py` and `notebook_text.json`: insert the section "Adaptive-Exact: adaptive Muon rebuilt on Muon's update path" into
  `submission/final/analysis_training_runs_final.ipynb`, after the follow-up and starved-step sections. Only the new cells,
  which read saved results, are executed.
- `results/gpu/`: raw stdout, trainer logs (with code) and per-block α/κ for every GPU run.
- `../tests/test_rebuild.py`: CPU tests. They check that α=1 is bitwise Muon, that the RMS
  step matches Muon's, that eigh follows the target on weak directions (and that cheb does not),
  and they cover the κ rule and the refresh schedule.
- `RESULTS.md`: the GPU comparison.

## Reproduce

```sh
python -m unittest tests.test_rebuild -v                  # CPU
python rebuild/offline_check.py --steps 500,2000 --blocks-every 2   # CPU, ~1 min
python data/cached_fineweb10B.py 3                       # GPU pod
bash rebuild/run_queue.sh muon_lr2_s0:"--optimizer muon --matrix-lr-mult 2" adapt_lr0.5_s0:"--matrix-lr-mult 0.5"
python rebuild/analyze.py                                # anywhere, after copying results
python rebuild/build_notebook_section.py                 # updates the final notebook
```
