# LR-tuned pilot: Muon-RMS vs Interp-0.25 (linear spectral interpolation)

In the report the α=1 arm is Muon-RMS, α=0.25 is Interp-0.25 and `--alphas 1 adaptive` is Adaptive-Moment. The final report names the methods differently from the code; its notation table (paper.pdf Table 1, also in submission/final/SUMMARY.md) maps them.

## Why

In the paired spectral confirmation, linear interpolation at alpha=0.25 beat
full-spectrum Muon by 0.19 validation loss at 500 steps (5 of 5 held-out seeds).
But `ConditionalNumberAdaptiveMuon` (used by the sweeps, the confirmation and the
adaptive/fixed-alpha speedruns) scales each update block to Frobenius norm
sqrt(min(rows, cols)) and never applies vanilla Muon's sqrt(max(rows, cols))
factor (the `scale` in `Muon.step` in `train_gpt2.py`). At the same `lr=0.00036`, its matrix
updates are therefore 20-40x smaller than Muon's in the sweep model and
28-55x smaller in the 124M speedrun model. No learning rate was tuned. So the
earlier wins may only show that partial whitening (SVD-Interp-0.25) helps when the step size is
far too small.

This pilot asks: **does alpha=0.25 still beat Muon when both use Muon's update
scale and each is run at its own best learning rate?** Scale to a 124M NanoGPT
run only if the answer is yes.

## What changed

- `spectral_muon.py`: `SpectralMuon` is the vanilla Muon from `train_gpt2.py`
  (Nesterov momentum, QKV split, sqrt(max) scale) plus a linear interpolation
  `(1 - alpha) * M / ||M||_F + alpha * NewtonSchulz(M)`, renormalized to
  Frobenius norm sqrt(min(rows, cols)) in both arms. With the SVD backend,
  alpha=1 reproduces `train_gpt2.py`'s Muon update exactly (tested). With
  Newton-Schulz it matches Muon's direction, but each block's step is pinned
  to RMS 1 instead of NS5's roughly 0.5-1.5 singular values (also tested).
  Both arms are treated the same, and the lr is tuned per arm. Newton-Schulz replaces the exact SVD, so the cost is the same as Muon's.
- `train_pilot.py`: the same 6-layer model, data, batch size, validation set and
  schedule as the confirmation runs, with `SpectralMuon` as the matrix optimizer.
- `run_pilot.py`: the experiment driver.

Existing trainers and results are unchanged.

## Design

1. **Grid**: alpha in {1, 0.25} x matrix lr in {0.00018, 0.00036, 0.00072} x seeds
   {0, 1, 2}, with 500 steps each. If a method's best lr is at a grid edge, the grid
   is doubled or halved in that direction, up to 2 times.
2. **Confirm**: each alpha at its own best lr on held-out seeds {3, 4, 5}.
3. **Decision**: the paired difference (candidate minus baseline) on the
   held-out seeds, with a two-sided 95% t interval. Scale only if the interval
   is entirely below 0.

That is 24 trials if no extensions are needed, and at most 36. At about 15 minutes
per 500-step trial on an RTX 4090, the pilot takes about 6-9 hours.

## Run (on a GPU pod with the FineWeb shards in `data/fineweb10B/`)

```sh
python data/cached_fineweb10B.py 33
mkdir -p pilot/results && tmux new -d -s pilot 'python pilot/run_pilot.py --output-dir pilot/results/run1 2>&1 | tee pilot/results/run1.log'
```

The driver resumes if it is rerun with the same `--output-dir`. Results are
written to `summary.json` and `report.md` in that directory.

Local tests (CPU): `python -m unittest tests.test_pilot -v`.

## Adaptive-alpha re-test

`--alpha adaptive` (trainer) and `--alphas 1 adaptive` (driver) run the original
condition-number-adaptive transform: the moment-based kappa estimate,
alpha = 1 - log(kappa0)/log(kappa) when kappa > kappa0 = 10, and the degree-32
Chebyshev power sigma -> sigma**(1 - alpha). These are copied from
`alpha_sweep/train_gpt2_cond_muon.py`, and a test checks they match. It now goes
through the same momentum, QKV split, renormalization and sqrt(max) scale as
Muon. The adaptive speedrun (3.70 vs Muon's 3.28) lacked that scale, so this is
its first fair comparison. Each trial records `mean_alpha`: the unweighted mean
over all steps and blocks, where each QKV block counts separately.

To reuse an earlier run's alpha=1 grid, copy its `grid/alpha-1-*` folders into
the new output directory first. The driver skips trials that already have a
completed `result.json`:

```sh
mkdir -p pilot/results/adaptive/grid
cp -r pilot/results/run1/grid/alpha-1-* pilot/results/adaptive/grid/   # optional reuse
python pilot/run_pilot.py --output-dir pilot/results/adaptive --alphas 1 adaptive
```
