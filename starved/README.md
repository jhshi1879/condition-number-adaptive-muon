# Interp-0.25 when the step size is starved

Arms: Muon (`muon`), Muon-RMS (`rms1`) and Interp-0.25 (`a0.25`). The final report names the methods differently from the code; its notation table (paper.pdf Table 1, also in submission/final/SUMMARY.md) maps them.

## Why

In the LR-tuned pilot (`pilot/`), Interp-0.25 (linear spectral interpolation at alpha=0.25)
lost to Muon at each method's best learning rate (+0.052 validation loss, 95% CI
[+0.017, +0.087]). But at the lowest lr in the grid (1.8e-4, a quarter of Muon's
best), alpha=0.25 was ahead, 4.343 vs 4.359 (3 seeds, no interval). That fits the
idea that Interp-0.25 helps only when the step size is too small. If so, it
could still be useful where the lr is held low on purpose: late in training (the
warmdown) and in fine-tuning. This experiment tests those cases with paired seeds
and confidence intervals, against **train_gpt2.py's Muon exactly**.

## What changed

- `pilot/spectral_muon.py`: a `scale` option. `scale="rms"` (the default, which is
  what the pilot used) renormalizes every block to RMS 1. `scale="muon"` (alpha=1
  only) uses the raw Newton-Schulz output, so the optimizer is train_gpt2.py's Muon
  exactly, NS5 backend included (tested in `tests/test_starved.py`). New
  `set_transform(alpha, scale)` switches the transform mid-run and keeps the
  momentum.
- `pilot/train_pilot.py`: new flags `--scale`, `--warmup-iters`, `--switch-step`
  with `--late-alpha`/`--late-scale`, `--init-checkpoint`, `--save-checkpoint` and
  `--train-start-shard`. The result file now also holds the validation curve and the
  transform settings. With default flags it behaves exactly as before, including
  the data order.
- `starved/analyze.py`: three figures (loss vs lr, paired differences with intervals,
  late-training curves) from a finished run: `python starved/analyze.py starved/results/run1`.
- `starved/run_starved.py`: the experiment driver. It runs several trials at once
  on each GPU (the 6-layer model leaves most of an H100 idle).

## Design

All runs use the pilot's 6-layer model, data, batch size and validation set.
Seeds 0-4 vary the initialization; every arm sees the same data for a given seed,
so each comparison is a paired difference (arm minus Muon) with a two-sided 95%
Student-t interval (n=5).

Three arms in every setting where they apply:

| arm | update |
| --- | --- |
| `muon` | train_gpt2.py's Muon: raw NS5 output times sqrt(max(m, n)) |
| `rms1` | alpha=1 renormalized to RMS 1 (the pilot's baseline) |
| `a0.25` | (0.75) M/‖M‖_F + 0.25 NS5(M), renormalized to RMS 1 |

`rms1` is a control. Raw NS5 output does not have RMS exactly 1, so at a fixed lr
the RMS-1 arms take a slightly different step size than Muon. `a0.25 - rms1`
isolates the direction change from that step-size change.

1. **Low lr** (500 steps, 10-step warmdown as in the pilot). lr in {4.5e-5, 9e-5,
   1.8e-4} for all three arms. Muon also runs at 3.6e-4 and 7.2e-4 (its pilot
   optimum), which gives a loss-vs-lr curve. Each arm's loss is converted into "the
   Muon lr that reaches the same loss", so a gain can be read as an lr multiplier.
2. **Late training** (500 steps, 250-step linear warmdown to 0). Muon's lr is tuned
   on this schedule first (3.6e-4, 7.2e-4, 1.44e-3 on seeds 0-2; the report warns if the best is at an edge). At that lr:
   Muon throughout; switch to a0.25 when the warmdown starts (step 250); switch to
   a0.25 when the lr multiplier reaches 0.5 (step 375); switch to rms1 at step
   250 (control).
3. **Fine-tuning proxy.** Start from each seed's Muon checkpoint (the 7.2e-4 run of
   setting 1). Train 200 more steps on training shards the checkpoint never saw
   (shard 8 + 2 × seed), with a 100-step warmdown and fresh optimizer state, at lr in
   {9e-5, 1.8e-4, 3.6e-4, 7.2e-4} for all three arms. This is continued training on
   the same distribution, not a domain shift.
   **As run:** the run moved from 4×H100 to one
   A100, and fine-tuning was trimmed to seeds 0-2 and the muon and a0.25 arms
   (`--finetune-seeds 0 1 2 --finetune-arms muon a0.25`): 24 runs instead of 60.

Only the matrix (Muon) lr is starved. The AdamW lr for the embedding/lm_head stays
at 0.0036 in every run, and fine-tuning restarts AdamW with fresh state; this is the
same for every arm.

The decision is per comparison: the arm "beats Muon" only if the whole interval
is below 0.

That is 55 + 9 + 17 runs of 500 steps (Muon's late-training runs on seeds 0-2 reuse
the tuning runs at the chosen lr) and 60 runs of 200 steps (24 as run, see above), about 105 500-step
equivalents (about 86 as run). If a seed's Muon checkpoint run diverges, that seed is dropped from
fine-tuning and the report says so. Each trial directory keeps its flags in
`trial.json`, and resuming with different settings is refused.

## Run

On a GPU pod, from the repo root:

```sh
pip install huggingface_hub
python data/cached_fineweb10B.py 20
nohup python starved/run_starved.py --output-dir starved/results/run1 --gpus 1 --per-gpu 2 \
  --finetune-seeds 0 1 2 --finetune-arms muon a0.25 > starved/results/run1.log 2>&1 &
```

Rerunning the same command resumes; finished trials are skipped. Results go to
`summary.json`, `report.md` and `val_curves.json` in the output directory.

Local tests (CPU): `python -m unittest tests.test_starved tests.test_pilot -v`.

## Results (run1)

All runs finished: 55 low-lr, 9 + 17 late-training and 24 fine-tuning runs. The
first 30 low-lr runs (lr 4.5e-5 and 9e-5, all arms) ran on 4×H100 SXM. The rest ran
on one A100 SXM. Every paired comparison uses
a single GPU type. Full tables are in [results/run1/report.md](results/run1/report.md),
with figures in `results/run1/figures/`. Commits: code 15cdbf6, 9889aae, 028cd41,
6385813; results 68b1179; figures 075c81e. The console log of the first A100
session (10 low-lr runs at lr 1.8e-4) was not kept; their per-trial logs are in
`results/run1/lowlr/`.

- **Low lr.** Interp-0.25 beats Muon by 0.230, 0.196 and 0.128 at lr 4.5e-5, 9e-5 and
  1.8e-4, and every interval excludes 0. Most of this is step size: Muon-RMS alone wins
  by 0.11-0.13, which matches Muon run at 1.4-1.5× the lr. The direction effect
  (Interp-0.25 - Muon-RMS) is -0.105 [-0.114, -0.096], -0.067 [-0.088, -0.046] and
  -0.017 [-0.032, -0.003], and it shrinks as the lr rises. At Muon's tuned lr (7.2e-4,
  4.224), Muon is 0.118 [0.109, 0.127] ahead of the best low-lr Interp-0.25 run.
- **Late training** (Muon's tuned lr is 1.44e-3, the top of its grid). Switching to
  Interp-0.25 at the start of the warmdown costs +0.031 [0.029, 0.032]; switching at step 375
  costs +0.007 [0.006, 0.008]. Switching to Muon-RMS at step 250 gains -0.005
  [-0.007, -0.003], so the small late gain comes from step size, not whitening.
- **Fine-tuning** (seeds 0-2). Interp-0.25 is ahead only at the two smallest lrs: -0.0030
  at 9e-5 and -0.0005 at 1.8e-4. It is behind at 3.6e-4 (+0.009) and 7.2e-4 (+0.030).
  At each arm's best lr, Muon wins by 0.011 [0.008, 0.014]; Muon's best was the top of
  the grid.

**Conclusion.** Interp-0.25 acts like a modestly larger learning rate. It
helps only when the lr is well below the optimum, and the effect is gone once the lr
is tuned. None of the starved settings tested gives it an advantage over tuned Muon.
A side finding: raw NS5 output has RMS below 1, so at the same nominal lr Muon
behaves like an RMS-normalized variant at a lower lr (Muon-RMS matches Muon at
1.4-1.5× the lr, from seed means).

**Caveats.** The model is small, and runs are 500 steps (200 for fine-tuning). Seeds
vary only the initialization, so the intervals are narrow. Best-vs-best comparisons
choose the lr on the same seeds they are tested on. Muon's best lr is at the top of
its grid in the late-training and fine-tuning settings. Muon's low-lr curve mixes H100
(two smallest lrs) and A100 points.
