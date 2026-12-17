# Results: rebuilt adaptive Muon vs LR-tuned Muon

The numbers come from `results/summary.json`, written by `analyze.py`, and
`results/offline_check.json`, written by `offline_check.py`. Branch `adaptive-rebuild`. Code is at
commits `c736193` and `ce76d84`, and the H100 results at `9d83600`. The A100 results and these
docs at `5f8d3cb` (review fixes in the following commit). Setup: 124M GPT-2, FineWeb, 500 steps,
150-step linear warmdown, batch 512×1024 tokens, one GPU per run. Only the matrix learning
rate is swept, as `--matrix-lr-mult` on the base 0.1×0.0036. A seed changes only the
initialization; the data order is fixed.

## Bottom line

With the implementation confounds removed, adaptive Muon still loses clearly to LR-tuned
Muon: **+0.435 validation loss at 500 steps (95% CI [+0.390, +0.479], n=3 paired seeds)**.
Four things rule out the earlier implementation explanations. α=1 reproduces Muon. κ̂ and the transform are exact. Both
arms are LR-tuned in the same harness. The gap is +0.42 to +0.45 on every seed. A single fixed
α=0.75 run, which damps weak directions mildly everywhere, also loses (+0.11). This suggests the loss
comes from damping weak directions as such, not only from the rule's choice of α. These conclusions hold at this
scale and budget (500 steps) with the recorded κ0=10.

## 1. Offline check against an exact SVD (CPU)

The check uses 72 live momentum spectra, saved at steps 500 and 2,000 by the diagnostics run
(every second block). Each spectrum is put on random singular vectors with the block's real shape. The table gives medians.

| quantity | value |
|---|---:|
| exact κ = σ95%/σ5% | 233 |
| recorded moment proxy κ̂ | 32 (5.8× too low overall: ~10× low on attention, but *high* on the sampled MLP-input blocks: 23–49 vs 12–22 at step 500, 22–41 vs 9–15 at step 2,000) |
| α from exact κ / from proxy | 0.58 / 0.33 |
| exact (eigh) transform vs target: cosine, weakest-10% gain ratio | 0.9998, 1.00 |
| degree-32 Chebyshev vs target | 0.977, 4.0 (over-boosts weak directions) |
| recorded polynomial vs target | 0.946, 0.63 (under-boosts) |

Target: U diag(s_NS(σ)·(σ/σ_max)^(1−α)) Vᵀ, Muon's own gain damped by (σ/σ_max)^(1−α).

## 2. Fixed α=1 reproduces Muon

- CPU: the update is **bitwise identical** to `train_gpt2.py`'s Muon over 4 steps on QKV, wide and
  square shapes (`tests/test_rebuild.py`).
- H100, seed 0, lr×1: final validation loss **3.9744** (rebuilt α=1) vs **3.9740** (Muon).
  Over the first 166 steps, the per-step training losses differ by at most 0.0034 (mean
  0.00047). A repeat of Muon itself differs from the first Muon run by at most 0.0026 (mean
  0.00030) over the same steps. So the α=1 difference is comparable to GPU nondeterminism (about 1.3× the
  repeat's max). The strong evidence is the bitwise CPU check and the 0.0004 final-loss gap. The repeat was cut
  short at step 166 when we moved to one cheaper GPU. Over all 500 steps the rebuilt α=1 run's max
  difference is 0.0075.

## 3. LR sweep (seed 0) and held-out seeds

| run | GPU | val loss @500 | ms/step |
|---|---|---:|---:|
| Muon lr×0.5 | H100 | 4.1688 | 1,184 |
| Muon lr×1 | H100 | 3.9740 | 1,188 |
| **Muon lr×2** | H100 | **3.9310** | 1,185 |
| Muon lr×4 | A100 | 4.0213 | 2,584 |
| rebuilt α=1, lr×1 | H100 | 3.9744 | 1,184 |
| adaptive lr×0.25 | H100 | 4.4289 | 1,800 |
| **adaptive lr×0.5** | H100 | **4.3843** | 1,803 |
| adaptive lr×1 | H100 | 4.6087 | 1,803 |
| fixed α=0.75, lr×2 | A100 | 4.0443 | 3,359 |

Each arm's best rate is bracketed on both sides. Held-out seeds at each best rate, each pair
on the same GPU:

| seed | GPU | Muon lr×2 | adaptive lr×0.5 | adaptive − Muon |
|---:|---|---:|---:|---:|
| 0 | H100 | 3.9310 | 4.3843 | +0.4533 |
| 1 | A100 | 3.9300 | 4.3627 | +0.4327 |
| 2 | A100 | 3.9319 | 4.3495 | +0.4176 |

Mean +0.435, 95% t-interval [+0.390, +0.479]. Muon's three seeds span 0.002 (seed 0 on H100, seeds 1–2 on A100;
no seed ran on both GPUs, so seed and GPU variation are not separated). The adaptive step costs 1.5× Muon's time on H100 and 1.3× on A100,
mostly from the per-step float64 eigensolve.

The adaptive optimizer prefers a *lower* learning rate than Muon (×0.5 vs ×2). The rescale gives
it Muon's RMS step but concentrates that step on the strong directions, so the same rate moves
those directions further.

Figure: `results/figures/rebuild_lr_sweep.png`.

## 4. Which α the exact rule picks

Mean α over all blocks and refreshes is 0.54 at lr×0.5 (median κ 464). By block type at lr×0.5:
attention Q/K/V 0.66, attention output 0.64, MLP input 0.39, MLP output 0.26. The MLP blocks drift down
over training: MLP output blocks reach a mean α below 0.02 by step ~400 (κ is refreshed at steps 1, 26, …, 476) (`results/figures/rebuild_alpha_by_type.png`).
In those blocks the rule turns whitening almost off, so each direction is damped by σ/σ_max on top of Muon's
own gain. The fixed α=0.75 run shows that milder, uniform damping also hurts. It is one seed at one
rate (Muon's best), on the A100, compared with Muon seed 0 on the H100, so treat it as indicative.

## Limitations

- 500 steps only. We did not run a full 6,200-step comparison. The diagnostics found that the earlier
  6,200-step gap was already 96% formed before the warmdown, and here the gap is stable across seeds.
- Seed 0 ran on H100. The Muon lr×4 run, seeds 1–2 and fixed α=0.75 ran on one A100 SXM, after the
  request to cut costs. Each paired seed ran on one GPU; the fixed α=0.75 comparison crosses GPUs.
- Seeds vary only the initialization (fixed data order). The CI reflects initialization variance only.
- The κ0=10 threshold and the σ95/σ5 definition of κ were kept from the recorded design, not tuned.

## Runs and cost

Two H100 SXM pods ($4.39/h each, about 1.2 h each) were terminated on the request to use one
A100-class GPU. Then one A100 SXM ran for about 4 h at $2.19/h. Total about $20. Raw stdout and
trainer logs (which include the code) are in `results/gpu/` and `results/gpu/logs/`. Per-block α
and κ are in `results/gpu/alpha_kappa/`. Two runs were cut short by the GPU switch and are kept as
`*.partial.*`: the Muon repeat and adaptive lr×0.125, which was not needed because lr×0.25 is already worse than ×0.5.
