# Results of the adaptive-Muon diagnostics

Numbers come from `results/summary.json`. Commits on branch `adaptive-diagnostics`:
code 3373d51 and b85a241, offline checks c8faad3, Experiment 1 results 8ffbbf2,
Experiment 2–4 results 501fb4c; LR-tuned pilot cd73bd2 (branch tip 7d9dc4f). Run `analyze_results.py` to regenerate the
figures in `results/figures/`.

## LR-tuned pilot (six-layer model, RTX 4090, `pilot/results/run1/`)

Muon-RMS (the α=1 arm) vs. Interp-0.25 (linear interpolation α=0.25), both with Muon's update scale, each arm at its own
best learning rate, on held-out seeds 3–5:

| | best lr | held-out val loss |
|---|---|---|
| Muon (α=1) | 7.2e-4 | 4.206, 4.204, 4.197 |
| linear α=0.25 | 3.6e-4 | 4.248, 4.250, 4.265 |

The paired difference is +0.052 (95% CI [+0.017, +0.087]). Tuned Muon wins, so the
transform should not be scaled. Only linear α=0.25 was retested; the power transforms
were not.

## Experiment 1: fixed α=1 is not vanilla Muon (124M, H100, 500 steps, 150-step warmdown)

| run | val loss @500 | ms/step |
|---|---:|---:|
| vanilla Muon (`train_gpt2.py`) | **3.9748** | 1,214 |
| adaptive code, α=1, as recorded | 4.8683 | 1,420 |
| adaptive code, α=1, Muon momentum + step scale | 4.1378 | 1,427 |

CPU checks (`results/offline/`):
- The recorded step is 2–5% of Muon's RMS step at the same learning rate.
- The polynomial's output singular value σ·p(σ²) falls far below the polar map's 1 for
  σ < 0.01 of the normalized block (0.045 at σ=1e-3, where the regularized target gives 0.10).
- In live momentum at α=1, a median of 91% of singular values lie below 0.01. The
  polynomial output there has a median cosine of only 0.51 with the polar factor.

## Experiment 2: estimator and polynomial vs. exact SVD (1,296 block-steps, steps 1–4,250)

| quantity | median |
|---|---:|
| κ̂ (moment proxy) | 29 |
| exact σ95%/σ5% | 187 |
| exact σmax/σmin | 1.7e5 |
| α used | 0.31 |
| α from exact 95/5 ratio | 0.56 |
| α from exact max/min | 0.81 |
| polynomial vs. regularized target (rel. Frobenius error) | 4.3% |
| regularized target vs. ideal σ^(1−α) | 5.5% |
| cosine(polynomial, ideal) | 0.996 |

The ceiling comes from m4/m2² ≤ r: κ̂ ≤ exp(1.645·sqrt(ln 768)) = 69.4. With κ0=10 this
gives **α ≤ 0.457**, and the logged maximum was 0.4568.

## Experiment 3: per-layer α (every 25 steps, steps 1–4,250)

- At step 1, α ranges from 0.35 to 0.457 across blocks (mean 0.44), close to the ceiling.
  By step 100 the mean is about 0.36 (range 0.18–0.45), and it then drifts down.
- Mean α by matrix type: V 0.38, K 0.34, Q 0.32, attention output 0.28, MLP input 0.28,
  MLP output 0.25 (minimum 0.06).
- After step 1,000, layers 5–10 average about 0.26–0.27 (lowest: layer 7, 0.256), while
  layer 0 averages 0.33 and layer 11 averages 0.37.

## Experiment 4: matched warmdown (incomplete)

The new run (warmdown 1,800) reached 3.8178 at step 4,125, where the recorded
warmdown-10 run was at 3.8206. It stopped before the warmdown began.

The recorded logs bound the effect:
- At step 4,375, before either schedule decays, the adaptive run was at 3.8044 and Muon
  at 3.4152. That gap (0.389) is 96% of the final gap (0.405).
- Over Muon's whole warmdown phase its loss fell by 0.138.
- Even adding all of that 0.138 to the recorded adaptive final (3.6825) gives about 3.54,
  still 8% above Muon.
- The warmdown is therefore a minor part of the 12% gap.

## All 124M speedrun-setting runs (`results/figures/speedruns_all_models.png`)

| run | steps | final val loss |
|---|---:|---:|
| AdamW | 9,536 | 3.2790 |
| Muon (paired with AdamW) | 6,200 | 3.2789 |
| Muon (submission/muon-full) | 6,200 | 3.2776 |
| adaptive, warmdown 10 | 6,200 | 3.6825 |
| fixed α=0.9375 (speedrun) | 6,200 | 3.6409 |
| fixed α=0.9375 (submission/fixed-alpha) | 6,200 | 3.6446 |
| adaptive, warmdown 1,800 (new, incomplete) | 4,125 | 3.8178 |

No variant beat AdamW in these runs (none was tuned against AdamW under matched settings). Muon matched it with 35% fewer steps.
