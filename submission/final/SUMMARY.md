# Condition-number-adaptive Muon: summary of the final submission

This is a short, text-only companion to the full deliverables in this folder.
It has the research question, every experiment, the main numbers and the commits,
and leaves out the figures and the archived notebook outputs. The numbers are copied from
[paper.pdf](paper.pdf) (main report, 50 pages with appendices) and
[analysis_training_runs_final.ipynb](analysis_training_runs_final.ipynb) (process notebook),
which hold the full detail. [README.txt](README.txt) describes every file.

The same material is published as a website with a contents sidebar and collapsible sections:
<https://jhshi1879.github.io/condition-number-adaptive-muon/> has the full report (all of paper.pdf,
appendices included, same wording), with `summary.html` (this summary), `notebook.html` (the
notebook with its saved outputs) and both PDFs. GitHub's file viewer does not display
`analysis_training_runs_final.pdf` (3.9 MB), though the file is a valid 104-page PDF; open it from
the website or download it.

## Question and short answer

Muon orthogonalizes each hidden-layer momentum matrix, setting every singular value to about 1.
The project first asked whether the *degree* of orthogonalization could adapt to each matrix's
condition number κ: α = 1 − log κ₀ / log κ when κ > κ₀ = 10, applied as σ ↦ σ^(1−α).
After an unfavorable pilot, it asked whether fixed spectral transforms change validation loss
for a small GPT on FineWeb10B.

**Answer: no variant beats LR-tuned Muon.** Fixed transforms looked good only against their own
baselines, which had a step size 20–40× too small. Once each method used Muon's step scale and its
own tuned learning rate, Muon won every comparison: in GPT pre-training (6-layer and 124M), at
starved learning rates, late in training, in fine-tuning, and on nine non-LLM tasks. We do not
recommend scaling any of the transforms.

## Setup

- **Data:** FineWeb10B GPT-2 token shards. Validation loss is measured on the held-out validation shard.
- **Models:** a 124M-parameter, 12-layer GPT-2 (modded-nanogpt speedrun trainers `train_gpt2*.py`)
  and a 6-layer GPT with width 384 for cheap paired tests (`pilot/`, `starved/`).
- **Statistics:** paired differences over seeds that share initialization and data, with two-sided
  95% *t*-intervals. The fixed-transform confirmation uses Bonferroni-adjusted intervals over 12 comparisons.
- **"Muon"** means `train_gpt2.py`'s Newton–Schulz Muon with its √max(m,n) step scale. The pilots
  use an α=1 arm renormalized to unit RMS (called rms1 where it matters). In the tables, negative
  loss differences favour the candidate.

## Results, in the order they were run

### 1. Original adaptive pilot (124M, single runs)

| run | final val loss | steps | step time |
|---|---:|---:|---:|
| AdamW | 3.2790 | 9,536 | 1,154 ms |
| Muon | 3.2776 | 6,200 | 1,191 ms |
| adaptive Muon | 3.7021 | 6,200 | 1,409 ms |

Adaptive was 13.0% worse and 18.2% slower per step. It also used a 10-step warmdown (Muon: 1,800)
and a different momentum, so this run alone could not say why it lost.
Separate A100 speedruns: AdamW 3.2790 (9,536 steps), Muon 3.2789, adaptive 3.6825 and fixed
α=0.9375 3.6409 (6,200 steps each). Muon matched AdamW with 35% fewer steps. At step 6,200,
AdamW was at about 3.431, interpolated between 3.4331 at step 6,125 and 3.4291 at 6,250. Its warmdown
had not yet started, so the schedules are not matched.

### 2. Fixed-transform screening and paired confirmation (6-layer, exact SVD)

Five seeds per comparison. Each row has its own reference, so the rows are not a common ranking.

| candidate vs. its reference | 100 steps | 500 steps [adj. 95% CI] |
|---|---:|---:|
| linear α=0.25 vs linear α=1 | −0.00185 | −0.19245 [−0.227, −0.157] |
| upper clip 2× median vs exact Muon | −0.01084 | −0.10294 [−0.130, −0.076] |
| selective top 25% vs all directions | −0.01189 | −0.17134 [−0.203, −0.140] |
| low-rank top 25% vs top 100% | −0.01173 | −0.17029 [−0.202, −0.138] |
| power α=0.9375 vs power α=1 | +0.00056 | −0.04097 [−0.049, −0.033] |
| power α=1.0625 vs power α=1 | −0.00021 | +0.04685 [+0.036, +0.057] |

These baselines rescaled updates to Frobenius norm √min(m,n) without Muon's √max(m,n) factor,
which is the confound tested next.

### 3. Follow-up diagnostics (December 2026, report Section 6)

| experiment | what was run | result |
|---|---|---|
| LR-tuned pilot, linear α=0.25 (6-layer) | Muon vs α=0.25, both with Muon's step scale; lr grid × seeds 0–2, held-out seeds 3–5; RTX 4090 | Muon wins by **+0.052** [+0.017, +0.087]. The earlier −0.19 came from the missing step scale. |
| LR-tuned pilot, original adaptive α (6-layer) | the original rule with Muon's momentum and step scale; adaptive lr {0.9, 1.8, 3.6, 7.2}e-4 | Muon wins by **+0.373** [+0.342, +0.405]. Adaptive's best lr is 4× lower than Muon's and it degrades sharply above it (5.07, 6.20). Mean α ≈ 0.33. |
| Exp 1: is fixed α=1 Muon? (124M) | 500-step runs on an H100 | No: 4.868 vs Muon's 3.975. With Muon's momentum and scale added: 4.138. The step is 25–50× smaller on synthetic matrices. |
| Exp 2: κ̂ and polynomial vs exact SVD | exact SVD of all 72 blocks every 250 steps | κ̂ underestimates the 95/5 singular-value ratio about 6.5× (median 29 vs 187), so α ≈ 0.31 instead of 0.56. The polynomial's error at those α is 4%. |
| Exp 3: per-layer κ̂ and α | all 72 blocks every 25 steps | α stays in [0.06, 0.46] and drifts down. It can never exceed 0.457 for these shapes. |
| Exp 4: matched 1,800-step warmdown (124M) | adaptive with Muon's warmdown, 6,200 steps | Incomplete: an automatic cost guard stopped it at about step 4,850. Before any warmdown the gap to Muon was already 0.39 of the final 0.40, so the warmdown explains little. |

### 4. Partial whitening at starved step sizes (6-layer, report Section 6.7)

Is α=0.25 useful where the learning rate is held low on purpose? Arms: exact Muon, rms1 (α=1 at
unit RMS) and a0.25.

- **Low fixed lr:** a0.25 beats Muon by 0.13–0.23, but rms1 alone already wins by 0.11–0.13. Most of
  the gain is step size. The direction effect (a0.25 − rms1) shrinks to −0.017 at 1.8e-4. At Muon's
  tuned lr, Muon is 0.118 ahead of the best low-lr a0.25 run.
- **Late training:** switching to a0.25 at warmdown start hurts (+0.031 [+0.029, +0.032]). Switching
  to rms1 helps slightly (−0.005).
- **Fine-tuning from Muon checkpoints:** at each arm's best lr, Muon wins by +0.011 [+0.008, +0.014].

### 5. Rebuilt adaptive Muon on Muon's update path (124M, report Section 7)

The optimizer was rebuilt so that α=1 *is* Muon (bitwise on CPU; 3.9744 vs 3.9740 on GPU). It uses
an exact κ (float64 eigensolve every 25 steps) and an exact spectral reweighting. Both arms were LR-tuned on
seed 0, then tested on held-out seeds:

| seed | Muon ×2 | adaptive ×0.5 | difference |
|---|---:|---:|---:|
| 0 (H100) | 3.9310 | 4.3843 | +0.453 |
| 1 (A100) | 3.9300 | 4.3627 | +0.433 |
| 2 (A100) | 3.9319 | 4.3495 | +0.418 |
| mean | | | **+0.435** [+0.390, +0.479] |

With the confounds removed, the gap belongs to the idea as implemented. With exact κ the rule picks
α ≈ 0.65 on attention blocks and drives MLP output blocks below 0.02. A single fixed α=0.75 run also lost (4.044).

### 6. Muon variants beyond LLM training (report Section 8)

Each arm got its own lr tuned on a validation split, then held-out seeds were scored on the official test set.
The table gives arm minus Muon, signed so that positive is better (accuracy points; years of RMSE
for regression). ▲/▽ marks an interval above/below zero.

| task (baseline) | Muon | baseline | rms1 | interp α=0.25 | NorMuon | adaptive |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10, airbench, 8 ep (SGD) | 92.6 | −3.4▽ | −0.1 | −0.7▽ | −0.0 | −1.7▽ |
| ImageNet 64², ResNet-18 (SGD) | 55.0 | −0.6 | −0.0 | −0.2 | −0.1 | — |
| ViT-B/16 FT, CUB-200 (AdamW) | 89.6 | −0.2 | +0.0 | −3.0▽ | −0.3▽ | — |
| ViT-B/16 FT, Aircraft (AdamW) | 78.9 | +2.4▲ | +0.0 | +0.3 | +0.2 | — |
| ViT-L/16 LoRA, CIFAR-100 (AdamW) | 74.0 | −2.5 | −1.8 | +2.1 | +1.1 | — |
| ViT-L/16 LoRA, RESISC45 (AdamW) | 88.8 | −2.6▽ | −0.4 | +0.1 | −0.7 | — |
| ViT-L/16 LoRA, Clevr-count (AdamW) | 63.5 | +7.2▲ | −1.2 | +3.5 | −7.7▽ | — |
| KD ResNet32×4→8×4, CIFAR-100 (SGD) | 73.1 | −1.0 | +0.3 | +0.2 | −0.1 | −1.3▽ |
| MLP regression, YearPredictionMSD (AdamW) | 10.09 | +0.90▲ | +0.05 | −0.08▽ | −0.07▽ | −0.11▽ |

No variant beat tuned Muon on any task. rms1 tied everywhere. Adaptive lost on all three tasks it
ran and was screened out of the large tasks. Partial whitening's largest estimates are in LoRA, but no
interval excludes zero with three seeds: that is a lead for a larger test, not a finding.

## Limitations

The pilot runs are short (500 steps) on small models. Seeds vary initialization; in the
GPT pilots the data order is fixed. The 124M speedruns are single, separately launched runs. Several
best-vs-best comparisons pick the learning rate on the seeds they are tested on. The Exp 4 rerun is
incomplete. Hardware is mixed across some experiments; every paired comparison uses one GPU type.
See report Section 9 for the full list.

## Where things are

| work | code and raw results | report | branch / key commits |
|---|---|---|---|
| original pilot and fixed transforms | `spectral_experiments/`, `speedruns/` | Sec 5, App. A–F | confirmation `b490423`, speedruns `313e899` |
| LR-tuned pilots | `pilot/` (`results/run1`, `results/adaptive`) | Sec 6.1–6.2 | `cd73bd2`, `7d9dc4f`; adaptive `75129e4`, `8839ba9` |
| Exp 1–4 | `diagnostics/` | Sec 6.3–6.5 | `3373d51`, `b85a241`, `c8faad3`, `8ffbbf2`, `501fb4c` |
| starved step | `starved/` | Sec 6.7 | `15cdbf6`, `68b1179` |
| rebuilt adaptive | `rebuild/` | Sec 7 | `c736193`, `ce76d84`, `9d83600`, `5f8d3cb` |
| beyond LLM | `beyond_llm/` | Sec 8 | `d683382`, `8057d6e`, `ebc7579` |

Rebuild the report with `pdflatex paper.tex` (twice) in this folder. The notebook's December
sections are built by the `build_notebook_section.py` scripts in `diagnostics/`, `starved/`,
`rebuild/` and `beyond_llm/`. They only read saved results.
