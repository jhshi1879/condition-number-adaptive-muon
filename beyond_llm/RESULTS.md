# Muon variants beyond LLM training: results (December 2026)

**Why.** All earlier experiments concern GPT pre-training on one corpus, and optimizer rankings often change across tasks. These nine standard setups (image classification from scratch, full and low-rank fine-tuning, distillation, regression) test whether the conclusions generalize and, where a variant beats Muon, where it helps.

**Names.** The arm keys used here map to the report's names as `rms1` = Muon-RMS, `interp` = Interp-0.25, `adaptive` = Adaptive-Exact, `normuon` = NorMuon. The final report names the methods differently from the code; its notation table (paper.pdf Table 1, also in submission/final/SUMMARY.md) maps them.

**Answer.** Only `adaptive` (Adaptive-Exact) beat LR-tuned Muon on any task: ViT-B fine-tuning on Aircraft (+2.8 points) and ViT-L LoRA on Clevr-count (+5.0), the two classification tasks where AdamW also beat Muon. It failed the screen, and its six large-task runs were added afterwards to complete the comparison, so these gains are post hoc.

- `rms1` tied on every task.
- `interp` (α = 0.25) lost on CIFAR-10, CUB and regression.
- `normuon` tied on six tasks (counting ImageNet, see the footnote) and lost on three.
- `adaptive` lost on CIFAR-10, distillation and regression (so it failed the screen), tied on ImageNet, CUB, LoRA CIFAR-100 and RESISC45, and won on Aircraft and Clevr-count. Against AdamW it tied on Aircraft (+0.3 [−0.1, +0.8]), lost on Clevr-count (−2.2 [−3.1, −1.4]) and won on LoRA CIFAR-100 (+3.3 [+1.1, +5.4]) and RESISC45 (+2.6 [+2.2, +3.1]).

Muon itself is not uniformly best: AdamW beat it on Aircraft fine-tuning, LoRA Clevr-count and regression.

Full per-task tables (per-seed test values, LR grids, KD control, spectra): [results/run1/report.md](results/run1/report.md). Machine-readable: [results/run1/summary.json](results/run1/summary.json). Figure: [../submission/final/followup_figures/beyond_gains.png](../submission/final/followup_figures/beyond_gains.png). Report: Section 8 of `submission/final/paper.pdf` (Section 8.1 gives each task's formal definition: data, model, loss, matrix vs. auxiliary parameters, metric). Notebook: section "Muon variants beyond LLM training" of `submission/final/analysis_training_runs_final.ipynb`.

## Held-out test results

The Muon column is Muon's mean test accuracy (%), or RMSE in years for regression. The other columns are arm minus Muon, signed so that positive is better: percentage points, or years of RMSE. Each comes with a 95% interval paired by seed. ▲ or ▼ means the interval lies entirely above or below zero.

| task (baseline) | n | Muon | baseline | rms1 | interp | NorMuon | adaptive |
|---|---:|---:|---|---|---|---|---|
| CIFAR-10, airbench, 8 ep (SGD) | 5 | 92.6 | −3.4 [−4.4, −2.5] ▼ | −0.1 [−0.2, +0.1] | −0.7 [−1.0, −0.4] ▼ | −0.0 [−0.4, +0.3] | −1.7 [−2.1, −1.4] ▼ |
| ImageNet 64², ResNet-18, 16 ep (SGD) | 2 | 55.0 | −0.6 [−3.2, +2.1] | −0.0 [−0.9, +0.9] | −0.2 [−1.9, +1.4] | −0.1 [−0.1, −0.1] † | −0.8 [−2.2, +0.5] |
| ViT-B/16 full FT, CUB-200 (AdamW) | 3 | 89.6 | −0.2 [−0.6, +0.2] | +0.0 [−0.6, +0.6] | −3.0 [−3.3, −2.6] ▼ | −0.3 [−0.5, −0.1] ▼ | +0.2 [−0.4, +0.8] |
| ViT-B/16 full FT, Aircraft (AdamW) | 3 | 78.9 | +2.4 [+1.5, +3.4] ▲ | +0.0 [−0.7, +0.8] | +0.3 [−1.6, +2.3] | +0.2 [−2.1, +2.5] | +2.8 [+1.5, +4.0] ▲ |
| ViT-L/16 LoRA, VTAB CIFAR-100 (AdamW) | 3 | 74.0 | −2.5 [−5.5, +0.4] | −1.8 [−9.4, +5.7] | +2.1 [−1.2, +5.4] | +1.1 [−3.0, +5.3] | +0.7 [−1.7, +3.2] |
| ViT-L/16 LoRA, VTAB RESISC45 (AdamW) | 3 | 88.8 | −2.6 [−3.5, −1.7] ▼ | −0.4 [−2.1, +1.4] | +0.1 [−0.9, +1.1] | −0.7 [−1.6, +0.2] | +0.0 [−0.5, +0.6] |
| ViT-L/16 LoRA, VTAB Clevr-count (AdamW) | 3 | 63.5 | +7.2 [+3.0, +11.5] ▲ | −1.2 [−4.1, +1.7] | +3.5 [−0.9, +7.8] | −7.7 [−13.3, −2.0] ▼ | +5.0 [+1.5, +8.5] ▲ |
| KD ResNet32×4→8×4, CIFAR-100 (SGD) | 3 | 73.1 | −1.0 [−2.3, +0.2] | +0.3 [−1.5, +2.1] | +0.2 [−1.3, +1.7] | −0.1 [−1.4, +1.2] | −1.3 [−2.4, −0.3] ▼ |
| MLP regression, YearPredictionMSD (AdamW) | 5 | 10.09 | +0.90 [+0.87, +0.94] ▲ | +0.05 [−0.02, +0.12] | −0.08 [−0.12, −0.03] ▼ | −0.07 [−0.12, −0.01] ▼ | −0.11 [−0.15, −0.08] ▼ |

† Degenerate interval: both ImageNet seeds gave the same difference (−0.128 points), so the standard deviation is 0. With n = 2 this is not evidence of a loss, and it is counted as a tie.

## What was run

- **Arms.**
  - `muon`: `train_gpt2.py` Muon, bitwise-checked in tests.
  - `rms1`: Muon's update rescaled to RMS 1.
  - `interp`: (1−α)M/‖M‖ + α·NS(M) at RMS 1, with α = 0.25.
  - `adaptive`: the rebuilt condition-number-adaptive optimizer, bitwise-checked against `rebuild/`.
  - `normuon`: NorMuon, arXiv:2510.05491.
  - `baseline`: the task's usual SGD or AdamW.
- **Protocol.**
  - Each arm's lr is tuned on a validation split carved from train, on a ×2 grid extended up to twice at an edge.
  - Held-out seeds (1000+) are trained at the tuned lr and scored on the official test set.
  - Results are seed-paired differences with a two-sided 95% t-interval.
  - Seeds: tuning used seeds 0–1 on CIFAR-10 and regression, and seed 0 elsewhere. Held-out: 5 seeds on CIFAR-10 and regression, 3 on the ViT tasks and distillation, 2 on ImageNet.
- **Candidate selection (screen).**
  - Baseline, Muon, interp and NorMuon ran everywhere.
  - `adaptive` and `rms1` were screened on CIFAR-10 and regression first. They ran on ImageNet, ViT-B and LoRA only if they tied or beat Muon on both.
  - `rms1` tied on both and went on. `adaptive` lost on both and did not. `adaptive` also ran on distillation, where it lost.
  - Afterwards, to complete the comparison, `adaptive` was run on the six large tasks (ImageNet, CUB, Aircraft, three LoRA tasks) with the same grids, extension rule and held-out seeds (commits on `main`: `cfd5196`, `8295ff7`).
- **Hardware.**
  - Three RTX 5090 GPUs: one for fine-tuning, LoRA and the cheap tasks, one for ImageNet, one for the rms1 rerun. The later `adaptive` large-task runs used two more: one for ImageNet, one for the ViT tasks.
  - Every reported trial records `gpu: NVIDIA GeForce RTX 5090`.

## Incidents and fixes

| what happened | effect | fix |
|---|---|---|
| The mdistiller teacher checkpoint pickles numpy scalars, and torch 2.8 refuses them under `weights_only=True` | Distillation smoke test crashed | Allowlist only those numpy types (`7803abb`, reviewed in `0471f81`) |
| The fp16 label-smoothed cross-entropy returned inf in epoch 3 of CIFAR-10, with finite logits | Every CIFAR-10 trial of every arm was marked diverged | Compute the loss in fp32 (`c1f3740`, reviewed in `1d4c999`). All CIFAR-10 results are from the rerun. The invalid runs are kept in `results/run1/invalid/` |
| Two GPUs could not initialize CUDA (`cuInit` error 999 on driver 620.70) | No trials ran on them | Replaced by one 5090 for ImageNet, with the cheap tasks moved onto the fine-tuning GPU |
| The fine-tuning GPU failed late in the run | The rms1 CUB trial silently fell back to CPU and never finished. No result was written | Rerun on a fresh 5090. The queue now checks for a GPU before each task |
| `adaptive`'s float32 `torch.linalg.eigh` failed to converge in ViT-B full fine-tuning at the two largest tuning rates (CUB 2e-5, Aircraft 4e-5) | Those two tuning trials crashed | Redo a failed float32 eigensolve in float64; converging calls are unchanged bit for bit (`ec2b35a`, two-axis reviewed). The two tasks resumed from the finished trials |

## Caveats

- Eight arm–task pairs ended with the best lr still at the edge of the extended grid:
  - AdamW on regression
  - Muon and rms1 on LoRA RESISC45
  - NorMuon on CUB
  - interp on LoRA Clevr-count
  - adaptive on distillation, CUB and LoRA Clevr-count
- The large tasks used one tuning seed, and ImageNet has only two held-out seeds.
- Budgets are short compared with standard recipes:
  - CIFAR-10: 8 epochs
  - ImageNet: 16 epochs
  - ViT-B: 20 epochs
  - distillation: 60 epochs instead of 240
- Run times (`s/run` in report.md) are not comparable across arms. Tasks shared a GPU, and the rms1 fine-tuning and LoRA runs ran alone on a different GPU.
- `adaptive`'s two wins are post hoc. With 36 variant–task comparisons, one or two intervals excluding zero by chance would not be surprising. Its exponent moved far from Muon in fine-tuning (median per-matrix mean α 0.58 in ViT-B, 0.02–0.07 for LoRA factors), but it was as small on CIFAR-10 (0.08), where it lost. It needs more seeds on transfer tasks chosen in advance.
- A weaker lead is partial whitening on LoRA adapters, with its largest estimates there: +2.1 and +3.5 points. Elsewhere its estimates are near zero or negative, and no interval excludes zero. It would need more seeds to count.

## Commits (branch `beyond-llm`, then `main`)

- Code: `d683382`, `2d38e0b` (two-axis review fixes), `25da66d`.
- Fixes: `7803abb`/`0471f81` (teacher load), `c1f3740`/`1d4c999` (CIFAR-10 fp32 loss).
- Results:
  - `197c9d3`: regression, CIFAR-10, CUB, Aircraft
  - `f8165f5`: ImageNet
  - `62c1b5f`: distillation
  - `31f8976`: LoRA
  - `8057d6e`: rms1 rerun and final analysis
  - on `main`: `ec2b35a` (float64 eigensolve retry), `cfd5196` (adaptive on the five ViT tasks), `8295ff7` (adaptive on ImageNet)
- Reviews: `reviews/code-review-1.md`.
