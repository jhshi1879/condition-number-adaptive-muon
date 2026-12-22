# Muon variants beyond LLM training

The professor's follow-up question: no Muon variant beat LR-tuned vanilla Muon on the nanoGPT
speedrun, so how do the variants do on other ML tasks? This directory compares six optimizers on
five standard non-LLM benchmarks: training from scratch, full fine-tuning, LoRA fine-tuning,
regression and distillation. Each arm gets its own lr tuning and held-out seeds.
The plan was agreed in the project thread; the protocol below is that plan.

## Arms

| arm | update for each 2D matrix (conv kernels flattened) |
|---|---|
| `baseline` | the task's standard optimizer: SGD-Nesterov (convnets) or AdamW (ViTs, LoRA, MLP) |
| `muon` | train_gpt2.py's Muon: Nesterov momentum, Newton-Schulz-5, sqrt(max(m, n)) scale |
| `rms1` | Muon's update rescaled to RMS 1 (the step-size control from starved/) |
| `interp` | linear interpolation 0.75·M/‖M‖ + 0.25·NS(M), RMS 1 (pilot/) |
| `adaptive` | the rebuilt condition-number-adaptive rule (rebuild/): NS(M) re-weighted by (σ/σ_max)^(1−α), α = 1 − log κ0 / log κ, κ0 = 10 |
| `normuon` | NorMuon (Li et al. 2025, arXiv:2510.05491): NS(M) divided row-wise by an EMA of its row RMS (β2 = 0.95), RMS 1 |

All arms are one class, `optim.MuonVariant`. `tests/test_beyond_llm.py` checks that `muon` is
bitwise train_gpt2.py's Muon and `adaptive` is bitwise rebuild/'s optimizer, and that `interp` and
`rms1` match pilot/. Only the lr of the matrix parameters is tuned. The other parameters (stems,
heads, norms, biases) use fixed task settings that are the same in every arm.

## Tasks

| key | benchmark | model | metric | module |
|---|---|---|---|---|
| `imagenet64` | ImageNet-1k at 64×64 | ResNet-18, 64 px stem, 16 epochs | top-1 | [tasks/imagenet64.py](tasks/imagenet64.py) |
| `cifar10` | CIFAR-10 (sanity check) | airbench94 net, 8 epochs | accuracy | [tasks/cifar10.py](tasks/cifar10.py) |
| `finetune-cub`, `finetune-aircraft` | CUB-200-2011, FGVC-Aircraft | ViT-B/16 (IN-21k), full fine-tune, 20 epochs | accuracy | [tasks/finetune.py](tasks/finetune.py) |
| `lora-<task>` | VTAB-1k: cifar (natural), resisc45 (specialized), clevr_count (structured) | ViT-L/16 (IN-21k), LoRA r=8, 50 epochs | accuracy | [tasks/lora.py](tasks/lora.py) |
| `regression` | YearPredictionMSD | 4×512 MLP, 30 epochs | RMSE (years) | [tasks/regression.py](tasks/regression.py) |
| `distill` | CIFAR-100 KD, ResNet32×4 → ResNet8×4 | mdistiller teacher, 60 epochs | accuracy | [tasks/distill.py](tasks/distill.py) |

Each module's docstring gives the data source, splits and full recipe.

## Protocol

- The lr is chosen on a validation split carved from the training data. The reported numbers are
  test-set results of held-out seeds at each arm's chosen lr.
- Grid: 3 to 5 lrs ×2 apart (each module's `GRIDS`), extended by one ×2 step at an edge, at most twice.
- A seed sets initialization, data order and augmentation.
- Comparison: the paired held-out difference vs Muon, with a 95% t-interval.
- The CE-only control for distillation retrains Muon and the best variant without the teacher.
- Diagnostics: per-layer κ (σ95/σ5) for `muon`, plus the α that `adaptive` chooses, every 25 steps.

## Recipe choices to keep in mind

- Regression puts the 90→512 input layer on the matrix optimizer too (tabular inputs are dense
  features, not an embedding). Only the 512→1 output row stays on AdamW.
- On BatchNorm convnets (ImageNet, distillation, CIFAR) the Muon arms renormalize each weight to
  Frobenius norm sqrt(rows) before every step (airbench's practice; each of those convs feeds a
  BatchNorm, so this changes no function). The SGD baseline uses weight decay instead.
- CIFAR-10 keeps airbench's Muon settings for every Muon arm: momentum 0.6, 3 Newton-Schulz steps,
  no sqrt(max) scale. The other tasks use train_gpt2.py's settings: momentum 0.95, 5 steps, sqrt(max).
- `adaptive` re-weights with a float32 eigensolve on the 4090 runs (its float64 is slow), redoing a call in float64 only if float32 fails to converge; κ always
  comes from float64. `tests/test_beyond_llm.py` checks float32 against float64.
- `seconds` includes κ logging for `muon` and `adaptive` (a float64 eigensolve every 25 steps), so
  it is an upper bound on their step time.
- A zero gradient block (LoRA A at step 1, since B starts at 0) gives a zero update in every arm and
  does not refresh `adaptive`'s α.

## Running

```sh
pip install timm huggingface_hub pyarrow   # plus torch, torchvision, numpy, pillow
python -m beyond_llm.sweep --task cifar10 --out beyond_llm/results/run1
python -m beyond_llm.sweep --task finetune --opt dataset=aircraft --out beyond_llm/results/run1
bash beyond_llm/run_pod.sh beyond_llm/results/run1 "regression" "distill"   # a queue on one GPU
python -m beyond_llm.analyze --out beyond_llm/results/run1                   # summary.json, report.md, figures/
```

Data goes to `$BEYOND_DATA` (default `data/beyond_llm`) on first use. Smoke-test options:
`--opt epochs=1 --opt max_train=2000 --arms muon --lr 1e-3`. CPU tests:
`python -m unittest tests.test_beyond_llm tests.test_beyond_llm_tasks -v`.

## Results

Only Adaptive-Exact (`adaptive`) beat LR-tuned Muon on any task: Aircraft fine-tuning and Clevr-count LoRA, where AdamW also beat Muon. Those runs were added after it failed the screen, so the gains are post hoc. See [RESULTS.md](RESULTS.md) for the table, what was run, the incidents and fixes, and the caveats. See [results/run1/report.md](results/run1/report.md) for per-task details.
