# Condition-number-adaptive Muon

Experiment scripts based on the [modded-nanogpt Muon record](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_1_short/2024-10-10_Muon). The original code is MIT-licensed; see [LICENSE](LICENSE).

`train_gpt2_cond_muon.py` implements the condition-number-adaptive optimizer; `train_gpt2.py` and `train_gpt2_adamw.py` are comparison trainers. See [study_notes.md](study_notes.md) for the algorithm and limitations.

A short summary of the whole project and its results is in [submission/final/SUMMARY.md](submission/final/SUMMARY.md); the full report is `submission/final/paper.pdf`.

## Reusable alpha-sweep workflow

See [alpha_sweep.md](alpha_sweep.md) for the experiment skill, historical results,
credentials, monitoring, recovery, and safe publication/shutdown.
[alpha_sweep/launch.sh](alpha_sweep/launch.sh) starts the three-round sweep and
finalizer in pod-side tmux, skipping standalone preflight and smoke runs while
retaining runtime validation and publication verification.

## Method names

The final report and its companions give each method one name: Muon, Muon-RMS (`rms1`), Interp-0.25 (`interp`, `a0.25`), Adaptive-Moment (the original rule, `train_gpt2_cond_muon.py`), Adaptive-Exact (the rebuild, `rebuild/`), NorMuon, and SVD-Polar, SVD-Momentum, SVD-Interp-α, SVD-Clip-c, SVD-ClipLow-c, SVD-Top-f, SVD-Bottom-f, SVD-LowRank-f and Power-α for the spectral transforms. The notation table in `submission/final/paper.pdf` (Table 1) and `submission/final/SUMMARY.md` maps every name to its code and result-file identifiers.

## Follow-up diagnostics (December 2026)

[diagnostics/](diagnostics/README.md) tests why Adaptive-Moment lost to Muon.
It holds a fixed-α=1 equivalence check, an exact-SVD validation of the κ̂ estimator and
the polynomial, per-layer κ̂/α logs, and a matched-warmdown rerun, which is incomplete.
[pilot/](pilot/README.md) holds the LR-tuned comparisons of Muon-RMS with Interp-0.25
(+0.052) and with Adaptive-Moment given Muon's
step scale (+0.373, 95% CI [+0.342, +0.405]; `pilot/results/adaptive/`). Results are in [diagnostics/RESULTS.md](diagnostics/RESULTS.md), the
final report (`submission/final/paper.pdf`, Section 6) and the final notebook.
Commits: code 3373d51, b85a241; offline checks c8faad3; Experiment 1 results 8ffbbf2;
Experiment 2–4 results 501fb4c; pilot cd73bd2; adaptive-α pilot 75129e4 (code), 8839ba9 (results).

## Adaptive-Exact: adaptive Muon rebuilt (December 2026)

[rebuild/](rebuild/README.md) (Adaptive-Exact) rebuilds the adaptive optimizer on Muon's own update path. It keeps
Muon's momentum, Newton–Schulz output and step scale. It reweights each block's spectrum exactly by
(σ/σ_max)^(1−α), and it estimates κ exactly. Fixed α=1 reproduces Muon (bitwise on CPU; 3.9744 vs
3.9740 on GPU). Against LR-tuned Muon at 500 steps (124M), Adaptive-Exact is worse
by +0.435 (95% CI [+0.390, +0.479], 3 paired seeds). Results are in [rebuild/RESULTS.md](rebuild/RESULTS.md),
the final report (Section 7) and the final notebook. Branch `adaptive-rebuild`.

## Muon variants beyond LLM training (December 2026)

[beyond_llm/](beyond_llm/README.md) compares LR-tuned Muon with Muon-RMS, Interp-0.25, Adaptive-Exact and
NorMuon, and each task's SGD/AdamW baseline, on nine non-LLM tasks (CIFAR-10, ImageNet 64x64, ViT-B/16 full
fine-tuning on CUB-200 and Aircraft, ViT-L/16 LoRA on three VTAB-1k tasks, CIFAR-100 distillation,
YearPredictionMSD regression), with per-arm LR tuning and held-out seeds. Only Adaptive-Exact beat Muon on any
task: Aircraft (+2.8 points) and Clevr-count (+5.0), where AdamW also beat Muon. It had failed the CIFAR-10 and
regression screen, and its six large-task runs were added afterwards to complete the comparison, so these
gains are post hoc. Results are in [beyond_llm/RESULTS.md](beyond_llm/RESULTS.md), the final report (Section 8)
and the final notebook.

## Training

Use Python 3.10 or later, NumPy, and a CUDA-enabled PyTorch 2.x installation with `torch.compile` support. Install PyTorch using the instructions for your CUDA environment. The trainers require NVIDIA GPUs, NCCL, and `torchrun`; they do not run on CPU or macOS GPU.

To download FineWeb10B data, install `huggingface_hub`, then run:

```sh
python data/cached_fineweb10B.py 33
torchrun --standalone --nproc_per_node=1 train_gpt2_cond_muon.py
```

The downloader saves shards in `data/fineweb10B/`. The full dataset has 103 training shards; supply that number to download them all. Training defaults are configured in each trainer. Run `python train_gpt2_cond_muon.py --help` to see the available overrides. Logs and checkpoints are saved under `logs/`.

For a running RunPod pod, `launch_tmux.sh` uploads a trainer and optionally the downloader. It requires SSH access, tmux, CUDA-enabled PyTorch, and a persistent `/workspace` volume. See its header for usage. The optional shutdown feature requires a RunPod API key and the dependencies in `requirements-runpod.txt`. `runpod_launch.py` is deprecated.

## LR-tuned Interp-0.25 pilot

[pilot/](pilot/README.md) compares Muon-RMS (Muon renormalized to unit RMS) with Interp-0.25. Both use Muon's sqrt(max(rows, cols)) update scale, and each runs at its own tuned learning rate. Run it before scaling to a 124M run. `--alphas 1 adaptive` runs the original adaptive rule instead (results in `pilot/results/adaptive/`).

## Interp-0.25 at below-optimal learning rates

[starved/](starved/README.md) tests whether Interp-0.25 beats train_gpt2.py's Muon when the matrix lr is held low: low constant lr, late-training warmdown (switching to Interp-0.25 mid-run), and continued training from Muon checkpoints. Paired seeds (0-4; 0-2 for fine-tuning) with 95% intervals. Result: no low-lr niche where it beats tuned Muon; its low-lr gain is mostly step size (see [starved/README.md](starved/README.md#results-run1)).

## Analysis and tests

The plots and notebooks reference historical training logs. The AdamW and conditional-Muon logs under `runpod-results/` are not included; restore them at the paths specified in `plots/loss_vs_time.py` (or update the paths) before rerunning the analysis. Matplotlib and a Jupyter environment are needed for plots and notebooks.

Run the local tests with:

```sh
python -m unittest discover -s tests -v
```

The distributed optimizer tests use CPU and Gloo and do not validate CUDA training or RunPod execution.
