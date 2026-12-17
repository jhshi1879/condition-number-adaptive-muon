# Adaptive-Muon diagnostics (December 2026 follow-up)

The instructor's review asked why the condition-number-adaptive optimizer lost to
Muon in the 124M speedrun (3.68–3.70 versus 3.28 validation loss). This folder
holds four experiments that answer that question. Each one is listed with what was
run, why it was run, and where its results are. The numbers are summarized in
[RESULTS.md](RESULTS.md), the final report (`submission/final/paper.pdf`,
Section "Follow-up diagnostics") and the notebook
(`submission/final/analysis_training_runs_final.ipynb`, section "Follow-up
experiments").

| # | Question | How | Hardware | Results |
|---|---|---|---|---|
| 1 | Does the adaptive code at fixed α=1 reproduce vanilla Muon? | (a) CPU: one update step of the recorded transform at α=1 against Muon's Newton–Schulz (NS5) output and the exact polar factor. (b) GPU: three 124M runs with the same 500-step schedule (150-step warmdown): vanilla Muon (`train_gpt2.py`), the adaptive code with α fixed at 1 as recorded, and the same with Muon's Nesterov momentum and √max(m,n) step scale. | CPU; 1×H100 SXM | `results/offline/alpha1_step_check.json`, `results/gpu/` |
| 2 | Is the κ̂ estimator and the degree-32 polynomial accurate? | (a) CPU: the gain the polynomial applies to each singular value against σ^(1−α) and the regularized target σ(σ²+0.01²)^(−α/2). (b) During the run in #4, every 250 steps, an exact SVD of every momentum block (72 blocks) compared with κ̂, the chosen α and the polynomial output. | CPU; 1×H100 SXM | `results/offline/`, `results/gpu_exp4_attempt1_partial/exp4_adaptive_wd1800/svd_diagnostics.jsonl`, `spectra_step*.pt` |
| 3 | Which α does the rule pick, per layer and over time? | The run in #4 logs κ̂ and α for each of the 72 blocks every 25 steps. | 1×H100 SXM | `results/gpu_exp4_attempt1_partial/exp4_adaptive_wd1800/diagnostics.jsonl` |
| 4 | Is the 12% gap caused by the 10-step warmdown? | The recorded adaptive optimizer, unchanged except for the warmdown (1,800 of 6,200 steps, as in Muon's run). Everything else matches the recorded run. | 1×H100 SXM | `results/gpu_exp4_attempt1_partial/exp4_adaptive_wd1800.txt` (**incomplete**, see below) |

Experiment 2 uses the live momentum matrices instead of saved weights. Those are
exactly the matrices the estimator and the polynomial act on, and the old
checkpoints are not in the repository.

## Files

- `train_adaptive_diag.py` is a copy of `train_gpt2_cond_muon.py` whose optimizer
  (`DiagnosticAdaptiveMuon`) adds:
  - `--fixed-alpha`, which forces α;
  - `--muon-compat`, which uses Muon's Nesterov momentum and its step scale
    (the unrenormalized transform output times √max(m,n));
  - `--transform ns5`, which is vanilla Muon and is used only to check the harness;
  - `--diag-every`, which logs per-block κ̂ and α;
  - `--svd-diag-every` and `--spectra-steps`, which run the exact-SVD checks;
  - `--warmdown-iters`, `--save-every` and `--run-name`.

  With default flags it reproduces `ConditionalNumberAdaptiveMuon` on one GPU. The
  diagnostics only read copies of the momentum, so they never change the update.
  Their time is subtracted from the logged training time.
- `offline_checks.py` holds the CPU parts of Experiments 1 and 2.
- `run_all.sh` contains the GPU runs, in order.
- `analyze_results.py` writes `results/summary.json` and `results/figures/*.png`, including `speedruns_all_models.png` (every 124M run in the repository).
- `build_notebook_section.py` inserts the follow-up section into the final notebook, executing only the new cells, which read saved results.
- `tests/test_adaptive_diag.py` has 8 CPU tests:
  - default flags give the recorded optimizer's parameters;
  - `ns5` with `muon-compat` and α=1 gives `train_gpt2.py`'s Muon;
  - exact-SVD metrics are correct on matrices with a known spectrum;
  - degenerate blocks give strict JSON;
  - the muon-compat scale is correct.

## Reproduce

```sh
python -m unittest tests.test_adaptive_diag -v           # CPU
python diagnostics/offline_checks.py                      # CPU, about 1 minute
python data/cached_fineweb10B.py 33                       # GPU pod
SMOKE=0 bash diagnostics/run_all.sh                       # GPU pod
python diagnostics/analyze_results.py                     # anywhere, after copying results
```

## Provenance and incidents

- All reported GPU results come from a single Runpod Secure H100 SXM 80GB (PyTorch 2.8.0+cu128),
  on 2026-12-16 and 2026-12-17.
- Two pods were stopped early and gave no results. A Community H100 NVL was power-capped
  at 310 W, so even Muon ran at 2.2 s/step. On an A100 SXM the adaptive optimizer ran at
  2.96 s/step, which was too expensive for 6,200 steps.
- **Experiment 4 is incomplete.** The pod had an automatic stop at 03:30 UTC, set as a
  cost guard at creation and not extended when the plan grew. It stopped at about step
  4,850, and its container disk was lost. Periodic pushes kept validation logs through
  step 4,125 and diagnostics through step 4,250 (`results/gpu_exp4_attempt1_partial/`).
  The warmdown starts at step 4,400, so the run does not measure it directly. At the
  user's request the run was not repeated. The recorded logs bound the warmdown's effect
  (see RESULTS.md).
