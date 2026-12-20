# Code review: beyond-llm vs main (commit d683382), fixes in the next commit

Method: two-axis code review (Standards and Spec, separate reviewers, mattpocock/skills code-review). 24 CPU tests passed before the fixes and 30 passed after them.

## Spec
Fixed:
- **S1, bug.** The distillation teacher was left in train mode. `common.accuracy` ended with `model.train()`, so the KD targets used batch statistics, and every trial updated the shared teacher's BatchNorm statistics, which made results depend on run order. `accuracy` now restores the model's previous mode, the teacher is put in eval mode in each trial, and setup asserts it.
- **S2.** The distillation CE-only control chose its "best variant" by held-out test means. It now ranks variants by validation score at their tuned lr.
- **S3.** `--stages control` or `heldout` without `tune` crashed. They now read `best_lr.json` (or need `--lr`) and give a clear error otherwise. `best_lr.json` is merged across calls instead of overwritten.
- **S4.** LoRA ViT-L at batch 64 risked running out of memory on 24 GB. The default is now micro-batch 32, which gives the same effective batch.
- **S5.** ImageNet host RAM: decoding now writes into a disk-backed array two shards at a time, and setup reads the training array through mmap once.
- **S6.** The adaptive arm ran a float64 eigensolve every step on ImageNet, distillation and CIFAR. These tasks now use float32 re-weighting, as fine-tuning already did; κ still comes from float64.
- **S7.** Added an assertion that ImageNet labels are below 1000 and that the test set has 50k images.
- **S8.** The report now prints the plan's decision rule (win, tie or loss from the 95% interval). A diverged variant seed counts as a loss instead of dropping the row.

Noted in beyond_llm/README.md ("Recipe choices"): the regression input layer is on Muon; BatchNorm convnets renormalize weights for the Muon arms while SGD uses weight decay; CIFAR uses airbench's Muon settings; `seconds` includes κ logging. Not in this commit: RESULTS/PDF/notebook (after the runs). The pod is stopped from outside after the results are collected.

## Standards
Fixed:
- Non-finite values anywhere in a trial record could crash `write_json`. Records are now cleaned recursively (`finite_tree`).
- `CpuBatches` hung forever if its worker raised, and leaked a blocked thread on early break. Worker errors are now re-raised, the main thread waits at most 600 s, and a stop event ends the worker.
- Adaptive cached α from LoRA A's all-zero first gradient. A zero block now gives a zero update and no refresh or log.
- The teacher checkpoint now loads with `torch.load(weights_only=True)`.
- `step(closure=None)` was added, and the weight-normalization divide is guarded.
- Fixed a stale docstring (`aux_wd`), documented the CIFAR SGD constants, removed a private plan link from the README, and removed `analyze`'s `_out` record hack, a dead join and the `rows_` name. `MUON_ARMS` now comes from `optim.VARIANTS`.
- Added tests for each fix.

Not changed (judgement calls): the training-loop skeleton repeated across tasks, the result-dict data clump, the val/test stage switch, and unused options (`drop_last`, `flip`, `holdout(seed)`).

## Summary
- **Spec:** 8 findings, all fixed or documented. The worst was the teacher in train mode.
- **Standards:** 8 hard findings fixed, plus smells. The worst was a possible pod hang in `CpuBatches`.

## Review 2: distill teacher load fix (commits 7803abb and the follow-up, fixed point 25da66d)

Found by the pod smoke test: torch 2.8 refused the mdistiller checkpoint under weights_only=True because it
pickles numpy scalars. Fix: allowlist only those numpy types.

### Standards
- No hard violations.
- Judgement calls fixed: unexplained allowlist (now `_teacher_numpy_globals` with a docstring), numpy import moved
  to the top of the test file, misleading test comment reworded, `state_dict()` hoisted out of the loop.

### Spec
- Strict loading and eval mode kept; strict loading now tested (a missing key raises).
- Test dict now mirrors the real keys (epoch, model, accuracy, optimizer).
- Kept the bare numpy._core scalar entry: needed for checkpoints saved under numpy 2 (the unit test's own file).
- The test uses the zip format (local torch 2.16 refuses legacy files under weights_only); the real legacy file
  is verified on the pod (torch 2.8, numpy 2.1.2): loads, accuracy 79.42.

Findings: Standards 0 hard / 5 judgement (all fixed); Spec 0 missing / 2 weak-coverage (fixed or documented).

## Review 3: CIFAR-10 fp32 loss (commit c1f3740 and follow-up)

The first full sweep marked every CIFAR-10 trial (all arms, baseline too) as diverged in epoch 3: the fp16
cross-entropy returned inf with finite logits (max |logit| ~6; the fp32 loss was ~2.6e3). Fix: loss in fp32.

### Standards
- No hard violations. Judgement calls fixed: the comment blamed overflow of the summed loss (impossible
  below 65504); the cause is the label-smoothing sum inside the fp16 kernel. Now a documented `train_loss` helper.
- Other tasks use bf16 autocast, where cross-entropy runs in fp32, so they are not affected.

### Spec
- Model stays fp16; gradients pass through `.float()`; NaN/inf logits still give a non-finite loss.
- Evaluation computes no loss, so it is unaffected.
- Test added: fp16 loss is inf on clamped logits, `train_loss` is finite, a NaN logit is still caught.

Findings: Standards 0 hard / 2 judgement (fixed); Spec 0 missing / 1 partial (test, added).
All CIFAR-10 results produced before this fix were discarded and rerun.

## Review 4: write-up (report Section 8, notebook section, RESULTS.md, bundle; commit 0da7d48 and follow-up)

### Standards
- Hard (fixed): NorMuon bibitem lacked its URL; missing blank line between \input lines; "arm-task" hyphen
  (now en dash); notebook_text.json lacked a final newline.
- Judgement (fixed): sentences starting with a lowercase arm name; unclear regression y-label; notebook ▲/▼
  rule lacked the n > 1 guard and did not flag degenerate intervals.
- Judgement (kept): build_notebook_section.py duplicates the per-section pattern of starved/ and rebuild/
  by design; paper_assets.py's `scale` switch and label .replace() calls are small and local.

### Spec
- All numbers, 12 commit hashes, grid-edge list and "every trial on an RTX 5090" verified against
  summary.json, logs and git. Archived notebook cells byte-identical.
- Fixed: "only positive estimates (LoRA)" was wrong (interp is slightly positive on Aircraft, distillation,
  RESISC45): now "largest positive estimates", lead softened. NorMuon count now explains the degenerate
  ImageNet interval (marked † and counted as a tie in tables and text). adaptive's regression result now
  "0.11 years worse". Notebook conclusion now lists all incidents and the short budgets.
- Cost: about $51 (actual), versus the earlier ~$47 estimate.

Findings: Standards 4 hard / 5 judgement (hard all fixed); Spec 1 missing (push, done with this commit) /
4 wrong or partial statements (all fixed).
