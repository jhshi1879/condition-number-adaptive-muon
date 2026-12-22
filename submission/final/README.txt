Final submission files
======================

SUMMARY.md is a short, text-only companion that GitHub displays directly: the
question, every experiment with its main numbers, and where the code and commits are.

Website (GitHub Pages): https://jhshi1879.github.io/condition-number-adaptive-muon/
index.html (the full report: all of paper.pdf with the same wording, numbering from
paper.aux), summary.html (SUMMARY.md) and notebook.html (the notebook with saved
outputs, code collapsed) are built by site/build_site.py (style in site/style.css; needs
pandoc) and published with both PDFs by ../../.github/workflows/pages.yml on every push
to main that touches submission/final (the workflow rebuilds the pages itself). Rebuild
the committed copies whenever paper.tex (after pdflatex), SUMMARY.md or the notebook
changes: from the repository root, run python submission/final/site/build_site.py.
One-time setup: Settings > Pages > Source: GitHub Actions. site/WIKI.md is the one-page
rule sheet for the wiki (pages, look, structure, links, writing, and which files change
together); follow it on every change. Every section and subsection has a link icon next
to its heading; clicking it copies a permanent URL (page#anchor) and opening such a URL
expands the collapsed sections around it. Report anchors are the LaTeX \label names
(e.g. #sec:starved) or a slug of the heading text without its number; summary and
notebook anchors are slugs of the heading text without numbers, and a repeated heading
is prefixed with its parent section's anchor. Links therefore survive renumbering; keep
labels and heading text stable. When a heading must be renamed or given a \label, add
its old anchor to OLD_ANCHORS in site/build_site.py so published links keep working.

GitHub's file viewer cannot
display analysis_training_runs_final.pdf (3.9 MB); the file is valid, so open it from
the website or download it.

paper.pdf is the main report with curated appendices containing the saved
notebook plots, results, and analysis, including negative findings. The
main text and references occupy 25 pages (appendices start on page 26).
paper.tex, paper_appendices.tex, the main-text PNG figures, and
notebook_figures/ are its source materials. Compile from this directory with
pdflatex paper.tex twice; compilation does not execute notebook cells.

analysis_training_runs_final.ipynb is the revised process notebook, and
analysis_training_runs_final.pdf is a non-executing rendering of it. Do not
run all cells: old cells can depend on unavailable data or Git objects and
can overwrite their saved outputs.

analysis_training_runs_original.ipynb is a byte-for-byte backup of the local
notebook before revision. original_cell_outputs.json separately preserves
every original code cell's outputs, index, ID, and execution count.

submission_bundle.zip contains the report with appendices, notebooks, preserved
outputs, and source files. The 15 source paths named in the confirmation
manifest and the 12 sources under src/speedrun_recorded/ were checked against
their respective recorded SHA-256 hashes. The screening orchestration files
have different historical hashes from the confirmation manifest. The archive
does not include FineWeb shards or a complete software environment, and these
hashes do not prove that unrecorded runtime conditions can be reconstructed.

At step 6,200 of the separate A100 speedruns, AdamW's validation loss was about
3.431 (interpolated between steps 6,125 and 6,250 of its 9,536-step run, before its
warmdown) against Muon's 3.2789; paper.pdf Section 5 reports it, with the caveat that
the schedules are not step-matched.

The confirmation results are pinned to commit
b490423a817b7d19807a4f20c865b886d808447d; the separate A100 speedrun results
are pinned to commit 313e8994e0f13c79a6bb36bc4ead74ced1872ea3.

Method names
------------
Every artifact uses one name per method: Muon, Muon-RMS, Interp-0.25, Adaptive-Moment
(the original rule), Adaptive-Exact (the rebuild), NorMuon, and for the exact-SVD
transforms SVD-Polar, SVD-Momentum, SVD-Interp-alpha, SVD-Clip-c, SVD-ClipLow-c,
SVD-Top-f, SVD-Bottom-f, SVD-LowRank-f and Power-alpha. Table 1 of paper.pdf (Section 4, "Notation")
and SUMMARY.md map each name to its update and to the identifiers in the code and result
files (rms1, interp, a0.25, --alpha adaptive, adaptive, exact Muon, linear alpha, ...).
Raw result files keep the code identifiers.

Follow-up experiments (December 2026)
-------------------------------------
Seven experiments test whether the Adaptive-Moment pilot lost because of the rule or
because of its implementation. They are reported in paper.pdf, Section 6 "Retests at
Muon's Step Scale and Diagnostics of the Adaptive-Moment Pilot" and Appendix G "Configurations
of the Diagnostic and Follow-up Experiments" (source: paper_followup.tex, figures in
followup_figures/), and in the notebook's section "Follow-up experiments (December
2026)", inserted after "Final Considerations". The notebook section's cells only read
saved results and are safe to run. Its source is
../../diagnostics/build_notebook_section.py.

- LR-tuned pilot, six-layer model: Muon-RMS vs. Interp-0.25 with Muon's update scale.
  Code and results in ../../pilot/.
- LR-tuned Adaptive-Moment pilot, six-layer model: Muon-RMS (the pilot's alpha=1 arm,
  Newton-Schulz renormalized to unit RMS) vs. Adaptive-Moment (kappa0=10) given Muon's
  momentum and update scale. Muon-RMS wins by +0.373 (95% CI [+0.342, +0.405]);
  Adaptive-Moment degrades sharply above lr 1.8e-4. Reported in paper.pdf,
  Section 6.2 "LR-tuned pilot: Adaptive-Moment versus Muon-RMS", and in the
  notebook's follow-up section. Code and results in ../../pilot/ (results/adaptive/;
  branch pilot-linear-interp-lr-tuned: code f9656b3, 75129e4; results 8839ba9).
- Experiments 1-4, 124M model: Adaptive-Moment at fixed alpha=1 vs. Muon, exact-SVD validation of the
  estimator and polynomial, per-layer kappa-hat/alpha logs, and a matched-warmdown
  rerun. The rerun stopped early at about step 4,850; logs survive through step 4,125.
  Code, raw logs and analysis in ../../diagnostics/ (see diagnostics/README.md and
  diagnostics/RESULTS.md). Commits on branch adaptive-diagnostics: code 3373d51,
  b85a241; offline checks c8faad3; Experiment 1 results 8ffbbf2; Experiment 2-4
  results 501fb4c; pilot cd73bd2.
- Below-optimal learning rates, six-layer model: does Interp-0.25 beat
  train_gpt2.py's Muon when the matrix learning rate is held low (low fixed rate,
  late-training warmdown, fine-tuning from Muon checkpoints)? Paired seeds with 95%
  intervals. Answer: no. Its gain at low rates is mostly step size and is gone at
  Muon's tuned rate. Reported in paper.pdf, Section 6.7 (source paper_starved.tex,
  figures followup_figures/starved_*.png), and in the notebook section "Interp-0.25
  at below-optimal learning rates", built by ../../starved/build_notebook_section.py.
  Code and results in ../../starved/ (branch starved-step; code 15cdbf6, 9889aae,
  028cd41, 6385813; results 68b1179; figures 075c81e).

Adaptive-Exact: adaptive Muon rebuilt (December 2026)
-----------------------------------------------------
Adaptive-Exact rebuilds the adaptive optimizer on Muon's own update path (alpha=1 is Muon; exact
condition number and exact spectral reweighting) and compared with LR-tuned Muon at
500 steps: +0.435 worse (95% CI [+0.390, +0.479], 3 paired seeds). Reported in paper.pdf,
Section 7 "Adaptive-Exact: Adaptive Muon Rebuilt on Muon's Update Path" (source:
paper_rebuild.tex), and in the notebook section "Adaptive-Exact: adaptive Muon rebuilt on
Muon's update path (December 2026)", inserted after the follow-up
and Interp-0.25 sections (source: ../../rebuild/build_notebook_section.py; its cells
only read saved results). Code, raw logs and analysis: ../../rebuild/ (README.md, RESULTS.md).

Muon variants beyond LLM training (December 2026)
-------------------------------------------------
To test whether the language-model conclusions generalize, LR-tuned Muon was compared
with four variants (Muon-RMS, Interp-0.25, Adaptive-Exact, NorMuon) and each task's
usual SGD/AdamW baseline on nine non-LLM tasks:
CIFAR-10 (airbench), ImageNet 64x64 (ResNet-18), ViT-B/16 full fine-tuning on CUB-200
and FGVC-Aircraft, ViT-L/16 LoRA on three VTAB-1k tasks, CIFAR-100 distillation and
YearPredictionMSD regression. Learning rates were tuned on validation splits; held-out
seeds were scored on the test sets with paired 95% intervals. Answer: Adaptive-Exact
beat tuned Muon on ViT-B fine-tuning on Aircraft (+2.8 points) and ViT-L LoRA on
Clevr-count (+5.0), where AdamW also beat Muon, tied on four tasks and lost on CIFAR-10,
distillation and regression; it failed the CIFAR-10/regression screen, and its six
large-task runs were added afterwards to complete the comparison, so the two gains are
post hoc. No other variant beat Muon on any task. Section
8.1 (#sec:beyond-tasks) states each task formally, before the results in Section 8.2
(#sec:beyond-results): data, model, loss, which parameters each arm trains, and metric;
the same formulation is in the notebook section and SUMMARY.md. Reported in paper.pdf,
Section 8 (source paper_beyond.tex, table beyond_table.tex and figure
followup_figures/beyond_gains.png, both made by ../../beyond_llm/paper_assets.py), and
in the notebook section "Muon variants beyond LLM training (December 2026)", inserted
after the rebuild section (source: ../../beyond_llm/build_notebook_section.py; its cells
only read saved results). Code, results and logs: ../../beyond_llm/ (README.md,
RESULTS.md, results/run1/). Commits on branch beyond-llm: code d683382, 2d38e0b,
25da66d; fixes 0471f81 (distillation teacher load), 1d4c999 (CIFAR-10 fp32 loss);
results 197c9d3, f8165f5, 62c1b5f, 31f8976, 8057d6e. Adaptive-Exact on the six large
tasks, on main: fix ec2b35a (float64 retry of a failed float32 eigensolve), results
cfd5196, 8295ff7.

Rebuild paper.pdf with
pdflatex paper.tex (twice). analysis_training_runs_final.pdf was regenerated with
jupyter nbconvert --to pdf without executing any archived cell.
