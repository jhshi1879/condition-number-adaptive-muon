Final submission files
======================

paper.pdf is the main report with curated appendices containing the saved
notebook plots, results, and analysis, including negative findings. The
main text and references occupy nine pages; the full PDF with appendices
exceeds the instructor's eight-page report limit.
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

The confirmation results are pinned to commit
b490423a817b7d19807a4f20c865b886d808447d; the separate A100 speedrun results
are pinned to commit 313e8994e0f13c79a6bb36bc4ead74ced1872ea3.
