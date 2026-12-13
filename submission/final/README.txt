Final submission files
======================

paper.pdf is the main report (at most eight pages); paper.tex and the PNG
files are its source and saved notebook figures. Compile from this directory
with pdflatex paper.tex twice.

appendices.pdf contains the complete notebook rendering, including all saved
plots, tables, negative results, code, and historical proposal. It accompanies
the separate main report and is included in submission_bundle.zip.
To regenerate it, run pdflatex appendices.tex from this directory; this
inserts the existing notebook PDF and does not run notebook cells.

analysis_training_runs_final.ipynb is the revised process notebook, and
analysis_training_runs_final.pdf is a non-executing rendering of it. Do not
run all cells: old cells can depend on unavailable data or Git objects and
can overwrite their saved outputs.

analysis_training_runs_original.ipynb is a byte-for-byte backup of the local
notebook before revision. original_cell_outputs.json separately preserves
every original code cell's outputs, index, ID, and execution count.

submission_bundle.zip contains the report, appendices, notebooks, preserved
outputs, and source files. The 15 source paths named in the confirmation
manifest were checked against its recorded SHA-256 hashes. The archive does
not include FineWeb shards or a complete software environment, and those
hashes do not prove that unrecorded runtime conditions can be reconstructed.

The confirmation results are pinned to commit
b490423a817b7d19807a4f20c865b886d808447d; the separate A100 speedrun results
are pinned to commit 313e8994e0f13c79a6bb36bc4ead74ced1872ea3.
